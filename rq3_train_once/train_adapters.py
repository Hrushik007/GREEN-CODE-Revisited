#!/usr/bin/env python3
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer
from common import BASE_ID, EXITS, ROOT, ExitAdapters, load_backbone, load_codes

ap = argparse.ArgumentParser()
ap.add_argument('--run', default='lens_java')
ap.add_argument('--domains', nargs='+', default=['java_xglue'])
ap.add_argument('--rank', type=int, default=0)
ap.add_argument('--seq', type=int, default=512)
ap.add_argument('--bs', type=int, default=8)
ap.add_argument('--lr', type=float, default=3e-4)
ap.add_argument('--steps', type=int, default=3000)
ap.add_argument('--ce', type=float, default=0.0)
ap.add_argument('--save_every', type=int, default=250)
ap.add_argument('--max_steps_this_call', type=int, default=10 ** 9, help='stop after this many steps (chunking)')
ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()

out = f'{ROOT}/ckpt/{args.run}'; os.makedirs(out, exist_ok=True)
torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)
tok = AutoTokenizer.from_pretrained(BASE_ID, use_fast=False)


def token_stream(domains, split):
    cache = f'{ROOT}/ckpt/tokens_{"+".join(domains)}_{split}.npy'
    if os.path.exists(cache):
        return np.load(cache)
    ids = []
    for d in domains:
        for c in load_codes(d, split):
            ids.extend(tok(c)['input_ids'] + [tok.eos_token_id])
    arr = np.array(ids, np.int32); np.save(cache, arr)
    return arr


train = token_stream(args.domains, 'train')
val = token_stream(['java_xglue'], 'validation')[: 64 * args.seq]
print(f'train tokens {len(train):,} | steps {args.steps} x {args.bs * args.seq} tokens = '
      f'{args.steps * args.bs * args.seq / len(train):.2f} epochs', flush=True)

model = load_backbone('base', torch.float16)
for p in model.parameters():
    p.requires_grad_(False)
dec = model.model.decoder
ad = ExitAdapters(EXITS, rank=args.rank).cuda()
opt = torch.optim.AdamW(ad.parameters(), lr=args.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1, (s + 1) / 100) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
step, hist = 0, []
if os.path.exists(f'{out}/state.pt'):
    st = torch.load(f'{out}/state.pt', map_location='cuda')
    ad.load_state_dict(st['adapters']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
    step, hist = st['step'], st['hist']; rng = np.random.default_rng(args.seed + step)
    print(f'resumed at step {step}', flush=True)


def head(h):
    with torch.autocast('cuda', dtype=torch.bfloat16):
        return model.lm_head(dec.final_layer_norm(h)).float()


def batch(arr, starts):
    return torch.tensor(np.stack([arr[s:s + args.seq] for s in starts]), device='cuda', dtype=torch.long)


@torch.no_grad()
def validate():
    ag = {l: [] for l in EXITS}; kl = {l: [] for l in EXITS}
    for i in range(0, len(val) // args.seq, args.bs):
        x = batch(val, [j * args.seq for j in range(i, min(i + args.bs, len(val) // args.seq))])
        hs = model(input_ids=x, output_hidden_states=True).hidden_states
        lp_t = F.log_softmax(head(hs[32].float()), -1); top_t = lp_t.argmax(-1)
        for l in EXITS:
            lq = F.log_softmax(head(ad(hs[l + 1].float(), l)), -1)
            ag[l].append((lq.argmax(-1) == top_t).float().mean().item())
            kl[l].append((lp_t.exp() * (lp_t - lq)).sum(-1).mean().item())
    return {l: (float(np.mean(ag[l])), float(np.mean(kl[l]))) for l in EXITS}


if step == 0:
    v = validate(); hist.append({'step': 0, 'val': v})
    print('step 0 val agreement:', {l: round(a, 3) for l, (a, k) in v.items()}, flush=True)

t0, done_this_call = time.time(), 0
while step < args.steps and done_this_call < args.max_steps_this_call:
    x = batch(train, rng.integers(0, len(train) - args.seq - 1, args.bs))
    with torch.no_grad():
        hs = model(input_ids=x, output_hidden_states=True).hidden_states
        lp_t = F.log_softmax(head(hs[32].float()), -1)
        p_t = lp_t.exp()
    opt.zero_grad(set_to_none=True)
    losses = {}
    for l in EXITS:
        lq = F.log_softmax(head(ad(hs[l + 1].float(), l)), -1)
        loss = (p_t * (lp_t - lq)).sum(-1).mean()
        if args.ce > 0:
            loss = loss + args.ce * F.nll_loss(lq[:, :-1].reshape(-1, lq.shape[-1]), x[:, 1:].reshape(-1))
        loss.backward(); losses[l] = loss.item()
        del lq, loss
    torch.nn.utils.clip_grad_norm_(ad.parameters(), 1.0)
    opt.step(); sched.step(); step += 1; done_this_call += 1
    if step % 50 == 0:
        print(f'step {step} kl ' + ' '.join(f'{l}:{losses[l]:.2f}' for l in EXITS) +
              f' | {(time.time() - t0) / done_this_call:.2f}s/step', flush=True)
    if step % args.save_every == 0 or step == args.steps:
        v = validate(); hist.append({'step': step, 'val': v})
        print(f'step {step} val agreement:', {l: round(a, 3) for l, (a, k) in v.items()}, flush=True)
        torch.save({'adapters': ad.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                    'step': step, 'hist': hist, 'args': vars(args)}, f'{out}/state.pt')
        torch.save(ad.state_dict(), f'{out}/adapters.pt')
        json.dump(hist, open(f'{out}/hist.json', 'w'), indent=1)
print('TRAIN_DONE' if step >= args.steps else f'PAUSED at {step}', flush=True)
