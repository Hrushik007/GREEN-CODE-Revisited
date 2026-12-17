#!/usr/bin/env python3
import argparse, json, math, os, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoTokenizer
from common import BASE_ID, EXITS, LITE_DIR, ROOT, ExitAdapters, eval_items, load_backbone, load_codes

ap = argparse.ArgumentParser()
ap.add_argument('--run', default='anchored_java')
ap.add_argument('--init_lens', default='lens_java')
ap.add_argument('--rank', type=int, default=16)
ap.add_argument('--anchor', type=float, default=1.0)
ap.add_argument('--seq', type=int, default=512)
ap.add_argument('--bs', type=int, default=2)
ap.add_argument('--accum', type=int, default=4)
ap.add_argument('--lr', type=float, default=2e-4)
ap.add_argument('--steps', type=int, default=1500)
ap.add_argument('--save_every', type=int, default=250)
ap.add_argument('--max_steps_this_call', type=int, default=10 ** 9)
ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()
out = f'{ROOT}/ckpt/{args.run}'; os.makedirs(out, exist_ok=True)
torch.manual_seed(args.seed); rng = np.random.default_rng(args.seed)


class LoRALinear(nn.Module):
    enabled = True

    def __init__(self, base, r):
        super().__init__()
        self.base = base
        self.A = nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / math.sqrt(base.in_features))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        self.scale = 2.0

    def forward(self, x):
        y = self.base(x)
        if LoRALinear.enabled:
            y = y + (x.to(self.A.dtype) @ self.A.t() @ self.B.t() * self.scale).to(y.dtype)
        return y


def add_lora(model, r):
    mods = []
    for layer in model.model.decoder.layers:
        for parent, names in [(layer.self_attn, ['q_proj', 'k_proj', 'v_proj', 'out_proj']), (layer, ['fc1', 'fc2'])]:
            for n in names:
                lo = LoRALinear(getattr(parent, n), r); setattr(parent, n, lo); mods.append(lo)
    return mods


tok = AutoTokenizer.from_pretrained(BASE_ID, use_fast=False)
train = np.load(f'{ROOT}/ckpt/tokens_java_xglue_train.npy')
model = load_backbone('base', torch.float16)
for p in model.parameters():
    p.requires_grad_(False)
loras = add_lora(model, args.rank)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
model.config.use_cache = False
dec = model.model.decoder
ad = ExitAdapters(EXITS).cuda()
ad.load_state_dict(torch.load(f'{ROOT}/ckpt/{args.init_lens}/adapters.pt', map_location='cuda'))
params = [p for m in loras for p in (m.A, m.B)] + list(ad.parameters())
print(f'trainable params: {sum(p.numel() for p in params) / 1e6:.1f}M', flush=True)
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
scaler = torch.amp.GradScaler('cuda', init_scale=2 ** 12)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
step, hist = 0, []


def lora_state():
    return {f'{i}.A': m.A.detach().cpu() for i, m in enumerate(loras)} | {f'{i}.B': m.B.detach().cpu() for i, m in enumerate(loras)}


if os.path.exists(f'{out}/state.pt'):
    st = torch.load(f'{out}/state.pt', map_location='cuda')
    for i, m in enumerate(loras):
        m.A.data.copy_(st['lora'][f'{i}.A']); m.B.data.copy_(st['lora'][f'{i}.B'])
    ad.load_state_dict(st['adapters']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
    scaler.load_state_dict(st['scaler'])
    step, hist = st['step'], st['hist']; rng = np.random.default_rng(args.seed + step)
    print(f'resumed at step {step}', flush=True)


def head(h):
    return model.lm_head(dec.final_layer_norm(h.to(torch.float16))).float()


lite_tok = AutoTokenizer.from_pretrained(LITE_DIR, use_fast=False)
val_rows = load_codes('java_xglue', 'validation')[4000:4200]
val_items = []
for c in val_rows:
    ids = lite_tok(c)['input_ids'][:1024]; ctx = int(len(ids) * 0.2)
    if ctx > 0 and len(ids) > ctx:
        val_items.append((ids[:ctx + 15], ctx))


@torch.no_grad()
def validate():
    model.eval()
    ag = {l: [] for l in EXITS + [31]}; klf = []
    for ids, ctx in val_items:
        x = torch.tensor([ids], device='cuda'); pos = slice(ctx - 1, len(ids) - 1)
        LoRALinear.enabled = False
        t = F.log_softmax(model.lm_head(model(input_ids=x, output_hidden_states=True).hidden_states[32][0, pos]).float(), -1)
        LoRALinear.enabled = True
        hs = model(input_ids=x, output_hidden_states=True).hidden_states
        tt = t.argmax(-1)
        sf = F.log_softmax(model.lm_head(hs[32][0, pos]).float(), -1)
        ag[31].append((sf.argmax(-1) == tt).float().mean().item()); klf.append((t.exp() * (t - sf)).sum(-1).mean().item())
        for l in EXITS:
            ag[l].append((head(ad(hs[l + 1][0, pos].float(), l)).argmax(-1) == tt).float().mean().item())
    model.train()
    return {'agree': {l: float(np.mean(v)) for l, v in ag.items()}, 'final_kl_to_base': float(np.mean(klf))}


if step == 0:
    v = validate(); hist.append({'step': 0, **v})
    print('step 0 val:', {l: round(a, 3) for l, a in v['agree'].items()}, 'finalKL', round(v['final_kl_to_base'], 4), flush=True)

model.train(); t0, done = time.time(), 0
while step < args.steps and done < args.max_steps_this_call:
    opt.zero_grad(set_to_none=True)
    logs = []
    for _ in range(args.accum):
        x = torch.tensor(np.stack([train[s:s + args.seq] for s in rng.integers(0, len(train) - args.seq - 1, args.bs)]),
                         device='cuda', dtype=torch.long)
        with torch.no_grad():
            LoRALinear.enabled = False
            lp_t = F.log_softmax(model.lm_head(model(input_ids=x, output_hidden_states=True).hidden_states[32]).float(), -1)
            LoRALinear.enabled = True
            p_t = lp_t.exp()
        hs = model(input_ids=x, output_hidden_states=True).hidden_states
        loss = 0.0
        for l in EXITS:
            lq = F.log_softmax(head(ad(hs[l + 1].float(), l)), -1)
            loss = loss + (p_t * (lp_t - lq)).sum(-1).mean() / len(EXITS)
        lf = F.log_softmax(model.lm_head(hs[32]).float(), -1)
        anc = (p_t * (lp_t - lf)).sum(-1).mean()
        tot = (loss + args.anchor * anc) / args.accum
        scaler.scale(tot).backward(); logs.append((float(loss), float(anc)))
        del hs, lp_t, p_t, lf, tot
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    scaler.step(opt); scaler.update(); sched.step(); step += 1; done += 1
    if step % 25 == 0:
        print(f'step {step} exitKL {np.mean([a for a, b in logs]):.3f} anchorKL {np.mean([b for a, b in logs]):.4f} '
              f'| {(time.time() - t0) / done:.2f}s/step', flush=True)
    if step % args.save_every == 0 or step == args.steps:
        v = validate(); hist.append({'step': step, **v})
        print(f'step {step} val:', {l: round(a, 3) for l, a in v['agree'].items()}, 'finalKL',
              round(v['final_kl_to_base'], 4), flush=True)
        torch.save({'lora': lora_state(), 'adapters': ad.state_dict(), 'opt': opt.state_dict(),
                    'sched': sched.state_dict(), 'scaler': scaler.state_dict(), 'step': step, 'hist': hist, 'args': vars(args)}, f'{out}/state.pt')
        torch.save({'lora': lora_state(), 'rank': args.rank, 'scale': 2.0}, f'{out}/lora.pt')
        torch.save(ad.state_dict(), f'{out}/adapters.pt')
        json.dump(hist, open(f'{out}/hist.json', 'w'), indent=1)
print('TRAIN_DONE' if step >= args.steps else f'PAUSED at {step}', flush=True)
