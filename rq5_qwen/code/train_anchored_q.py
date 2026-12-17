#!/usr/bin/env python3
import argparse, json, math, os, time
import datasets
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from qcommon import LORA_TARGETS, NL, QDIR, QEXITS, D, ExitAdapters, load_q, tokenizer

ap = argparse.ArgumentParser()
ap.add_argument('--run', default='qanc_a5')
ap.add_argument('--rank', type=int, default=16)
ap.add_argument('--anchor', type=float, default=5.0)
ap.add_argument('--seq', type=int, default=512)
ap.add_argument('--bs', type=int, default=1)
ap.add_argument('--accum', type=int, default=8)
ap.add_argument('--lr', type=float, default=2e-4)
ap.add_argument('--steps', type=int, default=1500)
ap.add_argument('--save_every', type=int, default=250)
ap.add_argument('--seed', type=int, default=0)
args = ap.parse_args()
out = f'{QDIR}/ckpt/{args.run}'; os.makedirs(out, exist_ok=True)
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


model = load_q('base', torch.bfloat16)
for p in model.parameters():
    p.requires_grad_(False)
loras = []
for layer in model.model.layers:
    for parent, names in LORA_TARGETS:
        for n in names:
            lo = LoRALinear(getattr(getattr(layer, parent), n), args.rank); setattr(getattr(layer, parent), n, lo); loras.append(lo)
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
model.config.use_cache = False
ad = ExitAdapters(QEXITS, d=D).cuda()
params = [p for m in loras for p in (m.A, m.B)] + list(ad.parameters())
print(f'trainable params: {sum(p.numel() for p in params) / 1e6:.1f}M', flush=True)
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1, (s + 1) / 50) * 0.5 * (1 + math.cos(math.pi * min(s, args.steps) / args.steps)))
train = np.load(f'{QDIR}/data/java_train_tokens.npy')
step, hist = 0, []
lora_state = lambda: {f'{i}.A': m.A.detach().cpu() for i, m in enumerate(loras)} | {f'{i}.B': m.B.detach().cpu() for i, m in enumerate(loras)}
if os.path.exists(f'{out}/state.pt'):
    st = torch.load(f'{out}/state.pt', map_location='cuda')
    for i, m in enumerate(loras):
        m.A.data.copy_(st['lora'][f'{i}.A']); m.B.data.copy_(st['lora'][f'{i}.B'])
    ad.load_state_dict(st['adapters']); opt.load_state_dict(st['opt']); sched.load_state_dict(st['sched'])
    step, hist = st['step'], st['hist']; rng = np.random.default_rng(args.seed + step)
    print(f'resumed at step {step}', flush=True)


def head(h):
    return model.lm_head(model.model.norm(h.to(torch.bfloat16))).float()


tok = tokenizer()
val_items = []
for c in list(datasets.load_dataset('code_search_net', 'java', split='validation').select(range(4000, 4200))['whole_func_string']):
    ids = tok(c)['input_ids'][:1024]; ctx = int(len(ids) * 0.2)
    if ctx > 0 and len(ids) > ctx:
        val_items.append((ids[:ctx + 15], ctx))


@torch.no_grad()
def validate():
    model.eval()
    ag = {l: [] for l in QEXITS + [NL - 1]}; klf = []
    for ids, ctx in val_items:
        x = torch.tensor([ids], device='cuda'); pos = slice(ctx - 1, len(ids) - 1)
        LoRALinear.enabled = False
        t = F.log_softmax(model(input_ids=x).logits[0, pos].float(), -1)
        LoRALinear.enabled = True
        o = model(input_ids=x, output_hidden_states=True)
        hs, tt = o.hidden_states, t.argmax(-1)
        sf = F.log_softmax(o.logits[0, pos].float(), -1)
        ag[NL - 1].append((sf.argmax(-1) == tt).float().mean().item()); klf.append((t.exp() * (t - sf)).sum(-1).mean().item())
        for l in QEXITS:
            ag[l].append((head(ad(hs[l + 1][0, pos].float(), l)).argmax(-1) == tt).float().mean().item())
    model.train()
    return {'agree': {l: float(np.mean(v)) for l, v in ag.items()}, 'final_kl_to_base': float(np.mean(klf))}


if step == 0:
    v = validate(); hist.append({'step': 0, **v})
    print('step 0 val:', {l: round(a, 3) for l, a in v['agree'].items()}, 'finalKL', round(v['final_kl_to_base'], 4), flush=True)
model.train(); t0, done = time.time(), 0
while step < args.steps:
    opt.zero_grad(set_to_none=True)
    logs = []
    for _ in range(args.accum):
        x = torch.tensor(np.stack([train[s:s + args.seq] for s in rng.integers(0, len(train) - args.seq - 1, args.bs)]),
                         device='cuda', dtype=torch.long)
        with torch.no_grad():
            LoRALinear.enabled = False
            lp_t = F.log_softmax(model(input_ids=x).logits.float(), -1)
            LoRALinear.enabled = True
            p_t = lp_t.exp()
        o = model(input_ids=x, output_hidden_states=True)
        loss = 0.0
        for l in QEXITS:
            lq = F.log_softmax(head(ad(o.hidden_states[l + 1].float(), l)), -1)
            loss = loss + (p_t * (lp_t - lq)).sum(-1).mean() / len(QEXITS)
        anc = (p_t * (lp_t - F.log_softmax(o.logits.float(), -1))).sum(-1).mean()
        ((loss + args.anchor * anc) / args.accum).backward(); logs.append((float(loss), float(anc)))
        del o, lp_t, p_t
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    opt.step(); sched.step(); step += 1; done += 1
    if step % 25 == 0:
        print(f'step {step} exitKL {np.mean([a for a, b in logs]):.3f} anchorKL {np.mean([b for a, b in logs]):.4f} '
              f'| {(time.time() - t0) / done:.2f}s/step', flush=True)
    if step % args.save_every == 0 or step == args.steps:
        v = validate(); hist.append({'step': step, **v})
        print(f'step {step} val:', {l: round(a, 3) for l, a in v['agree'].items()}, 'finalKL', round(v['final_kl_to_base'], 4), flush=True)
        torch.save({'lora': lora_state(), 'adapters': ad.state_dict(), 'opt': opt.state_dict(), 'sched': sched.state_dict(),
                    'step': step, 'hist': hist, 'args': vars(args)}, f'{out}/state.pt')
        torch.save({'lora': lora_state(), 'rank': args.rank, 'scale': 2.0}, f'{out}/lora.pt')
        torch.save(ad.state_dict(), f'{out}/adapters.pt')
        json.dump(hist, open(f'{out}/hist.json', 'w'), indent=1)
print('TRAIN_DONE', flush=True)
