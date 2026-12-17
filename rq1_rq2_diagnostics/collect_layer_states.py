#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '..'))
import argparse, os, sys, time
sys.path.insert(0, f'{GC_ROOT}/green_code_upstream')
import numpy as np
import torch
import torch.nn.functional as F
import datasets
from transformers import AutoTokenizer
from stable_baselines3 import PPO

from src.models.opt.modeling_opt_ee_rl import OPTEESingleHeadRLHiddenState
from src.models.rl.enviornments.sb3_torch_wrapper import SB3TorchWrapper

EXITS = [3, 5, 7, 9, 11, 13, 15, 19, 23, 27]
LAYERS = EXITS + [31]
BACKBONES = {'opt-java': f'{GC_ROOT}/models/opt-java', 'opt-base': 'facebook/opt-2.7b'}
CKPT = f'{GC_ROOT}/rq1_reproduction/results/rl_checkpoints/opt_java__1787036086__opt_java_ppo/final_model'
OUT = f'{GC_ROOT}/rq1_rq2_diagnostics/out'


def load_domain(name):
    if name == 'java_xglue':
        ds = datasets.load_dataset('google/code_x_glue_cc_code_completion_token', name='java', split='test')
        return [' '.join(ex['code'][1:-1]) for ex in ds]
    lang = name.replace('_csn', '')
    ds = datasets.load_dataset('code_search_net', lang, split='test')
    out = []
    for ex in ds:
        toks = list(ex['func_code_tokens']) if ex['func_code_tokens'] else ex['whole_func_string'].split()
        out.append(' '.join(toks))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--backbone', default='opt-java', choices=list(BACKBONES))
    ap.add_argument('--domains', nargs='+', default=['java_xglue', 'java_csn', 'javascript_csn', 'go_csn'])
    ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--ctx_frac', type=float, default=0.2)
    ap.add_argument('--max_new', type=int, default=15)
    ap.add_argument('--dtype', default='float32', choices=['float32', 'float16'])
    ap.add_argument('--hidden_per_sample', type=int, default=3, help='tokens/sample whose hidden states are kept')
    args = ap.parse_args()

    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    path = BACKBONES[args.backbone]
    tok = AutoTokenizer.from_pretrained(path, use_fast=False)
    model = OPTEESingleHeadRLHiddenState.from_pretrained(path, mode='infer', device_map='cuda',
                                                         torch_dtype=getattr(torch, args.dtype)).eval()
    dec = model.model.decoder
    agent = None
    if args.backbone == 'opt-java':
        agent = SB3TorchWrapper(PPO.load(CKPT, device='cuda'), device='cuda').eval()

    for dom in args.domains:
        t0 = time.time()
        codes = load_domain(dom)
        rec = {k: [] for k in ['sample', 'offset', 'ctx_len', 'label', 'pred', 'correct', 'conf', 'margin',
                               'entropy', 'p_exit', 'label_logprob']}
        hid, hid_meta = [], []
        n_used = 0
        for si, code in enumerate(codes[:args.n]):
            ids = tok(code)['input_ids']
            ctx = int(len(ids) * args.ctx_frac)
            if ctx > 2048:
                ctx = 2048 - 1 - args.max_new
            if ctx <= 0:
                continue
            end = min(len(ids), ctx + args.max_new)
            if end <= ctx:
                continue
            x = torch.tensor(ids[:end], device='cuda').unsqueeze(0)
            with torch.no_grad():
                out = model(input_ids=x, output_hidden_states=True, return_dict=True)
                hs = out.hidden_states
                pos = torch.arange(ctx - 1, end - 1, device='cuda')
                labels = x[0, ctx:end]
                per_layer = []
                for l in LAYERS:
                    raw = hs[l + 1][0, pos]
                    h = raw if l == 31 else dec.final_layer_norm(raw)
                    logits = model.lm_head(h).float()
                    lp = F.log_softmax(logits, -1)
                    p = lp.exp()
                    top2 = p.topk(2, -1)
                    pred = top2.indices[:, 0]
                    ent = -(p * lp).sum(-1)
                    if agent is not None and l != 31:
                        pe = F.softmax(agent(raw.float()), -1)[:, 1]
                    else:
                        pe = torch.full((len(pos),), float('nan'), device='cuda')
                    per_layer.append(dict(pred=pred, correct=(pred == labels), conf=top2.values[:, 0],
                                          margin=top2.values[:, 0] - top2.values[:, 1], entropy=ent, p_exit=pe,
                                          label_logprob=lp.gather(-1, labels[:, None])[:, 0]))
                T = len(pos)
                for k in ['pred', 'correct', 'conf', 'margin', 'entropy', 'p_exit', 'label_logprob']:
                    rec[k].append(torch.stack([d[k] for d in per_layer], 1).cpu().numpy())
                rec['sample'].append(np.full(T, si)); rec['offset'].append(np.arange(T))
                rec['ctx_len'].append(np.full(T, ctx)); rec['label'].append(labels.cpu().numpy())
                if agent is not None and args.hidden_per_sample > 0:
                    pick = rng.choice(T, size=min(T, args.hidden_per_sample), replace=False)
                    hsel = torch.stack([hs[l + 1][0, pos[pick]] for l in EXITS], 1)
                    hid.append(hsel.half().cpu().numpy())
                    hid_meta.append(np.stack([np.full(len(pick), si), pick], 1))
            n_used += 1
        arrs = {k: np.concatenate(v) for k, v in rec.items()}
        arrs['layers'] = np.array(LAYERS)
        fn = f'{OUT}/tf_{args.backbone}_{dom}.npz'
        np.savez_compressed(fn, **arrs)
        if hid:
            np.savez(f'{OUT}/hidden_{args.backbone}_{dom}.npz', h=np.concatenate(hid), meta=np.concatenate(hid_meta))
        acc = arrs['correct'].mean(0)
        print(f'[{args.backbone} | {dom}] samples={n_used} tokens={len(arrs["label"])} '
              f'mean_ctx={arrs["ctx_len"].mean():.0f} acc@L3={acc[0]:.3f} acc@final={acc[-1]:.3f} '
              f'({time.time() - t0:.0f}s)', flush=True)


if __name__ == '__main__':
    main()
