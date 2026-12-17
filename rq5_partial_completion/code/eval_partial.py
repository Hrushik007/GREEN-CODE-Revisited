#!/usr/bin/env python3
import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import argparse, gc, json, os, sys, time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

sys.path.insert(0, f'{GC_ROOT}/rq5_partial_completion/code')
import partial_bench as pb

OUT = f'{pb.PARTIAL_ROOT}/out/partial'; os.makedirs(OUT, exist_ok=True)


def opt_setup():
    sys.path.insert(0, f'{GC_ROOT}/rq3_train_once'); sys.path.insert(0, f'{GC_ROOT}/rq4_kv_cache/code')
    from transformers import AutoTokenizer, OPTForCausalLM, StoppingCriteria, StoppingCriteriaList
    from common import LITE_DIR, ROOT, N_LAYERS, FeatureController, LowRankHead, load_adapters, load_backbone, load_ppo_policy
    from kvdecoder import HFGen, KVExitOPT
    KV_ROOT = f'{GC_ROOT}/rq4_kv_cache'; ANC_RUN = 'anchored_a5'
    tok = AutoTokenizer.from_pretrained(LITE_DIR, use_fast=False)
    BB = {'lite': ('lite', None, 'lite'), 'base': ('base', None, None), 'anc': (f'anchored:{ANC_RUN}', ANC_RUN, f'anchored_{ANC_RUN}')}
    HF = {'base8': ('facebook/opt-2.7b', 32), 'opt13': ('facebook/opt-1.3b', 24), 'opt350': ('facebook/opt-350m', 24)}

    class StopKV(KVExitOPT):
        @torch.no_grad()
        def generate(self, ids, policy, max_new=15, eos=2, stop=None):
            self.P = 0
            x = torch.tensor([ids], device='cuda')
            h = self._embed(x)
            for j in range(N_LAYERS):
                h = self._layer(j, h)
            self.P = x.shape[1]
            t = self._final(h[0, -1])
            out, layers = [t], [N_LAYERS]
            while len(out) < max_new and t != eos and not (stop and stop(out)):
                h = self._embed(torch.tensor([[t]], device='cuda'))
                state, tk, ex = [None], None, N_LAYERS
                for j in range(N_LAYERS):
                    h = self._layer(j, h)
                    tk = self._decide(j, h[0, -1], policy, state)
                    if tk is not None:
                        ex = j
                        for s in range(j + 1, N_LAYERS):
                            self._fill(s, h)
                        break
                if tk is None:
                    tk = self._final(h[0, -1])
                self.P += 1
                t = tk; out.append(t); layers.append(ex)
            self.exit_log.extend(layers)
            return out, layers

    class StopHF(HFGen):
        @torch.no_grad()
        def generate(self, ids, policy, max_new=15, eos=2, stop=None):
            x = torch.tensor([ids], device='cuda'); n0 = x.shape[1]

            class C(StoppingCriteria):
                def __call__(self, input_ids, scores, **kw):
                    return bool(stop(input_ids[0, n0:].tolist()))
            o = self.m.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=max_new, do_sample=False, use_cache=True,
                                eos_token_id=eos, pad_token_id=1, num_beams=1,
                                stopping_criteria=StoppingCriteriaList([C()]) if stop else None)
            out = o[0, n0:].tolist()
            if eos in out:
                out = out[:out.index(eos) + 1]
            layers = [self.n - 1] * len(out)
            self.exit_log.extend(layers)
            return out, layers

    def controller(feat_cfg, target, seed=0):
        ck = torch.load(f'{ROOT}/ckpt/controller_{feat_cfg}_s{seed}.pt', map_location='cuda')
        c = FeatureController().cuda(); c.load_state_dict(ck['state']); c.eval()
        return ('feature', c, {float(k): v for k, v in ck['theta'].items()}[target])

    def policy(pol, feat_cfg):
        if pol == 'full':
            return 'full'
        if pol == 'gc':
            return ('ppo', load_ppo_policy(), 0.9)
        if pol.startswith('fix'):
            return ('fixed', int(pol[3:]))
        if pol.startswith('tgt'):
            kind, c, _ = controller(feat_cfg, 0.9)
            f = f'{ROOT}/sweep/theta_targets.json' if feat_cfg.startswith('anchored') else f'{KV_ROOT}/out/theta_targets_{feat_cfg}.json'
            return (kind, c, json.load(open(f))[str(int(pol[3:]) / 100)])
        if pol.startswith('ctrl'):
            t, s = (pol[4:].split('s') + ['0'])[:2]
            return controller(feat_cfg, int(t) / 100, int(s))
        raise ValueError(pol)

    cache = {}

    def build(cfg):
        bbname, pol = cfg.split('_', 1)
        if bbname in HF:
            cache.clear(); gc.collect(); torch.cuda.empty_cache()
            mid, n = HF[bbname]
            if bbname == 'base8':
                from transformers import BitsAndBytesConfig
                m = OPTForCausalLM.from_pretrained(mid, quantization_config=BitsAndBytesConfig(load_in_8bit=True), device_map={'': 0})
            else:
                m = OPTForCausalLM.from_pretrained(mid, torch_dtype=torch.float32).cuda()
            return StopHF(m.eval(), n), 'full', 32 if bbname == 'base8' else n
        half = bbname.endswith('16')
        bb, adrun, feat_cfg = BB[bbname[:-2] if half else bbname]
        key = (bb, half)
        if key not in cache:
            cache.clear(); gc.collect(); torch.cuda.empty_cache()
            cache[key] = load_backbone(bb, torch.float16 if half else torch.float32)
        cheap = not (pol in ('full', 'gc') or pol.startswith('fix'))
        lr = LowRankHead(f'{ROOT}/ckpt/lowrank_{feat_cfg}_r512.pt') if cheap else None
        model = StopKV(cache[key], adapters=load_adapters(adrun) if (adrun and pol != 'full') else None, lowrank=lr)
        p = policy(pol, feat_cfg + '_lr' if cheap else feat_cfg)
        if cheap:
            model.enable_graphs(p[1])
        return model, p, N_LAYERS

    enc = lambda s: tok(s)['input_ids']
    dec = lambda ids: tok.decode(ids, skip_special_tokens=True)
    return build, enc, dec, 2


def qwen_setup():
    sys.path.insert(0, f'{GC_ROOT}/rq5_qwen/code')
    import eval_passk as ep
    from qcommon import tokenizer
    tok = tokenizer()

    def build(cfg):
        gc.collect(); torch.cuda.empty_cache()
        d, p = ep.build(cfg)
        return d, p, d.NL
    return build, (lambda s: tok(s)['input_ids']), (lambda ids: tok.decode(ids, skip_special_tokens=True)), (151643,)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--family', choices=['opt', 'qwen'], required=True)
    ap.add_argument('--configs', nargs='+', required=True)
    ap.add_argument('--langs', nargs='+', default=pb.LANGS)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--tag', default='')
    args = ap.parse_args()
    from zeus.monitor import ZeusMonitor
    mon = ZeusMonitor(gpu_indices=[0])
    build, enc, dec, eos = opt_setup() if args.family == 'opt' else qwen_setup()
    for cfg in args.configs:
        todo = [l for l in args.langs if not os.path.exists(f'{OUT}/{cfg}{args.tag}__{l}.json')]
        if not todo:
            continue
        model, pol, nl = build(cfg)
        kw = dict(eos=eos) if args.family == 'qwen' else dict(eos=eos)
        for lang in todo:
            its = pb.items(lang)[:args.limit]
            for it in its[:2]:
                model.generate(enc(it['prompt']), pol, max_new=16, **kw)
            model.exit_log = []
            recs, t0 = [], time.time()
            for it in its:
                ids = enc(it['prompt'])
                max_new = min(384, 2 * len(enc(it['ref'])) + 32)
                stop = lambda out, L=lang: pb.stopped(dec(out), L)
                mon.begin_window('g', sync_execution=True)
                out, layers = model.generate(ids, pol, max_new=max_new, stop=stop, **kw)
                meas = mon.end_window('g', sync_execution=True)
                raw = dec(out)
                recs.append(dict(id=it['id'], completion=pb.truncate(raw, lang), n_new=len(out), max_new=max_new,
                                 closed=pb.stopped(raw, lang), layers=layers, energy=meas.gpu_energy[0], time=meas.time))
            wall = time.time() - t0
            with ThreadPoolExecutor(8 if lang == 'java' else 16) as ex:
                passed = list(ex.map(lambda pr: pb.run_program(pb.program(pr[0], pr[1]['completion']), lang), zip(its, recs)))
            for r, ok in zip(recs, passed):
                r['passed'] = bool(ok)
            tm = pb.text_metrics([r['completion'] for r in recs], [it['ref'] for it in its], lang)
            flat = [min(l + 1, nl) for r in recs for l in r['layers']]
            res = dict(cfg=cfg, family=args.family, lang=lang, n=len(recs), pass1=float(np.mean(passed)),
                       energy_J=float(np.sum([r['energy'] for r in recs])), time_s=float(np.sum([r['time'] for r in recs])),
                       tokens=int(sum(r['n_new'] for r in recs)), closed=float(np.mean([r['closed'] for r in recs])),
                       mean_layers=float(np.mean(flat)), n_layers=nl, wall_s=wall, metrics=tm, records=recs)
            res['J_per_token'] = res['energy_J'] / res['tokens']; res['ms_per_token'] = 1000 * res['time_s'] / res['tokens']
            json.dump(res, open(f'{OUT}/{cfg}{args.tag}__{lang}.json', 'w'))
            print(f"[{lang} | {cfg}] pass@1={res['pass1']:.3f} rougeL={tm['rougeL']:.3f} bleu={tm['bleu']:.3f} chrF={tm['chrf']:.1f} "
                  f"codebleu={tm['codebleu']:.3f} EM={tm['em']:.3f} ES={tm['es']:.3f} | E/item={res['energy_J'] / res['n']:.1f}J "
                  f"{res['J_per_token']:.3f}J/tok {res['ms_per_token']:.1f}ms/tok layers={res['mean_layers']:.1f}/{nl} "
                  f"closed={res['closed']:.2f} ({wall:.0f}s)", flush=True)
        model = pol = None; gc.collect(); torch.cuda.empty_cache()
    print('PARTIAL_DONE', flush=True)


if __name__ == '__main__':
    main()
