import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '..'))
import sys, os
sys.path.insert(0, f'{GC_ROOT}/green_code_upstream')
import torch, datasets
from stable_baselines3 import PPO
from transformers import AutoTokenizer
from src.models.opt.modeling_opt_ee_rl import OPTEESingleHeadRLHiddenState

MODEL = f'{GC_ROOT}/models/opt-java'
CKPT = f'{GC_ROOT}/rq1_reproduction/results/rl_checkpoints/opt_java__1787036086__opt_java_ppo/final_model'
EXITS = [3, 5, 7, 9, 11, 13, 15, 19, 23, 27]

tok = AutoTokenizer.from_pretrained(MODEL, use_fast=False)
m = OPTEESingleHeadRLHiddenState.from_pretrained(MODEL, exit_indices=EXITS, threshold=0.9,
                                                 device_map='cuda', mode='infer_ee', measure_rl_energy=False)
rl = PPO.load(CKPT, device='cuda')
m.model.decoder.set_RL_model(rl)
print('rl_model type:', type(m.model.decoder.rl_model))

log = []
for i, layer in enumerate(m.model.decoder.layers):
    orig = layer.forward
    def wrapped(hidden_states, *a, _i=i, _orig=orig, **kw):
        pkv = kw.get('past_key_value')
        log.append((_i, hidden_states.shape[1], None if pkv is None else pkv[0].shape[2]))
        return _orig(hidden_states, *a, **kw)
    layer.forward = wrapped

ds = datasets.load_dataset('google/code_x_glue_cc_code_completion_token', name='java', split='test')
code = ' '.join(ds[0]['code'][1:-1])
ids = tok(code, return_tensors='pt').input_ids[:, :60].cuda()
with torch.no_grad():
    out = m.generate(input_ids=ids, max_length=60 + 15, do_sample=False, num_beams=1)
print('exit layers per step:', m.get_exit_layers())
calls, cur = [], []
for e in log:
    if e[0] == 0 and cur:
        calls.append(cur); cur = []
    cur.append(e)
calls.append(cur)
for c in calls[:6]:
    print('call: layers run', len(c), '| seq_len', c[0][1], '| past_len per layer (first,last):', c[0][2], c[-1][2])
print('generation_config.use_cache:', m.generation_config.use_cache)
