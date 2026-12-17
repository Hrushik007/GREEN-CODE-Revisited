import torch
from transformers import AutoTokenizer
from stable_baselines3 import PPO
from common import LITE_DIR, PPO_CKPT, EXITS, ExitOPT, eval_items, load_backbone, load_ppo_policy
from src.models.opt.modeling_opt_ee_rl import OPTEESingleHeadRLHiddenState

N = 40
tok = AutoTokenizer.from_pretrained(LITE_DIR, use_fast=False)
items = eval_items(tok, 'javascript_csn', N)


def repo_gen(model, ids, ctx):
    x = torch.tensor([ids[:ctx]], device='cuda')
    out = model.generate(input_ids=x, attention_mask=torch.ones_like(x), pad_token_id=tok.eos_token_id,
                         max_length=ctx + 15, do_sample=False, num_beams=1)
    return out[0][ctx:ctx + 15].tolist()


ref = {}
m = OPTEESingleHeadRLHiddenState.from_pretrained(LITE_DIR, mode='infer', device_map='cuda')
ref['full'] = [repo_gen(m, ids, ctx) for ids, ctx in items]
del m; torch.cuda.empty_cache()
m = OPTEESingleHeadRLHiddenState.from_pretrained(LITE_DIR, exit_indices=EXITS, threshold=0.9, device_map='cuda',
                                                 mode='infer_ee', measure_rl_energy=False)
m.model.decoder.set_RL_model(PPO.load(PPO_CKPT, device='cuda'))
ref['ppo'] = [repo_gen(m, ids, ctx) for ids, ctx in items]
ref_layers = list(m.get_exit_layers())
del m; torch.cuda.empty_cache()

eo = ExitOPT(load_backbone('lite'))
mine_full = [eo.generate(ids[:ctx], 'full')[0] for ids, ctx in items]
pol = load_ppo_policy()
eo.exit_log = []
mine_ppo = [eo.generate(ids[:ctx], ('ppo', pol, 0.9))[0] for ids, ctx in items]
for k, mine in [('full', mine_full), ('ppo', mine_ppo)]:
    same = sum(a == b for a, b in zip(ref[k], mine))
    tok_same = sum(sum(x == y for x, y in zip(a, b)) for a, b in zip(ref[k], mine))
    tot = sum(len(a) for a in ref[k])
    print(f'{k}: identical sequences {same}/{len(items)} | identical tokens {tok_same}/{tot}')
L = min(len(ref_layers), len(eo.exit_log))
print('ppo exit layers identical:', sum(a == b for a, b in zip(ref_layers[:L], eo.exit_log[:L])), '/', L,
      '| repo L3 share', round(sum(l == 3 for l in ref_layers) / len(ref_layers), 3),
      '| ExitOPT L3 share', round(sum(l == 3 for l in eo.exit_log) / len(eo.exit_log), 3))
