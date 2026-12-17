import numpy as np, torch, torch.nn.functional as F
from transformers import AutoTokenizer
from common import EXITS, LITE_DIR, ROOT, ExitAdapters, eval_items, load_backbone

tok = AutoTokenizer.from_pretrained(LITE_DIR, use_fast=False)
items = eval_items(tok, 'java_xglue', 150)
ad = ExitAdapters(EXITS).cuda(); ad.load_state_dict(torch.load(f'{ROOT}/ckpt/lens_java/adapters.pt')); ad.eval()
for dtype in [torch.float16, torch.float32]:
    m = load_backbone('base', dtype); dec = m.model.decoder
    ag_eval = {l: [] for l in (3, 13, 27)}; ag_all = {l: [] for l in (3, 13, 27)}
    for ids, ctx in items:
        x = torch.tensor([ids[:min(len(ids), 512)]], device='cuda')
        with torch.no_grad(), torch.autocast('cuda', dtype=torch.bfloat16, enabled=dtype == torch.float16):
            hs = m(input_ids=x, output_hidden_states=True).hidden_states
            fin = m.lm_head(hs[32][0].float().to(m.lm_head.weight.dtype)).argmax(-1)
            for l in ag_eval:
                h = ad(hs[l + 1][0].float(), l)
                q = m.lm_head(dec.final_layer_norm(h.to(dtype)).to(m.lm_head.weight.dtype)).argmax(-1)
                a = (q == fin).float().cpu().numpy()
                ag_all[l].append(a)
                ag_eval[l].append(a[ctx - 1:ctx + 14])
    print(dtype, 'eval positions:', {l: round(float(np.concatenate(v).mean()), 3) for l, v in ag_eval.items()},
          '| all positions:', {l: round(float(np.concatenate(v).mean()), 3) for l, v in ag_all.items()}, flush=True)
    del m; torch.cuda.empty_cache()
