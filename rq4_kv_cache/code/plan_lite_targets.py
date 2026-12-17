import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import json, sys
import numpy as np, torch
sys.path.insert(0, f'{GC_ROOT}/rq3_train_once')
from common import FeatureController, ROOT
from offline_lib import load, sequential, stats, calibrate
cfg = 'lite_lr'
z = load(cfg, 'ctrl_calib')
ck = torch.load(f'{ROOT}/ckpt/controller_{cfg}_s0.pt', map_location='cpu')
c = FeatureController(); c.load_state_dict(ck['state']); c.eval()
with torch.no_grad():
    sc = c.prob(torch.tensor(z['X'])).numpy()
targets = [0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.98]
th = calibrate(sc, z, targets)
for t in targets:
    s = stats(z, sequential(sc, th[t]))
    print(f'target={t:<5} theta={th[t]:.4f} save={s["compute_saving"]:.3f} agree={s["agree"]:.3f}')
json.dump({str(k): float(v) for k, v in th.items()}, open(f'{GC_ROOT}/rq4_kv_cache/out/theta_targets_lite_lr.json', 'w'), indent=1)
