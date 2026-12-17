#!/usr/bin/env python3
import json, sys
import numpy as np
import torch
from common import FeatureController, ROOT
from offline_lib import load, sequential, stats

cfg, out_name = sys.argv[1], sys.argv[2]
lite = load('lite', 'ctrl_calib')
gc = stats(lite, sequential(np.where(lite['ppo_pexit'] > 0.5, lite['ppo_pexit'], 0), 0.9))
z = load(cfg, 'ctrl_calib')
ck = torch.load(f'{ROOT}/ckpt/controller_{cfg}_s0.pt', map_location='cpu')
c = FeatureController(); c.load_state_dict(ck['state']); c.eval()
with torch.no_grad():
    sc = c.prob(torch.tensor(z['X'])).numpy()
grid = np.linspace(0.005, 0.95, 800)
th = float(min(grid, key=lambda t: abs(stats(z, sequential(sc, t))['compute_saving'] - gc['compute_saving'])))
s = stats(z, sequential(sc, th))
json.dump({'theta': th, 'gc_calib_saving': gc['compute_saving'], 'calib': s}, open(f'{ROOT}/out/{out_name}', 'w'), indent=1)
print(f'{cfg}: matched theta {th:.4f} | GC calib saving {gc["compute_saving"]:.3f} acc {gc["acc"]:.3f} | '
      f'train-once calib saving {s["compute_saving"]:.3f} acc {s["acc"]:.3f}')
