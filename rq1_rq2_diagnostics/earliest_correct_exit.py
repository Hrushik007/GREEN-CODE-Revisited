import os

import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'out')
for d in ['java_xglue', 'java_csn', 'javascript_csn', 'go_csn']:
    c = np.load(f'{OUT}/tf_opt-java_{d}.npz')['correct']
    feasible = c.any(1)
    first = np.where(feasible, c.argmax(1), -1)
    print(f'{d:15s} tokens with a correct exit {feasible.mean():.3f} | earliest correct exit at layer 3 {(first[feasible] == 0).mean():.3f}'
          f' | final layer correct when layer 3 is {c[c[:, 0], -1].mean():.3f}')
