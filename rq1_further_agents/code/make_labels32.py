#!/usr/bin/env python3
import json, sys

import numpy as np
import datasets
from transformers import AutoTokenizer

path = sys.argv[1]
meta = json.load(open(f'{path}/meta.json'))
info = np.load(f'{path}/info.npy')
fam = meta['family'] if 'family' in meta else 'opt'
tok = AutoTokenizer.from_pretrained(meta.get('tokenizer') or meta['model'], use_fast=(fam != 'opt'))
ds = datasets.load_dataset('google/code_x_glue_cc_code_completion_token', name=meta.get('dataset', 'java'), split='train')
lab = np.full((len(info), 32), -1, np.int64)
cache = {}
for i, (s, ctx) in enumerate(info[:, :2]):
    if ctx <= 0:
        continue
    s = int(s)
    if s not in cache:
        cache[s] = tok(' '.join(ds[s]['code'][1:-1]))['input_ids']
    ids = cache[s][ctx:ctx + 32]
    lab[i, :len(ids)] = ids
old = np.load(f'{path}/labels.npy')
assert (old[:, :old.shape[1]][info[:, 1] > 0] == lab[:, :old.shape[1]][info[:, 1] > 0]).all(), 'mismatch with recorded labels'
np.save(f'{path}/labels32.npy', lab)
print('LABELS32_DONE', path, lab.shape)
