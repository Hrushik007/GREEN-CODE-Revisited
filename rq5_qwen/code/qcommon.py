import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import math
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, f'{GC_ROOT}/rq3_train_once')
from common import ExitAdapters, FeatureController

KV_ROOT = f'{GC_ROOT}/rq4_kv_cache'
QDIR = f'{GC_ROOT}/rq5_qwen'
QBASE = 'Qwen/Qwen2.5-Coder-1.5B'
QSMALL = 'Qwen/Qwen2.5-Coder-0.5B'
NL = 28
D = 1536
QEXITS = [3, 5, 7, 9, 11, 13, 15, 18, 21, 24]
LORA_TARGETS = [('self_attn', ['q_proj', 'k_proj', 'v_proj', 'o_proj']), ('mlp', ['gate_proj', 'up_proj', 'down_proj'])]


def load_q(which, dtype=torch.bfloat16, device='cuda'):
    from transformers import AutoModelForCausalLM
    mid = QSMALL if which == 'small' else QBASE
    m = AutoModelForCausalLM.from_pretrained(mid, torch_dtype=torch.float32 if which.startswith('anchored:') else dtype)
    if which.startswith('anchored:'):
        st = torch.load(f'{QDIR}/ckpt/{which.split(":")[1]}/lora.pt', map_location='cpu')
        i = 0
        with torch.no_grad():
            for layer in m.model.layers:
                for parent, names in LORA_TARGETS:
                    for n in names:
                        lin = getattr(getattr(layer, parent), n)
                        lin.weight += st['scale'] * (st['lora'][f'{i}.B'].float() @ st['lora'][f'{i}.A'].float())
                        i += 1
        m = m.to(dtype)
    return m.to(device).eval()


def load_qadapters(run, device='cuda'):
    ad = ExitAdapters(QEXITS, d=D).to(device)
    ad.load_state_dict(torch.load(f'{QDIR}/ckpt/{run}/adapters.pt', map_location=device))
    return ad.eval()


def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(QBASE)


def dist_stats(logp):
    p = logp.exp()
    top = torch.topk(p, 2, dim=-1)
    ent = -(p * logp).sum(-1) / math.log(logp.shape[-1])
    return top.values[..., 0], top.values[..., 0] - top.values[..., 1], ent, top.indices[..., 0]


def features_offline(conf, margin, ent, top1, p_prevtop1, layers=QEXITS):
    N, E = conf.shape
    agree = np.zeros((N, E), np.float32); agree[:, 1:] = (top1[:, 1:] == top1[:, :-1])
    conf_prev = np.zeros((N, E), np.float32); conf_prev[:, 1:] = conf[:, :-1]
    run = np.zeros((N, E), np.float32)
    for j in range(1, E):
        run[:, j] = np.where(agree[:, j] > 0, run[:, j - 1] + 1, 0)
    pp = p_prevtop1.astype(np.float32).copy(); pp[:, 0] = 0
    lay = np.broadcast_to(np.array(layers, np.float32) / (NL - 1), (N, E))
    return np.stack([conf, margin, ent, lay, agree, conf_prev, np.minimum(run, 10) / 10, pp], -1).astype(np.float32)


class SubsetLowRankHead(nn.Module):

    def __init__(self, path, device='cuda'):
        super().__init__()
        st = torch.load(path, map_location=device)
        self.register_buffer('P', st['P'].to(device).half()); self.register_buffer('Q', st['Q'].to(device).half())
        self.register_buffer('S', st['S'].to(device))

    def forward(self, x):
        return (x.half() @ self.Q.T) @ self.P.T
