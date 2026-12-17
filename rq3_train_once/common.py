import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '..'))
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, f'{GC_ROOT}/green_code_upstream')

ROOT = f'{GC_ROOT}/rq3_train_once'
LITE_DIR = f'{GC_ROOT}/models/opt-java'
BASE_ID = 'facebook/opt-2.7b'
PPO_CKPT = f'{GC_ROOT}/rq1_reproduction/results/rl_checkpoints/opt_java__1787036086__opt_java_ppo/final_model'
EXITS = [3, 5, 7, 9, 11, 13, 15, 19, 23, 27]
N_LAYERS = 32
CTX_FRAC = 0.2
MAX_NEW = 15
EVAL_DOMAINS = ['java_xglue', 'java_csn', 'javascript_csn', 'go_csn', 'python_csn', 'php_csn', 'ruby_csn']
HELDOUT = ['python_csn', 'php_csn', 'ruby_csn']
CODEBLEU_LANG = {'java_xglue': 'java', 'java_csn': 'java', 'javascript_csn': 'javascript', 'go_csn': 'go',
                 'python_csn': 'python', 'php_csn': 'php', 'ruby_csn': 'ruby'}


def load_codes(domain, split='test'):
    import datasets
    if domain == 'java_xglue':
        ds = datasets.load_dataset('google/code_x_glue_cc_code_completion_token', name='java', split=split)
        return [' '.join(ex['code'][1:-1]) for ex in ds]
    lang = domain.replace('_csn', '')
    ds = datasets.load_dataset('code_search_net', lang, split=split)
    out = []
    for ex in ds:
        toks = list(ex['func_code_tokens']) if ex['func_code_tokens'] else ex['whole_func_string'].split()
        out.append(' '.join(toks))
    return out


def eval_items(tok, domain, n=1000, split='test'):
    items = []
    for code in load_codes(domain, split)[: n + 1]:
        ids = tok(code)['input_ids']
        ctx = int(len(ids) * CTX_FRAC)
        if ctx > 2048:
            ctx = 2048 - 1 - MAX_NEW
        if ctx <= 0:
            continue
        items.append((ids, ctx))
    return items


class ExitAdapters(nn.Module):

    def __init__(self, exits=EXITS, d=2560, rank=0):
        super().__init__()
        self.exits = list(exits)
        self.lin = nn.ModuleDict({str(l): nn.Linear(d, d) for l in exits})
        for m in self.lin.values():
            nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)
        self.rank = rank
        if rank > 0:
            self.down = nn.ModuleDict({str(l): nn.Linear(d, rank) for l in exits})
            self.up = nn.ModuleDict({str(l): nn.Linear(rank, d) for l in exits})
            self.ln = nn.ModuleDict({str(l): nn.LayerNorm(d) for l in exits})
            for m in self.up.values():
                nn.init.zeros_(m.weight); nn.init.zeros_(m.bias)

    def forward(self, h, layer):
        k = str(layer)
        x = h.float()
        y = x + self.lin[k](x)
        if self.rank > 0:
            y = y + self.up[k](F.gelu(self.down[k](self.ln[k](x))))
        return y.to(h.dtype)


N_FEAT = 8


def dist_stats(logp):
    p = logp.exp()
    top = torch.topk(p, 2, dim=-1)
    ent = -(p * logp).sum(-1) / math.log(logp.shape[-1])
    return top.values[..., 0], top.values[..., 0] - top.values[..., 1], ent, top.indices[..., 0]


def features_offline(conf, margin, ent, top1, p_prevtop1, layers=EXITS):
    N, E = conf.shape
    agree = np.zeros((N, E), np.float32); agree[:, 1:] = (top1[:, 1:] == top1[:, :-1])
    conf_prev = np.zeros((N, E), np.float32); conf_prev[:, 1:] = conf[:, :-1]
    run = np.zeros((N, E), np.float32)
    for j in range(1, E):
        run[:, j] = np.where(agree[:, j] > 0, run[:, j - 1] + 1, 0)
    pp = p_prevtop1.astype(np.float32).copy(); pp[:, 0] = 0
    lay = np.broadcast_to(np.array(layers, np.float32) / (N_LAYERS - 1), (N, E))
    return np.stack([conf, margin, ent, lay, agree, conf_prev, np.minimum(run, 10) / 10, pp], -1).astype(np.float32)


def exit_features(logp, layer, prev):
    conf, margin, ent, top1 = dist_stats(logp)
    dev = logp.device
    if prev is None:
        z = torch.zeros((), device=dev)
        agree, conf_prev, run, pp = z, z, z, z
    else:
        agree = (top1 == prev['top1']).float()
        conf_prev = prev['conf']
        run = (prev['run'] + 1) * agree
        pp = logp[prev['top1']].exp()
    feat = torch.stack([conf, margin, ent, torch.tensor(layer / (N_LAYERS - 1), device=dev), agree, conf_prev,
                        torch.clamp(run, max=10) / 10, pp]).float()
    return feat, {'top1': top1, 'conf': conf, 'run': run}


class FeatureController(nn.Module):

    def __init__(self, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(N_FEAT, hidden), nn.Tanh(), nn.Linear(hidden, hidden), nn.Tanh(),
                                 nn.Linear(hidden, 1))
        self.register_buffer('mu', torch.zeros(N_FEAT)); self.register_buffer('sd', torch.ones(N_FEAT))
        self.threshold = 0.9

    def prob(self, feat):
        return torch.sigmoid(self.net((feat - self.mu) / self.sd)).squeeze(-1)


class PPOFeatController(nn.Module):

    def __init__(self, name):
        super().__init__()
        from stable_baselines3 import PPO
        pol = PPO.load(f'{ROOT}/ckpt/{name}', device='cuda').policy
        self.pi, self.act = pol.mlp_extractor.policy_net, pol.action_net
        nz = np.load(f'{ROOT}/ckpt/{name}_norm.npz')
        self.register_buffer('mu', torch.tensor(nz['mu'])); self.register_buffer('sd', torch.tensor(nz['sd']))
        self.cuda().eval()

    def prob(self, feat):
        return F.softmax(self.act(self.pi((feat - self.mu) / self.sd)), -1)[..., 1]


class LowRankHead(nn.Module):

    def __init__(self, path):
        super().__init__()
        st = torch.load(path, map_location='cuda')
        self.register_buffer('P', st['P'].half().cuda()); self.register_buffer('Q', st['Q'].half().cuda())

    def forward(self, x):
        return (x.half() @ self.Q.T) @ self.P.T


class ExitOPT:

    def __init__(self, hf_model, adapters=None, exits=EXITS, lowrank=None):
        self.m = hf_model.eval()
        self.dec = hf_model.model.decoder
        self.adapters = adapters
        self.exits = set(exits)
        self.exit_log = []
        self.lowrank = lowrank

    def _exit_x(self, h_last, layer):
        h = h_last if self.adapters is None else self.adapters(h_last, layer)
        return self.dec.final_layer_norm(h)

    def _exit_logp(self, h_last, layer):
        return F.log_softmax(self.m.lm_head(self._exit_x(h_last, layer)).float(), -1)

    def _decision_logp(self, h_last, layer):
        x = self._exit_x(h_last, layer)
        head = self.m.lm_head if self.lowrank is None else self.lowrank
        return F.log_softmax(head(x).float(), -1), x

    def _emit(self, x, logp):
        return int(logp.argmax()) if self.lowrank is None else int(self.m.lm_head(x).argmax())

    def _check_math(self, layer, h, pt, pc, pr, ctl):
        x = self._exit_x(h, layer)
        head = self.m.lm_head if self.lowrank is None else self.lowrank
        logp = F.log_softmax(head(x).float(), -1)
        top = torch.topk(logp, 2)
        conf, second, top1 = top.values[0].exp(), top.values[1].exp(), top.indices[0]
        ent = -(logp.exp() * logp).sum() / math.log(logp.shape[-1])
        valid = pt >= 0
        agree = ((top1 == pt) & valid).float()
        pp = torch.where(valid, logp.gather(0, pt.clamp(min=0).view(1))[0].exp(), torch.zeros_like(conf))
        run = (pr + 1) * agree
        lay = torch.full_like(conf, layer / (N_LAYERS - 1))
        feat = torch.stack([conf, conf - second, ent, lay, agree, pc, torch.clamp(run, max=10) / 10, pp]).float()
        p = conf if ctl is None else ctl.prob(feat)
        return p, top1, conf, run, x

    def enable_graphs(self, ctl):
        dev = 'cuda'
        self.g_h = torch.zeros(self.m.config.hidden_size, device=dev, dtype=self.m.dtype)
        pt0 = torch.full((), -1, dtype=torch.long, device=dev)
        pc0 = torch.zeros((), device=dev); pr0 = torch.zeros((), device=dev)
        self.g_init = (pt0, pc0, pr0)
        self.graphs, self.g_out, prev = {}, {}, self.g_init
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s), torch.no_grad():
            for _ in range(3):
                for l in sorted(self.exits):
                    self._check_math(l, self.g_h, *prev, ctl)
        torch.cuda.current_stream().wait_stream(s)
        with torch.no_grad():
            for l in sorted(self.exits):
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    out = self._check_math(l, self.g_h, *prev, ctl)
                self.graphs[l], self.g_out[l] = g, out
                prev = (out[1], out[2], out[3])
        self.graph_ctl = ctl

    @torch.no_grad()
    def step(self, input_ids, policy):
        from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask
        dec = self.dec
        bsz, seq = input_ids.shape
        attn = torch.ones(bsz, seq, device=input_ids.device, dtype=torch.long)
        x = dec.embed_tokens(input_ids)
        if dec.project_in is not None:
            x = dec.project_in(x)
        mask = _prepare_4d_causal_attention_mask(attn, (bsz, seq), x, 0)
        h = x + dec.embed_positions(attn, 0)
        prev = None
        kind = policy if isinstance(policy, str) else policy[0]
        for idx, layer in enumerate(dec.layers):
            h = layer(h, attention_mask=mask)[0]
            if kind == 'full' or idx not in self.exits:
                continue
            if kind == 'fixed':
                if idx == policy[1]:
                    return int(self._exit_logp(h[0, -1], idx).argmax()), idx
                continue
            if kind == 'ppo':
                pr = F.softmax(policy[1](h[0, -1].float()), 0)
                if pr[1] > 0.5 and pr[1] > policy[2]:
                    return int(self._exit_logp(h[0, -1], idx).argmax()), idx
                continue
            if getattr(self, 'graphs', None) and kind in ('conf', 'feature'):
                self.g_h.copy_(h[0, -1])
                self.graphs[idx].replay()
                p, top1, _, _, xe = self.g_out[idx]
                if float(p) >= policy[1 if kind == 'conf' else 2]:
                    return (int(top1) if self.lowrank is None else int(self.m.lm_head(xe).argmax())), idx
                continue
            logp, xe = self._decision_logp(h[0, -1], idx)
            if kind == 'conf':
                if float(logp.max().exp()) >= policy[1]:
                    return self._emit(xe, logp), idx
                continue
            if kind == 'feature':
                feat, prev = exit_features(logp, idx, prev)
                if float(policy[1].prob(feat)) >= policy[2]:
                    return self._emit(xe, logp), idx
                continue
            raise ValueError(kind)
        hl = dec.final_layer_norm(h[0, -1])
        if dec.project_out is not None:
            hl = dec.project_out(hl)
        return int(self.m.lm_head(hl).argmax()), N_LAYERS

    @torch.no_grad()
    def generate(self, ids, policy, max_new=MAX_NEW, eos=2):
        x = torch.tensor([ids], device='cuda')
        out, layers = [], []
        for _ in range(max_new):
            t, l = self.step(x, policy)
            out.append(t); layers.append(l)
            if t == eos:
                break
            x = torch.cat([x, torch.tensor([[t]], device='cuda')], 1)
        self.exit_log.extend(layers)
        return out, layers


def load_backbone(which, dtype=torch.float32):
    from transformers import OPTForCausalLM
    if which.startswith('anchored:'):
        m = OPTForCausalLM.from_pretrained(BASE_ID, torch_dtype=torch.float32)
        st = torch.load(f'{ROOT}/ckpt/{which.split(":")[1]}/lora.pt', map_location='cpu')
        i = 0
        with torch.no_grad():
            for layer in m.model.decoder.layers:
                for parent, names in [(layer.self_attn, ['q_proj', 'k_proj', 'v_proj', 'out_proj']), (layer, ['fc1', 'fc2'])]:
                    for n in names:
                        lin = getattr(parent, n)
                        lin.weight += st['scale'] * (st['lora'][f'{i}.B'].float() @ st['lora'][f'{i}.A'].float())
                        i += 1
        return m.to(dtype).cuda().eval()
    path = {'lite': LITE_DIR, 'base': BASE_ID}[which]
    return OPTForCausalLM.from_pretrained(path, torch_dtype=dtype).cuda().eval()


def load_adapters(run):
    sd = torch.load(f'{ROOT}/ckpt/{run}/adapters.pt', map_location='cuda')
    rank = sd['down.3.weight'].shape[0] if 'down.3.weight' in sd else 0
    ad = ExitAdapters(EXITS, rank=rank).cuda(); ad.load_state_dict(sd)
    return ad.eval()


def load_ppo_policy():
    from stable_baselines3 import PPO
    from src.models.rl.enviornments.sb3_torch_wrapper import SB3TorchWrapper
    return SB3TorchWrapper(PPO.load(PPO_CKPT, device='cuda'), device='cuda').eval()
