import math

import torch
import torch.nn.functional as F
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

from qcommon import NL, QEXITS


class KVExitQwen:
    def __init__(self, m, adapters=None, lowrank=None, exits=QEXITS, max_len=8192):
        self.m, self.mm = m.eval(), m.model
        cfg = m.config
        self.H, self.KVH = cfg.num_attention_heads, cfg.num_key_value_heads
        self.hd = cfg.hidden_size // self.H
        self.adapters, self.lowrank, self.exits = adapters, lowrank, set(exits)
        dev, dt = next(m.parameters()).device, m.dtype
        self.dev = dev
        self.K = torch.zeros(cfg.num_hidden_layers, 1, self.KVH, max_len, self.hd, dtype=dt, device=dev)
        self.V = torch.zeros_like(self.K)
        self.P = 0
        self.NL = cfg.num_hidden_layers
        self.exit_log, self.graphs = [], None

    def _rope(self, h, n):
        pos = torch.arange(self.P, self.P + n, device=self.dev)[None]
        return self.mm.rotary_emb(h, pos)

    def _layer(self, j, h, cs):
        L = self.mm.layers[j]; a = L.self_attn
        n, P = h.shape[1], self.P
        x = L.input_layernorm(h)
        q = a.q_proj(x).view(1, n, self.H, self.hd).transpose(1, 2)
        k = a.k_proj(x).view(1, n, self.KVH, self.hd).transpose(1, 2)
        v = a.v_proj(x).view(1, n, self.KVH, self.hd).transpose(1, 2)
        q, k = apply_rotary_pos_emb(q, k, *cs)
        self.K[j, :, :, P:P + n] = k; self.V[j, :, :, P:P + n] = v
        Kc, Vc = self.K[j, :, :, :P + n], self.V[j, :, :, :P + n]
        if n == 1:
            o = F.scaled_dot_product_attention(q, Kc, Vc, enable_gqa=True)
        else:
            mask = torch.ones(n, P + n, dtype=torch.bool, device=self.dev).tril(P)
            o = F.scaled_dot_product_attention(q, Kc, Vc, attn_mask=mask, enable_gqa=True)
        h = h + a.o_proj(o.transpose(1, 2).reshape(1, n, -1))
        return h + L.mlp(L.post_attention_layernorm(h))

    def _fill(self, j, h, cs):
        L = self.mm.layers[j]; a = L.self_attn
        x = L.input_layernorm(h)
        k = a.k_proj(x).view(1, 1, self.KVH, self.hd).transpose(1, 2)
        v = a.v_proj(x).view(1, 1, self.KVH, self.hd).transpose(1, 2)
        k = apply_rotary_pos_emb(k, k, *cs)[0]
        self.K[j, :, :, self.P:self.P + 1] = k; self.V[j, :, :, self.P:self.P + 1] = v

    def _exit_x(self, h, layer):
        return self.mm.norm(h if self.adapters is None else self.adapters(h, layer))

    def _full_tok(self, x):
        return int(self.m.lm_head(x).argmax())

    def _check_math(self, layer, h, pt, pc, pr, ctl):
        x = self._exit_x(h, layer)
        logp = F.log_softmax(self.lowrank(x).float(), -1)
        top = torch.topk(logp, 2)
        conf, second, top1 = top.values[0].exp(), top.values[1].exp(), top.indices[0]
        ent = -(logp.exp() * logp).sum() / math.log(logp.shape[-1])
        valid = pt >= 0
        agree = ((top1 == pt) & valid).float()
        pp = torch.where(valid, logp.gather(0, pt.clamp(min=0).view(1))[0].exp(), torch.zeros_like(conf))
        run = (pr + 1) * agree
        lay = torch.full_like(conf, layer / (NL - 1))
        feat = torch.stack([conf, conf - second, ent, lay, agree, pc, torch.clamp(run, max=10) / 10, pp]).float()
        return ctl.prob(feat), top1, conf, run, x

    def enable_graphs(self, ctl):
        self.g_h = torch.zeros(self.m.config.hidden_size, device=self.dev, dtype=self.m.dtype)
        self.g_init = (torch.full((), -1, dtype=torch.long, device=self.dev), torch.zeros((), device=self.dev),
                       torch.zeros((), device=self.dev))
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

    def _decide(self, j, hv, policy):
        kind = policy if isinstance(policy, str) else policy[0]
        if kind == 'full' or j not in self.exits:
            return None
        if kind == 'fixed':
            return self._full_tok(self._exit_x(hv, j)) if j == policy[1] else None
        if kind == 'feature':
            self.g_h.copy_(hv)
            self.graphs[j].replay()
            p, _, _, _, xe = self.g_out[j]
            return self._full_tok(xe) if float(p) >= policy[2] else None
        raise ValueError(kind)

    @torch.no_grad()
    def generate(self, ids, policy, max_new=512, eos=(151643,), stop=None):
        self.P = 0
        x = torch.tensor([ids], device=self.dev)
        h = self.mm.embed_tokens(x); cs = self._rope(h, x.shape[1])
        for j in range(self.NL):
            h = self._layer(j, h, cs)
        self.P = x.shape[1]
        t = self._full_tok(self.mm.norm(h[0, -1]))
        out, layers = [t], [self.NL]
        while len(out) < max_new and t not in eos and not (stop and stop(out)):
            h = self.mm.embed_tokens(torch.tensor([[t]], device=self.dev)); cs = self._rope(h, 1)
            tok, ex = None, self.NL
            for j in range(self.NL):
                h = self._layer(j, h, cs)
                tok = self._decide(j, h[0, -1], policy)
                if tok is not None:
                    ex = j
                    for s in range(j + 1, self.NL):
                        self._fill(s, h, cs)
                    break
            if tok is None:
                tok = self._full_tok(self.mm.norm(h[0, -1]))
            self.P += 1
            t = tok; out.append(t); layers.append(ex)
        self.exit_log.extend(layers)
        return out, layers
