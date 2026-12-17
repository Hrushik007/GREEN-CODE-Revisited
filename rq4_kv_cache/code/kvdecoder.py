import os as _gc_os
GC_ROOT = _gc_os.environ.get('GC_ROOT') or _gc_os.path.abspath(_gc_os.path.join(_gc_os.path.dirname(_gc_os.path.abspath(__file__)), '../..'))
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, f'{GC_ROOT}/rq3_train_once')
from common import MAX_NEW, N_LAYERS, ExitOPT, exit_features


class KVExitOPT(ExitOPT):
    def __init__(self, hf_model, max_len=2100, **kw):
        super().__init__(hf_model, **kw)
        cfg = hf_model.config
        assert cfg.do_layer_norm_before, 'post-LN OPT not supported by the manual cached decoder'
        H, hd = cfg.num_attention_heads, cfg.hidden_size // cfg.num_attention_heads
        dt, dev = hf_model.dtype, 'cuda'
        self.K = torch.zeros(N_LAYERS, 1, H, max_len, hd, dtype=dt, device=dev)
        self.V = torch.zeros_like(self.K)
        self.H, self.hd, self.P = H, hd, 0
        self.fill_log = []

    def _kv(self, a, x):
        n = x.shape[1]
        k = a.k_proj(x).view(1, n, self.H, self.hd).transpose(1, 2)
        v = a.v_proj(x).view(1, n, self.H, self.hd).transpose(1, 2)
        return k, v

    def _layer(self, j, h):
        L = self.dec.layers[j]; a = L.self_attn
        n = h.shape[1]; P = self.P
        x = L.self_attn_layer_norm(h)
        q = a.q_proj(x).view(1, n, self.H, self.hd).transpose(1, 2)
        k, v = self._kv(a, x)
        self.K[j, :, :, P:P + n] = k; self.V[j, :, :, P:P + n] = v
        Kc, Vc = self.K[j, :, :, :P + n], self.V[j, :, :, :P + n]
        if n == 1:
            o = F.scaled_dot_product_attention(q, Kc, Vc)
        else:
            mask = torch.ones(n, P + n, dtype=torch.bool, device=h.device).tril(P)
            o = F.scaled_dot_product_attention(q, Kc, Vc, attn_mask=mask)
        h = h + a.out_proj(o.transpose(1, 2).reshape(1, n, -1))
        return h + L.fc2(L.activation_fn(L.fc1(L.final_layer_norm(h))))

    def _fill(self, j, h):
        L = self.dec.layers[j]
        k, v = self._kv(L.self_attn, L.self_attn_layer_norm(h))
        self.K[j, :, :, self.P:self.P + 1] = k; self.V[j, :, :, self.P:self.P + 1] = v

    def _embed(self, ids):
        dec = self.dec
        n = ids.shape[1]
        x = dec.embed_tokens(ids)
        if dec.project_in is not None:
            x = dec.project_in(x)
        attn = torch.ones(1, self.P + n, device=ids.device, dtype=torch.long)
        return x + dec.embed_positions(attn, self.P)

    def _final(self, h_last):
        hl = self.dec.final_layer_norm(h_last)
        if self.dec.project_out is not None:
            hl = self.dec.project_out(hl)
        return int(self.m.lm_head(hl).argmax())

    def _decide(self, idx, hv, policy, state):
        kind = policy if isinstance(policy, str) else policy[0]
        if kind == 'full' or idx not in self.exits:
            return None
        if kind == 'fixed':
            return int(self._exit_logp(hv, idx).argmax()) if idx == policy[1] else None
        if kind == 'ppo':
            pr = F.softmax(policy[1](hv.float()), 0)
            if pr[1] > 0.5 and pr[1] > policy[2]:
                return int(self._exit_logp(hv, idx).argmax())
            return None
        if getattr(self, 'graphs', None) and kind in ('conf', 'feature'):
            self.g_h.copy_(hv)
            self.graphs[idx].replay()
            p, top1, _, _, xe = self.g_out[idx]
            if float(p) >= policy[1 if kind == 'conf' else 2]:
                return int(top1) if self.lowrank is None else int(self.m.lm_head(xe).argmax())
            return None
        logp, xe = self._decision_logp(hv, idx)
        if kind == 'conf':
            return self._emit(xe, logp) if float(logp.max().exp()) >= policy[1] else None
        if kind == 'feature':
            feat, state[0] = exit_features(logp, idx, state[0])
            return self._emit(xe, logp) if float(policy[1].prob(feat)) >= policy[2] else None
        raise ValueError(kind)

    @torch.no_grad()
    def generate(self, ids, policy, max_new=MAX_NEW, eos=2):
        self.P = 0
        x = torch.tensor([ids], device='cuda')
        h = self._embed(x)
        for j in range(N_LAYERS):
            h = self._layer(j, h)
        self.P = x.shape[1]
        t = self._final(h[0, -1])
        out, layers = [t], [N_LAYERS]
        while len(out) < max_new and t != eos:
            h = self._embed(torch.tensor([[t]], device='cuda'))
            state, tok, ex = [None], None, N_LAYERS
            for j in range(N_LAYERS):
                h = self._layer(j, h)
                tok = self._decide(j, h[0, -1], policy, state)
                if tok is not None:
                    ex = j
                    for s in range(j + 1, N_LAYERS):
                        self._fill(s, h)
                    break
            if tok is None:
                tok = self._final(h[0, -1])
            self.fill_log.append(N_LAYERS - 1 - ex if ex < N_LAYERS else 0)
            self.P += 1
            t = tok; out.append(t); layers.append(ex)
        self.exit_log.extend(layers)
        return out, layers


class HFGen:

    def __init__(self, hf_model, n_layers):
        self.m, self.n = hf_model, n_layers
        self.exit_log = []

    @torch.no_grad()
    def generate(self, ids, policy, max_new=MAX_NEW, eos=2):
        x = torch.tensor([ids], device='cuda')
        o = self.m.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=max_new, do_sample=False,
                            use_cache=True, eos_token_id=eos, pad_token_id=1, num_beams=1)
        out = o[0, x.shape[1]:].tolist()
        if eos in out:
            out = out[:out.index(eos) + 1]
        layers = [self.n - 1] * len(out)
        self.exit_log.extend(layers)
        return out, layers
