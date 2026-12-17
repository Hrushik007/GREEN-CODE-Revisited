import torch

from kvdecoder import N_LAYERS, KVExitOPT


class KVExitOPTLagged(KVExitOPT):
    @torch.no_grad()
    def generate(self, ids, policy, max_new=15, eos=2):
        assert policy[0] == 'feature' and getattr(self, 'graphs', None), 'lagged checks need the fused controller'
        theta = policy[2]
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
            tok, last, pending = None, N_LAYERS, None
            for j in range(N_LAYERS):
                h = self._layer(j, h)
                if pending is not None:
                    pj, (p, top1, _, _, xe), h_exit = pending
                    pending = None
                    if float(p) >= theta:
                        tok = int(top1) if self.lowrank is None else int(self.m.lm_head(xe).argmax())
                        for s in range(j + 1, N_LAYERS):
                            self._fill(s, h_exit)
                        last = j
                        break
                if j in self.exits:
                    self.g_h.copy_(h[0, -1])
                    self.graphs[j].replay()
                    pending = (j, self.g_out[j], h.clone())
            if tok is None:
                tok = self._final(h[0, -1])
            self.P += 1
            t = tok; out.append(t); layers.append(last)
        self.exit_log.extend(layers)
        return out, layers
