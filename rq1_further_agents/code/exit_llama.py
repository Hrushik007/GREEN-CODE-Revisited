import torch
import torch.nn.functional as F

LLAMA_EXITS = [3, 5, 7, 9, 11, 13, 17, 21, 25]


class ExitLlama:
    def __init__(self, hf_model, exits=LLAMA_EXITS):
        self.m = hf_model.eval()
        self.mm = hf_model.model
        self.exits = set(exits)
        self.NL = hf_model.config.num_hidden_layers
        self.exit_log = []
        self.obs_norm = False

    @torch.no_grad()
    def step(self, input_ids, policy):
        mm = self.mm
        seq = input_ids.shape[1]
        h = mm.embed_tokens(input_ids)
        pos = torch.arange(seq, device=input_ids.device)[None]
        pe = mm.rotary_emb(h, pos)
        mask = mm._update_causal_mask(None, h, pos[0], None, False)
        kind = policy if isinstance(policy, str) else policy[0]
        for idx, layer in enumerate(mm.layers):
            h = layer(h, attention_mask=mask, position_ids=pos, position_embeddings=pe, cache_position=pos[0])[0]
            if kind == 'full' or idx not in self.exits:
                continue
            if kind == 'fixed':
                if idx == policy[1]:
                    return int(self.m.lm_head(mm.norm(h[0, -1])).argmax()), idx
                continue
            if kind == 'ppo':
                ob = mm.norm(h[0, -1]) if self.obs_norm else h[0, -1]
                pr = F.softmax(policy[1](ob.float()), 0)
                if pr[1] > 0.5 and pr[1] > policy[2]:
                    return int(self.m.lm_head(mm.norm(h[0, -1])).argmax()), idx
                continue
            raise ValueError(kind)
        return int(self.m.lm_head(mm.norm(h[0, -1])).argmax()), self.NL

    @torch.no_grad()
    def generate(self, ids, policy, max_new=15, eos=None):
        eos = self.m.config.eos_token_id if eos is None else eos
        eos = set(eos) if isinstance(eos, (list, tuple)) else {eos}
        x = torch.tensor([ids], device='cuda')
        out, layers = [], []
        for _ in range(max_new):
            t, l = self.step(x, policy)
            out.append(t); layers.append(l)
            if t in eos:
                break
            x = torch.cat([x, torch.tensor([[t]], device='cuda')], 1)
        self.exit_log.extend(layers)
        return out, layers


def check_exit_llama(model, tok, texts, n=4):
    d = ExitLlama(model); ok = 0
    for t in texts[:n]:
        ids = tok(t)['input_ids'][:64]
        a, _ = d.generate(ids, 'full')
        b = model.generate(torch.tensor([ids], device='cuda'), max_new_tokens=15, do_sample=False, use_cache=False,
                           pad_token_id=tok.eos_token_id)[0, len(ids):].tolist()
        ok += a == b[:len(a)]
    return ok, n
