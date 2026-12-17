import numpy as np
import gymnasium as gym
from gymnasium import spaces


def load_rmsnorm(model_dir):
    import glob, json
    from safetensors import safe_open
    eps = json.load(open(f'{model_dir}/config.json')).get('rms_norm_eps', 1e-5)
    for f in glob.glob(f'{model_dir}/*.safetensors'):
        with safe_open(f, 'np') as s:
            ks = [k for k in s.keys() if k.endswith('norm.weight') and 'layers' not in k]
            if ks:
                return s.get_tensor(ks[0]).astype(np.float32), float(eps)
    raise FileNotFoundError('final norm weight not found in ' + model_dir)


class Pool:
    def __init__(self, path, mmap=True, rmsnorm=None):
        self.rmsnorm = rmsnorm
        self.preds = np.load(f'{path}/preds.npy', mmap_mode='r' if mmap else None)
        self.hid = np.load(f'{path}/hid.npy', mmap_mode='r' if mmap else None)
        self.labels = np.load(f'{path}/labels32.npy') if __import__('os').path.exists(f'{path}/labels32.npy') else np.load(f'{path}/labels.npy')
        self.info = np.load(f'{path}/info.npy')
        import json
        self.meta = json.load(open(f'{path}/meta.json'))
        self.layer_pos = {l: k for k, l in enumerate(self.meta['layers'])}
        self.valid = np.where(self.info[:, 1] > 0)[0]
        fp = f'{path}/frac.npy'
        self.frac = np.load(fp) if __import__('os').path.exists(fp) else None

    def obs(self, h):
        if self.rmsnorm is None:
            return h
        w, eps = self.rmsnorm
        h = np.asarray(h, np.float32)
        return (h / np.sqrt((h * h).mean(-1, keepdims=True) + eps) * w).astype(np.float32)


class _Rec:

    def __init__(self, pool, r, forced):
        self.pool, self.r = pool, r
        self.n = int(pool.info[r, 2] if forced else pool.info[r, 3])
        self.ctx = int(pool.info[r, 1])
        self.pred = np.asarray(pool.preds[r])

    def label(self, t, final=False):
        if final:
            return int(self.pred[t, -1]) if t < self.n else None
        lab = self.pool.labels
        if t >= lab.shape[1]:
            raise IndexError(f'label position {t} not stored')
        v = int(lab[self.r, t])
        return None if v < 0 else v

    def hidden(self, t, l):
        return self.pool.obs(np.asarray(self.pool.hid[self.r, t, self.pool.layer_pos[l]], dtype=np.float32))


class _Base(gym.Env):
    def __init__(self, pool, num_layers=32, allowed_exits=(3, 5, 7, 9, 11, 13, 15, 19, 23, 27), seed=0,
                 order='random', hidden=None):
        super().__init__()
        self.pool, self.num_layers, self.allowed_exits = pool, num_layers, list(allowed_exits)
        self.rng = np.random.default_rng(seed)
        self.order, self.cursor = order, 0
        self.action_space = spaces.Discrete(2)
        self.observation_space = spaces.Box(low=-np.inf, high=np.inf, shape=(hidden or pool.meta['hidden'],),
                                            dtype=np.float32)
        self.done = False
        self.draws = []
        self.last_exit_hist = []
        self._load(forced=True)
        self.layer_state = self.allowed_exits[0]
        self.allowed_exits_idx = 0
        self.last_episode_steps = 0
        self.last_episode_reward = 0
        self.current_step = 0
        self.current_token = 0

    def _draw(self):
        if self.order == 'forced':
            r = int(self.pool.valid[self.cursor % len(self.pool.valid)]); self.cursor += 1
            return r
        return int(self.rng.choice(self.pool.valid))

    def _load(self, forced):
        r = self._draw()
        self.rec = _Rec(self.pool, r, forced)
        self.draws.append(r)
        self.current_ctx = self.rec.ctx
        self.states_length = self.rec.n
        self.current_token = 0
        self.ptr = 0

    def _obs(self):
        return self.rec.hidden(self.ptr, self.layer_state)

    def _pred(self, layer):
        return int(self.rec.pred[self.ptr, layer])


class RandReplay(_Base):
    final_label = False

    def _label(self):
        return self.rec.label(self.current_token, final=self.final_label)

    def get_optimal_exit_point(self, label):
        exit_index = -1
        last_layer_token = self._pred(-1)
        first_last_match = -1
        for idx in range(self.num_layers):
            p = self._pred(idx)
            if p == label and exit_index == -1:
                exit_index = idx
            if p == last_layer_token and first_last_match == -1:
                first_last_match = idx
        return exit_index, first_last_match, last_layer_token

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.last_episode_reward = 0
        self.last_episode_steps = 0
        self._load(forced=False)
        self.current_step = 0
        self.current_token = 0
        self.done = False
        self.layer_state = self.allowed_exits[0]
        label = self._label()
        current_optimal = -1 if label is None else self.get_optimal_exit_point(label)[0]
        if current_optimal <= 0:
            while current_optimal <= 0:
                if (self.current_token + 1) >= self.states_length or self.current_ctx < self.current_token:
                    self._load(forced=False)
                    self.current_step = 0
                    self.current_token = 0
                    self.done = False
                    self.layer_state = self.allowed_exits[0]
                    label = self._label()
                    current_optimal = -1 if label is None else self.get_optimal_exit_point(label)[0]
                else:
                    self.current_token += 1
                    self.ptr = self.current_token
                    self.allowed_exits_idx = 0
                    self.layer_state = self.allowed_exits[self.allowed_exits_idx]
                    label = self._label()
                    if label is None:
                        continue
                    current_optimal = self.get_optimal_exit_point(label)[0]
        return self.rec.hidden(0, self.allowed_exits[0]), {}

    def step(self, action):
        if self.done:
            raise Exception("Step called on a done environment. Please reset.")
        label = self._label()
        if label is None:
            return np.zeros(self.observation_space.shape, np.float32), 0, True, False, {}
        optimal, first_last_match, last_layer_token = self.get_optimal_exit_point(label)
        reward = self.compute_reward(action, label, optimal)
        if action >= 1:
            self.current_token += 1
            if self.current_token + 1 < self.states_length:
                self.ptr = self.current_token
                self.last_exit_hist.append(self.allowed_exits[self.allowed_exits_idx])
                self.allowed_exits_idx = 0
                self.layer_state = self.allowed_exits[self.allowed_exits_idx]
            label = self._label()
            if label is None:
                self.done = True
                return np.zeros(self.observation_space.shape, np.float32), 0, True, False, {}
            optimal = self.get_optimal_exit_point(label)[0]
            if optimal <= 0 and not self.done:
                if not self.get_next_feasible():
                    return np.zeros(self.observation_space.shape, np.float32), 0, True, False, {}
            self.current_step += 1
        else:
            if self.layer_state == self.allowed_exits[-1] and (self.current_token + 1) < self.states_length:
                self.layer_state = 0
                self.current_token += 1
                self.ptr = self.current_token
                self.current_step += 1
            elif self.layer_state == self.allowed_exits[-1]:
                self.current_step += 1
            else:
                self.allowed_exits_idx = (self.allowed_exits_idx + 1) % len(self.allowed_exits)
                self.layer_state = self.allowed_exits[self.allowed_exits_idx]
        if self.current_step > 14:
            self.done = True
        self.last_episode_steps += 1
        self.last_episode_reward += reward
        return self._obs(), reward, self.done, False, {}

    def get_next_feasible(self):
        current_optimal = -1
        while current_optimal <= 0:
            if (self.current_token + 1) >= self.states_length or self.current_ctx <= self.current_token:
                self._load(forced=True)
                self.done = False
                self.layer_state = self.allowed_exits[0]
                label = self._label()
                current_optimal = -1 if label is None else self.get_optimal_exit_point(label)[0]
            else:
                self.current_token += 1
                self.ptr = self.current_token
                self.last_exit_hist.append(self.allowed_exits[self.allowed_exits_idx])
                self.allowed_exits_idx = 0
                self.layer_state = self.allowed_exits[self.allowed_exits_idx]
                label = self._label()
                if label is None:
                    return False
                current_optimal = self.get_optimal_exit_point(label)[0]
        return True

    def is_best_exit(self, optimal_exit_layer, curr_layer):
        if optimal_exit_layer not in self.allowed_exits:
            for exit_layer in self.allowed_exits:
                if exit_layer > optimal_exit_layer:
                    return curr_layer == exit_layer
            return False
        return curr_layer == optimal_exit_layer

    def get_next_layer_norm(self, layer_norm):
        layer_num = layer_norm * (self.num_layers - 1)
        for layer in self.allowed_exits:
            if layer > layer_num:
                return layer / (self.num_layers - 1)
        return 1

    @staticmethod
    def scale(data, min_val, max_val, min_range=-1, max_range=1):
        return (data - min_val) / (max_val - min_val) * (max_range - min_range) + min_range

    def compute_reward(self, action, label, optimal):
        L = self.num_layers - 1
        curr_layer_norm = np.float32(self.layer_state / L)
        optimal_norm = np.float32(optimal / L)
        pred = self._pred(self.layer_state)
        reward = 0
        if action == 1:
            if pred == label and self.is_best_exit(optimal, self.layer_state):
                reward = 1
            elif pred == label:
                reward -= (curr_layer_norm - optimal_norm) * L
            else:
                if curr_layer_norm < optimal_norm:
                    reward -= (optimal_norm - curr_layer_norm) * L
                else:
                    reward -= 1
        else:
            if curr_layer_norm < optimal_norm:
                reward = 1
            elif self.layer_state == self.allowed_exits[-1]:
                reward -= self.allowed_exits[-1]
            else:
                reward -= (self.get_next_layer_norm(curr_layer_norm) - optimal_norm) * L
        if reward < 0:
            reward = self.scale(reward, -self.allowed_exits[-1], 0, -1, 0)
        return float(reward)


class RandFinal(RandReplay):
    final_label = True


class ScaledReplay(_Base):
    def get_optimal_exit_point(self):
        last_layer_token = self._pred(-1)
        first_last_match = -1
        for idx in range(self.num_layers):
            if self._pred(idx) == last_layer_token and first_last_match == -1:
                first_last_match = idx
        return first_last_match, last_layer_token

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.last_episode_reward = 0
        self.last_episode_steps = 0
        self.allowed_exits_idx = 0
        self._load(forced=False)
        self.current_step = 0
        self.current_token = 0
        self.done = False
        self.layer_state = self.allowed_exits[0]
        return self._obs(), {}

    def step(self, action):
        if self.done:
            raise Exception("Step called on a done environment. Please reset.")
        flm, last = self.get_optimal_exit_point()
        if flm == -1:
            flm = self.num_layers - 1
        reward = self.compute_reward(action, flm, last)
        zero = np.zeros(self.observation_space.shape, np.float32)
        if action >= 1:
            self.current_step += 1
            if self.current_token + 1 < self.states_length:
                self.current_token += 1
                self.ptr = self.current_token
                self.last_exit_hist.append(self.allowed_exits[self.allowed_exits_idx])
                self.allowed_exits_idx = 0
                self.layer_state = self.allowed_exits[self.allowed_exits_idx]
            else:
                return zero, reward, True, False, {}
        else:
            if self.layer_state == self.allowed_exits[-1] and (self.current_token + 1) < self.states_length:
                self.layer_state = 0
                self.current_token += 1
                self.ptr = self.current_token
                self.current_step += 1
            elif self.layer_state == self.allowed_exits[-1]:
                return zero, reward, True, False, {}
            else:
                self.allowed_exits_idx = (self.allowed_exits_idx + 1) % len(self.allowed_exits)
                self.layer_state = self.allowed_exits[self.allowed_exits_idx]
        if self.current_step > 14:
            self.done = True
        self.last_episode_steps += 1
        self.last_episode_reward += reward
        return self._obs(), reward, self.done, False, {}

    def is_best_exit(self, optimal_exit_layer, curr_layer):
        return RandReplay.is_best_exit(self, optimal_exit_layer, curr_layer)

    def get_next_layer_norm(self, layer_norm):
        return RandReplay.get_next_layer_norm(self, layer_norm)

    def compute_reward(self, action, flm, last_layer_pred):
        L = self.num_layers - 1
        curr_layer_norm = np.float32(self.layer_state / L)
        optimal_norm = np.float32(flm / L)
        layer = self.layer_state
        try:
            index = self.allowed_exits.index(layer)
        except ValueError:
            index = 0
        position = index / (len(self.allowed_exits) - 1)
        alpha, beta, gamma = 0.75, 1, 1
        reward = 0
        if action == 1:
            if self.is_best_exit(flm, layer):
                reward = position
            elif self._pred(self.layer_state) == last_layer_pred:
                reward -= (curr_layer_norm - optimal_norm) * L * alpha
            else:
                if curr_layer_norm < optimal_norm:
                    reward -= (optimal_norm - curr_layer_norm) * L * beta
                else:
                    reward -= 1
        else:
            if curr_layer_norm < optimal_norm:
                reward = position
            else:
                reward -= (self.get_next_layer_norm(curr_layer_norm) - optimal_norm) * L * gamma
        if reward < 0:
            reward = RandReplay.scale(reward, -(self.allowed_exits[-1] * gamma), 0, -1, 0)
        return float(reward)


class AlignReplay(_Base):

    def __init__(self, pool, *a, alpha=1.0, beta=1.0, gamma=1.0, eps=0.1, max_frac=0.5, **k):
        self.alpha, self.beta, self.gamma, self.eps = alpha, beta, gamma, eps
        self._max_frac = max_frac
        super().__init__(pool, *a, **k)

    def _draw(self):
        if not hasattr(self, '_valid_reset'):
            f = getattr(self.pool, 'frac', None)
            v = self.pool.valid
            self._valid_reset = v if f is None else v[f[v] <= self._max_frac]
        if self.order == 'forced':
            r = int(self.pool.valid[self.cursor % len(self.pool.valid)]); self.cursor += 1
            return r
        return int(self.rng.choice(self._valid_reset))

    def get_optimal_exit_point(self):
        last_layer_token = self._pred(-1)
        first_last_match = -1
        for idx in range(self.num_layers):
            if self._pred(idx) == last_layer_token and first_last_match == -1:
                first_last_match = idx
        return first_last_match, last_layer_token

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.last_episode_reward = 0
        self.last_episode_steps = 0
        self.allowed_exits_idx = 0
        self._load(forced=False)
        self.current_step = 0
        self.current_token = 0
        self.done = False
        self.layer_state = self.allowed_exits[0]
        return self._obs(), {}

    def step(self, action):
        if self.done:
            raise Exception("Step called on a done environment. Please reset.")
        flm, last = self.get_optimal_exit_point()
        if flm == -1:
            flm = self.num_layers - 1
        reward = self.compute_reward(action, flm, last)
        zero = np.zeros(self.observation_space.shape, np.float32)
        if action >= 1:
            self.current_step += 1
            if self.current_token + 1 < self.states_length:
                self.current_token += 1
                self.ptr = self.current_token
                self.last_exit_hist.append(self.allowed_exits[self.allowed_exits_idx])
                self.allowed_exits_idx = 0
                self.layer_state = self.allowed_exits[self.allowed_exits_idx]
            else:
                return zero, reward, True, False, {}
        else:
            if self.layer_state == self.allowed_exits[-1] and (self.current_token + 1) < self.states_length:
                self.layer_state = self.allowed_exits[0]
                self.current_token += 1
                self.ptr = self.current_token
                self.current_step += 1
                if flm == self.num_layers - 1:
                    reward = 1
            elif self.layer_state == self.allowed_exits[-1]:
                if flm == self.num_layers - 1:
                    reward = 1
                return zero, reward, True, False, {}
            else:
                self.allowed_exits_idx = (self.allowed_exits_idx + 1) % len(self.allowed_exits)
                self.layer_state = self.allowed_exits[self.allowed_exits_idx]
        if self.current_step > 14:
            self.done = True
        self.last_episode_steps += 1
        self.last_episode_reward += reward
        return self._obs(), reward, self.done, False, {}

    def is_best_exit(self, optimal_exit_layer, curr_layer):
        return RandReplay.is_best_exit(self, optimal_exit_layer, curr_layer)

    def get_next_layer_norm(self, layer_norm):
        return RandReplay.get_next_layer_norm(self, layer_norm)

    def compute_reward(self, action, flm, last_layer_pred):
        L = self.num_layers - 1
        curr_layer_norm = np.float32(self.layer_state / L)
        optimal_norm = np.float32(flm / L)
        reward = 0
        if action == 1:
            if self.is_best_exit(flm, self.layer_state):
                reward = 1
            elif self._pred(self.layer_state) == last_layer_pred:
                reward -= (curr_layer_norm - optimal_norm) * L * self.alpha
            else:
                if curr_layer_norm < optimal_norm:
                    reward -= (optimal_norm - curr_layer_norm) * L * self.beta
                else:
                    reward -= self.eps
        else:
            if curr_layer_norm < optimal_norm:
                reward = 1
            else:
                reward -= (self.get_next_layer_norm(curr_layer_norm) - optimal_norm) * L * self.gamma
        reward = RandReplay.scale(reward, -(self.allowed_exits[-1] * self.gamma), 0, -1, 0)
        return float(reward)


ENVS = {'rand': RandReplay, 'scaled': ScaledReplay, 'randfinal': RandFinal, 'align': AlignReplay}
