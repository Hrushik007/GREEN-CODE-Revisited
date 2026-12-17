import numpy as np
from common import EXITS, N_LAYERS, ROOT, features_offline

COST = np.array([l + 1 for l in EXITS] + [N_LAYERS])
GRID = np.concatenate([np.linspace(0.05, 0.95, 91), np.linspace(0.951, 0.9995, 50)])


def load(config, s):
    z = dict(np.load(f'{ROOT}/out/features/{config}/{s}.npz'))
    z['X'] = features_offline(z['conf'], z['margin'], z['ent'], z.get('atop1', z['top1']), z['pprev'])
    z['agree'] = z['top1'] == z['final_top1'][:, None]
    return z


def sequential(score, theta):
    m = score >= theta
    return np.where(m.any(1), m.argmax(1), len(EXITS))


def stats(z, choice):
    n = len(choice)
    pred = np.where(choice < len(EXITS), z['top1'][np.arange(n), np.minimum(choice, len(EXITS) - 1)], z['final_top1'])
    return dict(acc=float((pred == z['label']).mean()), agree=float((pred == z['final_top1']).mean()),
                mean_layers=float(COST[choice].mean()), compute_saving=float(1 - COST[choice].mean() / N_LAYERS),
                full_acc=float((z['final_top1'] == z['label']).mean()), frac_L3=float((choice == 0).mean()))


def calibrate(score, z, targets):
    out = {}
    for t in targets:
        for th in GRID:
            if stats(z, sequential(score, th))['agree'] >= t:
                out[t] = float(th); break
        else:
            out[t] = 1.01
    return out
