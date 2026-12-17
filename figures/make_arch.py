#!/usr/bin/env python3
import itertools
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Polygon

HERE = os.path.dirname(os.path.abspath(__file__))
for f in (os.listdir(f'{HERE}/fonts') if os.path.isdir(f'{HERE}/fonts') else []):
    fm.fontManager.addfont(f'{HERE}/fonts/{f}')
_LIB = 'Liberation Sans' in {f.name for f in fm.fontManager.ttflist}
plt.rcParams.update({'font.family': 'Liberation Sans' if _LIB else 'DejaVu Sans', 'mathtext.fontset': 'custom' if _LIB else 'dejavusans', 'mathtext.rm': 'Liberation Sans',
                     'mathtext.it': 'Liberation Sans:italic', 'mathtext.bf': 'Liberation Sans:bold',
                     'pdf.fonttype': 42, 'font.size': 7})

INK, MUTED, RULE = '#1b1f24', '#4a5058', '#8a9099'
NAVY, ORANGE = '#1f3b73', '#d9661f'
F_CARD, F_LAYER, F_CHIP, F_DEC = '#f1f1ef', '#dfe6f1', '#ffffff', '#fbe3d2'
FS, FS_T = 7, 7.5

W = 3.45
y = 0.0
yA_hdr = y + 0.10; y += 0.22
CH, GY = 0.62, 0.14
yA_r1 = y; y += CH + GY
yA_r2 = y; y += CH + 0.20
yB_hdr = y + 0.10; y += 0.24
yB_brace = y + 0.13; y += 0.25
RH = 0.32
yB_row = y; y += RH + 0.22
ZH = 0.94
yB_zoom = y; y += ZH + 0.01
H = y

fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis('off')
Y = lambda t: H - t
checks = []


def text(x, yt, s, cont=None, **kw):
    kw.setdefault('fontsize', FS); kw.setdefault('color', INK)
    t = ax.text(x, Y(yt), s, **kw)
    checks.append((t, cont))
    return t


def rbox(x, yt, w, h, fc, ec=RULE, lw=0.6, ls='-', r=0.04, z=1):
    ax.add_patch(FancyBboxPatch((x, Y(yt + h)), w, h, boxstyle=f'round,pad=0,rounding_size={r}', fc=fc, ec=ec,
                                lw=lw, ls=ls, zorder=z))
    return (x, Y(yt + h), x + w, Y(yt))


def arrow(p, q, color=INK, lw=0.7, ls='-'):
    ax.add_patch(FancyArrowPatch((p[0], Y(p[1])), (q[0], Y(q[1])), arrowstyle='-|>', mutation_scale=6.5, lw=lw,
                                 color=color, linestyle=ls, shrinkA=0, shrinkB=0, zorder=3))


def badge(x, yt, n, r=0.062, fs=6.5):
    ax.add_patch(Circle((x, Y(yt)), r, fc=NAVY, ec='white', lw=0.6, zorder=5))
    ax.text(x, Y(yt) - 0.004, str(n), ha='center', va='center', fontsize=fs, color='white', fontweight='bold', zorder=6)


def header(yt, tag, desc):
    t = ax.text(0.03, Y(yt), tag, ha='left', va='center', fontsize=6.5, fontweight='bold', color='white',
                bbox=dict(boxstyle='round,pad=0.25,rounding_size=0.08', fc=NAVY, ec='none'))
    fig.canvas.draw()
    bb = t.get_bbox_patch().get_window_extent().transformed(ax.transData.inverted())
    text(bb.x1 + 0.06, yt, desc, ha='left', va='center', fontsize=FS_T, fontweight='bold')
    ax.plot([bb.x1 + 0.06 + 0.0, W - 0.02], [Y(yt) - 0.0, Y(yt)], lw=0)


header(yA_hdr, 'OFFLINE', 'trained once, on Java data only')
CW, GX = 1.57, 0.21
xL = (W - 2 * CW - GX) / 2; xR = xL + CW + GX
cards = [(xL, yA_r1, 1, 'Anchored backbone',
          'LoRA ($r$=16) + exit adapters,\ndistilled from the frozen model;\nfinal layer anchored (Eq. 3)'),
         (xR, yA_r1, 2, 'Low-rank decision head',
          'rank-512 head from PCA of Java\nexit states; scores confidence,\nthe full head emits tokens'),
         (xR, yA_r2, 3, 'Exit controller',
          'MLP on 8 statistics of $p_j$;\nlabel: exit agrees with the\nfinal layer (Eq. 2)'),
         (xL, yA_r2, 4, r'Exit threshold $\theta_a$',
          r'smallest $\theta$ with agreement $a$' + '\non a Java calibration split;\nused unchanged everywhere')]
for x, yt, n, title, body in cards:
    c = rbox(x, yt, CW, CH, F_CARD)
    badge(x + 0.10, yt + 0.095, n)
    text(x + 0.20, yt + 0.095, title, c, ha='left', va='center', fontsize=FS_T, fontweight='bold')
    text(x + 0.065, yt + 0.17, body, c, ha='left', va='top', linespacing=1.18)
arrow((xL + CW + 0.03, yA_r1 + CH / 2), (xR - 0.03, yA_r1 + CH / 2))
arrow((xR + CW / 2, yA_r1 + CH + 0.02), (xR + CW / 2, yA_r2 - 0.02))
arrow((xR - 0.03, yA_r2 + CH / 2), (xL + CW + 0.03, yA_r2 + CH / 2))

header(yB_hdr, 'ONLINE', 'every token, any language, nothing retrained')
BW, DW, gap = 0.50, 0.19, 0.055
x = 0.03
text(x, yB_row + RH / 2, r'$x_{<t}$', ha='left', va='center', fontsize=FS_T)
x += 0.24; arrow((x - 0.05, yB_row + RH / 2), (x + 0.03, yB_row + RH / 2)); x += 0.03 + gap
diamonds = []


def layer_block(x, lab):
    c = rbox(x, yB_row, BW, RH, F_LAYER, ec='#6f7f99')
    text(x + BW / 2, yB_row + RH / 2, lab, c, ha='center', va='center', linespacing=1.1)
    return x + BW


def diamond(x, lab):
    cx, cy = x + gap + DW / 2, yB_row + RH / 2
    ax.plot([x, x + gap], [Y(cy)] * 2, color=INK, lw=0.7, zorder=2)
    ax.plot([x + gap + DW, x + 2 * gap + DW], [Y(cy)] * 2, color=INK, lw=0.7, zorder=2)
    ax.add_patch(Polygon([(cx - DW / 2, Y(cy)), (cx, Y(cy) + DW / 2), (cx + DW / 2, Y(cy)), (cx, Y(cy) - DW / 2)],
                         closed=True, fc=ORANGE, ec='white', lw=0.6, zorder=4))
    text(cx, cy - DW / 2 - 0.035, lab, ha='center', va='bottom', fontsize=6.5, color=MUTED)
    diamonds.append((cx, cy))
    return x + 2 * gap + DW


x = layer_block(x, 'layers\n0–3'); x0_blocks = x - BW
x = diamond(x, '$j$=3')
x = layer_block(x, 'layers\n4–5')
x = diamond(x, '$j$=5')
text(x + 0.11, yB_row + RH / 2, '···', ha='center', va='center', fontsize=9, color=MUTED); x += 0.22
x = diamond(x, '$j$=27')
x = layer_block(x, 'layers\n28–31'); x1_blocks = x
arrow((x + 0.01, yB_row + RH / 2), (x + 0.11, yB_row + RH / 2))
text(x + 0.13, yB_row + RH / 2, r'$x_t$', ha='left', va='center', fontsize=FS_T)
yb = yB_brace
ax.plot([x0_blocks, x0_blocks, x1_blocks, x1_blocks], [Y(yb + 0.07), Y(yb), Y(yb), Y(yb + 0.07)], color=RULE, lw=0.6)
mid = (x0_blocks + x1_blocks) / 2
lab = text(mid + 0.07, yb - 0.025, 'anchored backbone, LoRA merged (OPT-2.7B)', ha='center', va='bottom', fontsize=FS)
fig.canvas.draw(); lb = lab.get_window_extent().transformed(ax.transData.inverted())
badge(lb.x0 - 0.08, yb - 0.025 - (lb.y1 - lb.y0) / 2 + 0.005, 1, r=0.055, fs=6)

zx0, zx1 = 0.03, W - 0.03
zc = rbox(zx0, yB_zoom, zx1 - zx0, ZH, 'none', ec=ORANGE, lw=0.8, ls=(0, (3, 2)), r=0.05)
dcx, dcy = diamonds[1]
for ex in (zx0 + 0.05, zx1 - 0.05):
    ax.plot([dcx, ex], [Y(dcy + DW / 2), Y(yB_zoom)], color=ORANGE, lw=0.6, ls=(0, (2, 2)), zorder=1)
text(zx0 + 0.07, yB_zoom + 0.09, 'Exit check at layer $j$', zc, ha='left', va='center', fontsize=FS_T,
     fontweight='bold')
text(zx1 - 0.07, yB_zoom + 0.09, 'one CUDA graph per exit, 0.21 ms', zc, ha='right', va='center', fontsize=FS,
     color=MUTED, style='italic')
cy0, chh = yB_zoom + 0.22, 0.30
chips = [('adapter', 0.44, 1, F_CHIP), ('low-rank\nhead', 0.50, 2, F_CHIP), ('8 features', 0.60, None, F_CHIP),
         ('MLP', 0.34, 3, F_CHIP), (r'$\hat p \geq \theta_a$?', 0.52, 4, F_DEC)]
gapc = 0.115
total = sum(c[1] for c in chips) + gapc * len(chips)
x = zx0 + 0.26
text(x - gapc - 0.005, cy0 + chh / 2, '$h_j$', ha='right', va='center', fontsize=FS_T)
arrow((x - gapc + 0.0, cy0 + chh / 2), (x - 0.01, cy0 + chh / 2))
pos = {}
for i, (lab, w, n, fc) in enumerate(chips):
    c = rbox(x, cy0, w, chh, fc, ec=ORANGE if n == 4 else RULE, r=0.035, z=2)
    text(x + w / 2, cy0 + chh / 2, lab, c, ha='center', va='center', linespacing=1.05)
    if n:
        badge(x + w - 0.015, cy0 - 0.005, n, r=0.05, fs=5.5)
    pos[lab] = (x, w)
    if i < len(chips) - 1:
        arrow((x + w + 0.01, cy0 + chh / 2), (x + w + gapc - 0.01, cy0 + chh / 2))
    x += w + gapc
fx, fw = pos['8 features']
arrow((fx + fw / 2, cy0 + chh + 0.16), (fx + fw / 2, cy0 + chh + 0.01))
text(fx + fw / 2, cy0 + chh + 0.175, "previous exit's top-1 token,\nconfidence and run length", zc, ha='center',
     va='top', fontsize=6.5, color=MUTED, linespacing=1.1)
dx, dw = pos[r'$\hat p \geq \theta_a$?']
ax.plot([dx + dw / 2] * 2, [Y(cy0 + chh), Y(cy0 + chh + 0.06)], color=INK, lw=0.7)
text(zx1 - 0.06, cy0 + chh + 0.07, 'yes: exit, the full LM\nhead emits the token\nno: go to the next exit', zc,
     ha='right', va='top', fontsize=6.5, linespacing=1.1)

fig.canvas.draw()
r = fig.canvas.get_renderer(); inv = ax.transData.inverted()
bbs = [(t.get_text(), t.get_window_extent(r).transformed(inv), c) for t, c in checks]
bad = 0
for s, b, c in bbs:
    if b.x0 < 0 or b.x1 > W or b.y0 < 0 or b.y1 > H:
        print('OUTSIDE FIGURE:', repr(s)); bad += 1
    if c and (b.x0 < c[0] + 0.02 or b.x1 > c[2] - 0.02 or b.y0 < c[1] + 0.01 or b.y1 > c[3] - 0.01):
        print('SPILLS BOX:', repr(s), [round(v, 3) for v in (b.x0, b.y0, b.x1, b.y1)], [round(v, 3) for v in c]); bad += 1
for (s1, b1, _), (s2, b2, _) in itertools.combinations(bbs, 2):
    if b1.overlaps(b2):
        print('TEXT OVERLAP:', repr(s1), '<->', repr(s2)); bad += 1
print(f'size {W:.2f} x {H:.2f} in; layout issues: {bad}')
_O = os.environ.get('FIG_OUT', os.path.join(HERE, 'out')); os.makedirs(_O, exist_ok=True)
fig.savefig(f'{_O}/fig_arch_v2.pdf'); fig.savefig(f'{_O}/fig_arch_v2.png', dpi=300)
