"""
Fig. 2  三层递进论证框架（技术路线图）
输出：main/Fig2_framework.png/.pdf、data/Fig2_nodes.csv
"""
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import csv

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT_MAIN = os.path.join(BASE, '02_图表', 'main')
OUT_DATA = os.path.join(BASE, '02_图表', 'data')
os.makedirs(OUT_MAIN, exist_ok=True); os.makedirs(OUT_DATA, exist_ok=True)

plt.rcParams.update({'font.family': 'Arial', 'font.size': 7.2,
                     'savefig.dpi': 600, 'savefig.bbox': 'tight'})

fig, ax = plt.subplots(figsize=(174 / 25.4, 205 / 25.4))
ax.set_xlim(0, 100); ax.set_ylim(0, 100); ax.axis('off')

C_DATA, C1, C2, C3, C_OUT = '#E8EEF5', '#DCE9F5', '#E6F0E2', '#F7EEE0', '#EFEFEF'
EDGE = '#222222'
NODES = []


def box(x, y, w, h, text, fc, fs=7.2, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle='round,pad=0.45,rounding_size=1.4',
                                linewidth=0.8, edgecolor=EDGE, facecolor=fc, zorder=2))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center', fontsize=fs,
            fontweight='bold' if bold else 'normal', linespacing=1.45, zorder=3)
    NODES.append([text.replace('\n', ' '), x, y, w, h])


def arrow_down(x, y_from, y_to):
    ax.annotate('', xy=(x, y_to), xytext=(x, y_from),
                arrowprops=dict(arrowstyle='-|>', lw=0.8, color=EDGE,
                                shrinkA=0, shrinkB=0, mutation_scale=8), zorder=1)


def fan(x_from, y_from, y_bus, targets):
    """从 y_from 下行到 y_bus，横向铺开，再竖直落到每个目标框顶端"""
    xs = [t[0] for t in targets]
    ax.plot([x_from, x_from], [y_from, y_bus], lw=0.8, color=EDGE, zorder=1)
    ax.plot([min(xs + [x_from]), max(xs + [x_from])], [y_bus, y_bus],
            lw=0.8, color=EDGE, zorder=1)
    for x, y_top in targets:
        arrow_down(x, y_bus, y_top)


def band(y, h, color, label):
    ax.add_patch(FancyBboxPatch((11, y), 87, h,
                                boxstyle='round,pad=0.4,rounding_size=1.2',
                                linewidth=0.6, linestyle=(0, (4, 3)),
                                edgecolor='#AAAAAA', facecolor=color, alpha=0.55, zorder=0))
    ax.text(6.0, y + h / 2, label, ha='center', va='center',
            fontsize=8.2, rotation=90, color='#333333')


# ---------- 数据 ----------
box(14, 91, 72, 6, 'Survey-derived dataset:  1 063 slopes · 84 features · 4 stability grades',
    C_DATA, fs=7.4, bold=True)

# ---------- Layer 1 ----------
band(66, 22, C1, 'Layer 1  Phenomenon')
box(16, 79, 30, 6.5, 'IID 5-fold CV\n0.839', C1)
box(54, 79, 30, 6.5, 'Leave-one-unit-out (LOSO)\n0.510', C1)
arrow_down(31, 91, 85.5)
arrow_down(69, 91, 85.5)
box(18, 70, 64, 6.5,
    'Gap 32.9 pp  →  label-prior control (oracle)  →  net gap ≥ 20.3 pp', C1, fs=7.2, bold=True)
arrow_down(31, 79, 76.5)
arrow_down(69, 79, 76.5)

# ---------- Layer 2 ----------
band(36, 27, C2, 'Layer 2  Mechanism')
box(13.5, 51, 25, 9.5, 'H1 direct test\nerror vs. feature novelty\n(quintiles)', C2, fs=6.9)
box(42, 51, 25, 9.5, 'Cross-unit pairing\nlabel agreement at\nmatched features', C2, fs=6.9)
box(70.5, 51, 25, 9.5, 'Within-unit association\nslope & slope height', C2, fs=6.9)
fan(50, 70, 64, [(26, 60.5), (54.5, 60.5), (83, 60.5)])
box(16, 39, 68, 6,
    'H1 core prediction contradicted  ·  relationship change supported', C2, fs=7.1, bold=True)
arrow_down(26, 51, 45)
arrow_down(54.5, 51, 45)
arrow_down(83, 51, 45)

# ---------- Layer 3 ----------
band(6, 27, C3, 'Layer 3  Organising unit')
box(13.5, 18, 25, 9.5, 'Latitudinal block CV\nall units in training', C3, fs=6.9)
box(42, 18, 25, 9.5, 'LOSO + lithology-\nmatched test subsets', C3, fs=6.9)
box(70.5, 18, 25, 9.5, 'Four model families\nLR · RF · XGB · LGBM', C3, fs=6.9)
fan(50, 39, 32, [(26, 27.5), (54.5, 27.5), (83, 27.5)])
box(12, 7, 76, 6.5,
    'Generalisation is bounded by survey-unit boundaries,\nnot by geographic distance',
    C_OUT, fs=7.4, bold=True)
arrow_down(26, 18, 13.5)
arrow_down(54.5, 18, 13.5)
arrow_down(83, 18, 13.5)

fig.savefig(os.path.join(OUT_MAIN, 'Fig2_framework.png'))
fig.savefig(os.path.join(OUT_MAIN, 'Fig2_framework.pdf'))
plt.close(fig)
with open(os.path.join(OUT_DATA, 'Fig2_nodes.csv'), 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f); w.writerow(['label', 'x', 'y', 'w', 'h']); w.writerows(NODES)
print('[OK] Fig2')
