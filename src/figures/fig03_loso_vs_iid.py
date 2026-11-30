"""Fig. 3  随机 5 折（IID）与留一单元（LOSO）交叉验证的准确率对比"""
import numpy as np, matplotlib.pyplot as plt
from _figstyle import *

R = load(); T = R['table5_cv']
zones = ['Zone A', 'Zone B', 'Zone C']
labels = zones + ['Pooled']
iid = [T['per_zone_IID'][z]['mean'] for z in zones] + [T['IID_5fold']['mean']]
loso = [T['per_zone_LOSO'][z]['mean'] for z in zones] + [T['LOSO_pooled']['mean']]

fig, ax = plt.subplots(figsize=(MM['single'], 60 / 25.4))
x = np.arange(len(labels)); w = 0.36
b1 = ax.bar(x - w / 2, iid, w, color=C_IID, label='IID 5-fold', edgecolor='none')
b2 = ax.bar(x + w / 2, loso, w, color=C_LOSO, label='Leave-one-unit-out', edgecolor='none')
for bars in (b1, b2):
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.015,
                f'{b.get_height():.3f}', ha='center', va='bottom', fontsize=6)
ax.set_xticks(x); ax.set_xticklabels(labels)
ax.set_ylabel('Accuracy'); ax.set_ylim(0, 1.0)
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=3)
ax.axhline(0.379, ls=':', lw=0.7, color=GREY, label='Majority-class baseline')
save(fig, 'Fig3_loso_vs_iid')
dump('Fig3_loso_vs_iid', ['group', 'IID', 'LOSO'],
     [[l, round(a, 4), round(b, 4)] for l, a, b in zip(labels, iid, loso)])
print('[OK] Fig3')
