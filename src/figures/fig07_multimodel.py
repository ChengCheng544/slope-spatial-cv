"""Fig. 7  四类模型的 IID 与 LOSO 准确率对比"""
import numpy as np, matplotlib.pyplot as plt
from _figstyle import *

R = load(); M = R['table6_multi_model']
mods = ['LR', 'RF', 'XGB', 'LGB']
iid = [M[m]['IID'] for m in mods]; loso = [M[m]['LOSO'] for m in mods]
fig, ax = plt.subplots(figsize=(MM['single'], 55 / 25.4))
x = np.arange(len(mods)); w = 0.36
ax.bar(x - w / 2, iid, w, color=C_IID, label='IID 5-fold', edgecolor='none')
ax.bar(x + w / 2, loso, w, color=C_LOSO, label='LOSO', edgecolor='none')
for i, (a, b) in enumerate(zip(iid, loso)):
    ax.text(i - w / 2, a + 0.015, f'{a:.2f}', ha='center', fontsize=5.5)
    ax.text(i + w / 2, b + 0.015, f'{b:.2f}', ha='center', fontsize=5.5)
ax.set_xticks(x); ax.set_xticklabels(mods); ax.set_ylim(0, 1.05)
ax.set_ylabel('Accuracy'); ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.01), ncol=2)
save(fig, 'Fig7_multimodel')
dump('Fig7_multimodel', ['model', 'IID', 'LOSO', 'gap_pp'],
     [[m, M[m]['IID'], M[m]['LOSO'], M[m]['gap_pp']] for m in mods])
print('[OK] Fig7')
