"""Fig. 5  错误率随测试样本到最近训练样本特征距离的变化（五分位）"""
import matplotlib.pyplot as plt
from _figstyle import *

R = load(); Q = R['H1_direct_test']['quintiles']
fig, ax = plt.subplots(figsize=(MM['single'], 58 / 25.4))
x = list(range(len(Q))); e = [q['error_rate'] for q in Q]
bars = ax.bar(x, e, 0.6, color=C_IID, edgecolor='none')
for b in bars:
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012,
            f'{b.get_height():.3f}', ha='center', va='bottom', fontsize=6)
ax.set_xticks(x)
ax.set_xticklabels([q['quintile'] + '\n(' + f"{q['mean_feature_distance']:.2f}" + ')' for q in Q])
ax.set_ylabel('Error rate')
ax.set_xlabel('Feature-distance quintile (mean distance in parentheses)', labelpad=4)
ax.set_ylim(0, 0.75)
save(fig, 'Fig5_h1_direct')
dump('Fig5_h1_direct', ['quintile', 'n', 'mean_feature_distance', 'error_rate'],
     [[q['quintile'], q['n'], q['mean_feature_distance'], q['error_rate']] for q in Q])
print('[OK] Fig5')
