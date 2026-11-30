"""Fig. 6  按特征距离分层的标签一致率：同片区 vs 跨片区"""
import matplotlib.pyplot as plt
from _figstyle import *

R = load(); B = R['H1H2_pair_matching']['all_features']['bins']
mid = [(b['dist_range'][0] + b['dist_range'][1]) / 2 for b in B]
wth = [b['agreement_within'] for b in B]; crs = [b['agreement_cross'] for b in B]
fig, ax = plt.subplots(figsize=(MM['single'], 58 / 25.4))
ax.plot(mid, wth, 'o-', color=C_IID, ms=3, lw=0.9, label='within unit')
ax.plot(mid, crs, 's-', color=C_LOSO, ms=3, lw=0.9, label='across units')
ax.set_xlabel('Feature-space distance between paired slopes')
ax.set_ylabel('Label agreement rate')
ax.set_ylim(0, 1.0); ax.legend()
save(fig, 'Fig6_pair_agreement')
dump('Fig6_pair_agreement', ['dist_lo', 'dist_hi', 'n_within', 'agreement_within', 'n_cross', 'agreement_cross'],
     [[b['dist_range'][0], b['dist_range'][1], b['n_within'], b['agreement_within'],
       b['n_cross'], b['agreement_cross']] for b in B])
print('[OK] Fig6')
