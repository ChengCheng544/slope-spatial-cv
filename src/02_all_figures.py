"""
统一口径出图（匿名版）
======================
全部图表在 n=1063（研究区三片区，剔除 3 条坐标无效记录）上重新生成，
片区名统一匿名化为 Zone A/B/C，与《论文大纲_匿名化统一版.docx》同源。

输出目录: 07_论文与文档/figures_unified/
  Fig3_semivariogram.png      单变量半变异函数
  Fig4_cross_semivariogram.png 交叉半变异函数
  Fig5_loso_vs_iid.png        IID vs LOSO
  Fig6_moran_scatter.png      残差 Moran 散点图
  Fig7_spatial_block_cv.png   空间分块 CV
  Fig9_logo.png               LOGO
  FigS0_error_distance.png    误差-距离
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import stats
from scipy.optimize import curve_fit
from xgboost import XGBClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
import os, json, warnings
warnings.filterwarnings('ignore')

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Microsoft YaHei', 'SimHei', 'DejaVu Sans'],
    'axes.unicode_minus': False, 'font.size': 10,
    'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.15,
})
OUT = os.path.join('07_论文与文档', 'figures_unified')
os.makedirs(OUT, exist_ok=True)

ZONE_MAP = {'Zone A': 'Zone A', 'Zone B': 'Zone B', 'Zone C': 'Zone C'}  # real unit names withheld
ZONES = ['Zone A', 'Zone B', 'Zone C']
INVALID = [268, 459, 1147]
SEEDS = [42, 59, 76, 93, 110]
C1, C2 = '#4C72B0', '#C44E52'

# ==================== 数据 ====================
df = pd.read_csv(os.path.join("05_LSTM时序实验", "365天全周期", "feature_matrix_with_latlon.csv"),
                 encoding='utf-8-sig')
clean = pd.read_csv(os.path.join("02_数据预处理与特征工程", "工点信息表_clean_processed.csv"),
                    encoding='gbk')
df['street'] = clean[clean.columns[1]].values
feature_cols = [c for c in df.columns[1:85] if c not in ['street']]
use = df['street'].isin(ZONE_MAP).values & ~df['工点编号'].isin(INVALID).values
X = df.loc[use, feature_cols].values.astype(float)
y = LabelEncoder().fit_transform(df.loc[use, df.columns[85]].values)
coords = np.column_stack([df.loc[use, 'lat'].values, df.loc[use, 'lon'].values])
zones = np.array([ZONE_MAP[s] for s in df.loc[use, 'street'].values])
n = len(y)

def hav(c):
    la = np.radians(c[:, 0]); lo = np.radians(c[:, 1])
    dla = la[:, None]-la[None, :]; dlo = lo[:, None]-lo[None, :]
    a = np.sin(dla/2)**2 + np.cos(la[:, None])*np.cos(la[None, :])*np.sin(dlo/2)**2
    return 6371.0*2*np.arctan2(np.sqrt(a), np.sqrt(1-a))
D = hav(coords)
iu = np.triu_indices(n, 1); DD = D[iu]

def xgb(seed=42):
    return XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1,
                         objective='multi:softprob', num_class=4,
                         random_state=seed, eval_metric='mlogloss', verbosity=0)

print(f"n = {n}")

# ==================== 预测（IID / LOSO） ====================
pred_cv = np.full(n, -1, dtype=int)
for tr, te in StratifiedKFold(5, shuffle=True, random_state=42).split(X, y):
    m = xgb(42); m.fit(X[tr], y[tr]); pred_cv[te] = m.predict(X[te])
preds_loso = {}
for s in SEEDS:
    p = np.full(n, -1, dtype=int)
    for z in ZONES:
        tr = zones != z; te = zones == z
        m = xgb(s); m.fit(X[tr], y[tr]); p[te] = m.predict(X[te])
    preds_loso[s] = p
pred_loso = preds_loso[42]

def W_matrix(k=10):
    w = np.zeros((n, n))
    for i in range(n):
        w[i, np.argsort(D[i])[1:k+1]] = 1.0
    rs = w.sum(1); rs[rs == 0] = 1.0
    return w/rs[:, None]
W = W_matrix(10); WS = W.sum()
EI = -1/(n-1)
S1 = 0.5*np.sum((W+W.T)**2); S2 = np.sum((W.sum(0)+W.sum(1))**2)
VI = max((n*((n**2-3*n+3)*S1-n*S2+3*WS**2))/((n-1)*(n-2)*(n-3)*WS**2)-EI**2, 1e-12)
def moran(v):
    vc = v-v.mean(); den = np.sum(vc**2)
    if den <= 0: return 0.0, 0.0, 1.0
    I = (n/WS)*(np.sum(W*np.outer(vc, vc))/den)
    z = (I-EI)/np.sqrt(VI)
    return I, z, 2*(1-stats.norm.cdf(abs(z)))

print("生成图 3 / 4 ...")
# ==================== 图 3 单变量半变异函数 ====================
def sv_curve(x, nb=25, pct=50):
    xx = (x-x.mean())/(x.std()+1e-10)
    vv = 0.5*(xx[:, None]-xx[None, :])[iu]**2
    md = np.percentile(DD, pct)
    bins = np.linspace(0, md, nb+1); bc = (bins[:-1]+bins[1:])/2
    g = np.full(nb, np.nan)
    for i in range(nb):
        mk = (DD >= bins[i]) & (DD < bins[i+1])
        if mk.sum() > 30: g[i] = vv[mk].mean()
    return bc, g

# 选取原则：覆盖四类信息，而非随意挑四个
#   ① 目标变量：稳定性标签
#   ② 地形类：平均坡度（连续变量中空间自相关最强者之一）
#   ③ 降雨类：eff_1d（用以说明降雨在研究区尺度上的行为）
#   ④ 地质类：坡残积土石英砂岩（空间自相关最强的类别之一，且为 Zone C 主导地层）
sv_targets = []
for f, lab in [('stability_label', 'Stability label'),
               ('（4）平均坡度（°）', 'Mean slope angle'),
               ('eff_1d', 'Antecedent rainfall (1-day)'),
               ('（2）地层岩性_坡残积土石英砂岩', 'Lithology: R.E. quartz sandstone')]:
    if f == 'stability_label':
        sv_targets.append((lab, y.astype(float)))
    elif f in feature_cols:
        sv_targets.append((lab, X[:, feature_cols.index(f)].astype(float)))
fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
for ax, (name, v) in zip(axes.ravel(), sv_targets):
    bc, g = sv_curve(v)
    ok = ~np.isnan(g)
    ax.plot(bc[ok], g[ok], 'o-', color=C1, ms=4, lw=1.5)
    ax.set_title(name, fontsize=11, fontweight='bold')
    ax.set_xlabel('距离 (km)'); ax.set_ylabel(r'$\gamma(h)$')
    ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'Fig3_semivariogram.png')); plt.close(fig)

# ==================== 图 4 交叉半变异函数 ====================
def cs_curve(x, nb=25):
    xx = (x-x.mean())/(x.std()+1e-10)
    yn = (y-y.mean())/(y.std()+1e-10)
    xd = (xx[:, None]-xx[None, :])[iu]; yd = (yn[:, None]-yn[None, :])[iu]
    md = np.percentile(DD, 98)
    bins = np.linspace(0, md, nb+1); bc = (bins[:-1]+bins[1:])/2
    g = np.full(nb, np.nan)
    for i in range(nb):
        mk = (DD >= bins[i]) & (DD < bins[i+1])
        if mk.sum() > 50: g[i] = 0.5*np.mean(xd[mk]*yd[mk])
    return bc, g

cs_t = [('eff_1d', 'INTENSIFY'), ('（4）平均坡度（°）', 'DECAY'),
        ('（5）坡高（m）', 'STABLE'), ('qtz sandstone', 'REVERSAL')]
qtz = [c for c in feature_cols if '石英砂岩' in c]
fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
for ax, (name, tag) in zip(axes.ravel(), cs_t):
    if name == 'qtz sandstone':
        if not qtz: continue
        v = X[:, feature_cols.index(qtz[0])].astype(float)
        label = qtz[0].replace('（2）地层岩性_', '')
    else:
        v = X[:, feature_cols.index(name)].astype(float); label = name
    bc, g = cs_curve(v)
    ok = ~np.isnan(g)
    ax.plot(bc[ok], g[ok], 'o-', color=C2, ms=4, lw=1.5)
    ax.axhline(0, color='gray', ls='--', lw=0.8)
    ax.set_title(f'{label}  ({tag})', fontsize=10, fontweight='bold')
    ax.set_xlabel('距离 (km)'); ax.set_ylabel(r'$\gamma_{xy}(h)$')
    ax.grid(alpha=0.25)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'Fig4_cross_semivariogram.png')); plt.close(fig)

print("生成图 5 ...")
# ==================== 图 5 IID vs LOSO ====================
zone_iid, zone_loso = {}, {}
for z in ZONES:
    mz = zones == z
    runs = []
    for s in SEEDS:
        fold = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X[mz], y[mz]):
            mm = xgb(s); mm.fit(X[mz][tr], y[mz][tr])
            fold.append(accuracy_score(y[mz][te], mm.predict(X[mz][te])))
        runs.append(np.mean(fold))
    zone_iid[z] = (np.mean(runs)*100, np.std(runs)*100)
    accs = [accuracy_score(y[mz], preds_loso[s][mz]) for s in SEEDS]
    zone_loso[z] = (np.mean(accs)*100, np.std(accs)*100)

iid_runs = []
for s in SEEDS:
    fold = []
    for tr, te in StratifiedKFold(5, shuffle=True, random_state=s).split(X, y):
        mm = xgb(s); mm.fit(X[tr], y[tr]); fold.append(accuracy_score(y[te], mm.predict(X[te])))
    iid_runs.append(np.mean(fold))
loso_runs = [accuracy_score(y, preds_loso[s]) for s in SEEDS]

labels = ZONES + ['Overall']
iid_v = np.array([zone_iid[z][0] for z in ZONES] + [np.mean(iid_runs)*100])
iid_e = np.array([zone_iid[z][1] for z in ZONES] + [np.std(iid_runs)*100])
loso_v = np.array([zone_loso[z][0] for z in ZONES] + [np.mean(loso_runs)*100])
loso_e = np.array([zone_loso[z][1] for z in ZONES] + [np.std(loso_runs)*100])

fig, ax = plt.subplots(figsize=(9.5, 6))
xp = np.arange(len(labels)); w = 0.34
b1 = ax.bar(xp-w/2, iid_v, w, color=C1, label='IID 5-fold CV', zorder=3)
b2 = ax.bar(xp+w/2, loso_v, w, color=C2, label='LOSO-CV', zorder=3)
# 误差棒仅在标准差非零时绘制：LOSO 的划分由片区唯一确定，
# 模型为确定性模型，故其标准差为 0，不应画出零高度的误差棒。
for i, e in enumerate(iid_e):
    if e > 0.05:
        ax.errorbar(xp[i]-w/2, iid_v[i], yerr=e, fmt='none', ecolor='#222',
                    capsize=5, lw=1.3, capthick=1.3, zorder=4)
for i, e in enumerate(loso_e):
    if e > 0.05:
        ax.errorbar(xp[i]+w/2, loso_v[i], yerr=e, fmt='none', ecolor='#222',
                    capsize=5, lw=1.3, capthick=1.3, zorder=4)
ax.axhline(25, color='#888', ls='--', lw=1.1, zorder=1)
ax.text(len(labels)-0.45, 26.5, 'Random guess (25%)', fontsize=9, color='#666', ha='right')
for i, (a, b) in enumerate(zip(iid_v, loso_v)):
    top = max(a+iid_e[i], b+loso_e[i])
    ax.text(xp[i], top+5.5, f'Δ={a-b:.1f}%', ha='center', fontsize=11, fontweight='bold',
            color=('#C44E52' if a-b > 15 else '#55A868'), zorder=4)
    ax.text(xp[i]-w/2, a+iid_e[i]+1.0, f'{a:.1f}', ha='center', fontsize=9, color='#3A5A8C', zorder=4)
    ax.text(xp[i]+w/2, b+loso_e[i]+1.0, f'{b:.1f}', ha='center', fontsize=9, color='#9E3A3E', zorder=4)
ax.set_xticks(xp)
zone_n = {z: int((zones == z).sum()) for z in ZONES}
ax.set_xticklabels([f'{l}\n(n={zone_n.get(l, n)})' for l in labels])
ax.set_ylabel('Accuracy (%)'); ax.set_ylim(0, 110)
ax.grid(axis='y', alpha=0.25, zorder=0); ax.legend(loc='upper left', fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'Fig5_loso_vs_iid.png')); plt.close(fig)

print("生成图 6 ...")
# ==================== 图 6 残差 Moran 散点图 ====================
res_cv = np.abs(y - pred_cv).astype(float)
res_l = np.abs(y - pred_loso).astype(float)
def moran_parts(v):
    vc = v-v.mean(); sd = np.std(v)
    zs = vc/sd if sd > 0 else vc
    return zs, W@zs, *moran(v)
zs_c, wz_c, I_c, _, p_c = moran_parts(res_cv)
zs_l, wz_l, I_l, _, p_l = moran_parts(res_l)
fig, (a1, a2) = plt.subplots(1, 2, figsize=(13, 5.6))
for ax, zs, wz, I, p, ttl, col in [(a1, zs_c, wz_c, I_c, p_c, '(a) Random 5-fold CV residuals', C1),
                                   (a2, zs_l, wz_l, I_l, p_l, '(b) LOSO-CV residuals', C2)]:
    ax.axhline(0, color='gray', ls='--', lw=0.8); ax.axvline(0, color='gray', ls='--', lw=0.8)
    ax.scatter(zs, wz, s=14, alpha=0.4, c=col, edgecolors='none')
    xr = np.linspace(zs.min()*1.1, zs.max()*1.1, 50)
    ax.plot(xr, I*xr, 'k-', lw=2)
    sg = '***' if p < 0.001 else ('**' if p < 0.01 else ('*' if p < 0.05 else 'ns'))
    ax.text(0.03, 0.97, f"Moran's I = {I:.4f}\np = {p:.4f} ({sg})", transform=ax.transAxes,
            va='top', fontsize=11, fontweight='bold',
            bbox=dict(boxstyle='round,pad=0.5', facecolor='#ffe0e0' if p < .05 else '#e8e8e8',
                      edgecolor='#C44E52' if p < .05 else '#8C8C8C', alpha=0.9))
    ax.set_title(ttl, fontsize=12, fontweight='bold')
    ax.set_xlabel('Standardized residual (z)'); ax.set_ylabel('Spatial lag (Wz)')
    ax.grid(alpha=0.2)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'Fig6_moran_scatter.png')); plt.close(fig)

print("生成图 7 / 9 ...")
# ==================== 图 7 空间分块 CV ====================
lats = coords[:, 0]
def lb(k):
    e = np.percentile(lats, np.linspace(0, 100, k+1)); e[0] -= 1e-4; e[-1] += 1e-4
    L = np.zeros(n, dtype=int)
    for i in range(k): L[(lats >= e[i]) & (lats < e[i+1])] = i
    return L
B = {5: lb(5), 10: lb(10)}
blk = {}
for k, L in B.items():
    runs = []
    for s in SEEDS:
        fold = []
        for b in range(k):
            te = L == b
            mm = xgb(s); mm.fit(X[~te], y[~te]); fold.append(accuracy_score(y[te], mm.predict(X[te])))
        runs.append(np.mean(fold))
    blk[k] = (np.mean(runs)*100, np.std(runs)*100)
fig, ax = plt.subplots(figsize=(8, 5))
names = ['IID 5-fold', 'Block k=5', 'Block k=10', 'LOSO']
vals = [np.mean(iid_runs)*100, blk[5][0], blk[10][0], np.mean(loso_runs)*100]
errs = [np.std(iid_runs)*100, blk[5][1], blk[10][1], np.std(loso_runs)*100]
cols = [C1, '#6BAF92', '#6BAF92', C2]
bars = ax.bar(names, vals, yerr=errs, capsize=5, color=cols,
              error_kw=dict(ecolor='#222', lw=1.2))
for b, v in zip(bars, vals):
    ax.text(b.get_x()+b.get_width()/2, v+2.0, f'{v:.1f}', ha='center', fontsize=10, fontweight='bold')
ax.set_ylabel('Accuracy (%)'); ax.set_ylim(0, 100)
' % n, fontsize=13, fontweight='bold', pad=12)
ax.grid(axis='y', alpha=0.25)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'Fig7_spatial_block_cv.png')); plt.close(fig)

# ==================== 图 9 LOGO ====================
litho = clean['（2）地层岩性'].values[use]
vc = pd.Series(litho).value_counts()
big = [l for l in vc.index if vc[l] >= 30]
logo = {}
for l in big:
    te = litho == l; accs = []
    for s in SEEDS:
        mm = xgb(s); mm.fit(X[~te], y[~te]); accs.append(accuracy_score(y[te], mm.predict(X[te])))
    logo[l] = (np.mean(accs)*100, np.std(accs)*100, int(te.sum()))
fig, ax = plt.subplots(figsize=(9, 5))
ks = sorted(logo, key=lambda x: logo[x][0])
vals = [logo[k][0] for k in ks]; errs = [logo[k][1] for k in ks]
bars = ax.bar([k.replace('坡残积土', 'RES+') for k in ks], vals, yerr=errs, capsize=5,
              color='#8C8C8C', error_kw=dict(ecolor='#222', lw=1.2))
for b, v, k in zip(bars, vals, ks):
    ax.text(b.get_x()+b.get_width()/2, v+2.0, f'{v:.1f}\n(n={logo[k][2]})',
            ha='center', fontsize=9, fontweight='bold')
ax.axhline(np.mean(iid_runs)*100, color=C1, ls='--', lw=1.5, label=f'IID ({np.mean(iid_runs)*100:.1f})')
ax.axhline(np.mean(loso_runs)*100, color=C2, ls='--', lw=1.5, label=f'LOSO ({np.mean(loso_runs)*100:.1f})')
ax.set_ylabel('Accuracy (%)'); ax.set_ylim(0, 100)
' % n, fontsize=13, fontweight='bold', pad=12)
ax.grid(axis='y', alpha=0.25); ax.legend(fontsize=9)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'Fig9_logo.png')); plt.close(fig)

print("生成图 S0 ...")
# ==================== 图 S0 误差-距离 ====================
err = (y != pred_loso).astype(float)
td = np.full(n, np.nan)
for z in ZONES:
    tr = zones != z; te = zones == z
    td[te] = D[np.ix_(np.where(tr)[0], np.where(te)[0])].min(axis=0)
rho, prho = stats.spearmanr(td, err)
fig, ax = plt.subplots(figsize=(8, 5))
bins = np.linspace(0, np.nanpercentile(td, 98), 21)
cx, cy, cn = [], [], []
for i in range(len(bins)-1):
    mk = (td >= bins[i]) & (td < bins[i+1])
    if mk.sum() > 5:
        cx.append((bins[i]+bins[i+1])/2); cy.append(err[mk].mean()*100); cn.append(mk.sum())
ax.plot(cx, cy, 'o-', color=C1, ms=5, lw=1.8)
for x, yy, c in zip(cx, cy, cn):
    if c > 40: ax.annotate(f'{yy:.0f}', (x, yy), textcoords='offset points', xytext=(0, 7),
                           ha='center', fontsize=8, color='#555')
ax.set_xlabel('Distance to nearest training sample (km)')
ax.set_ylabel('Error rate (%)')
'
             % (rho, prho), fontsize=12, fontweight='bold', pad=12)
ax.grid(alpha=0.25)
fig.tight_layout(); fig.savefig(os.path.join(OUT, 'FigS0_error_distance.png')); plt.close(fig)

print("生成图 10（H1 判别检验）...")
# ==================== 图 10 H1 直接判别检验 ====================
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler
Xs_std = StandardScaler().fit_transform(X)
fd = np.full(n, np.nan)
for z in ZONES:
    tr = np.where(zones != z)[0]; te = np.where(zones == z)[0]
    fd[te] = cKDTree(Xs_std[tr]).query(Xs_std[te], k=1)[0]
err_l = (y != pred_loso).astype(float)
rho_all, p_all = stats.spearmanr(fd, err_l)
fd_r, err_r = fd.copy(), err_l.copy()
for z in ZONES:
    m = zones == z
    fd_r[m] -= fd[m].mean(); err_r[m] -= err_l[m].mean()
rho_w, p_w = stats.spearmanr(fd_r, err_r)

fig, (axa, axb) = plt.subplots(1, 2, figsize=(13, 5.2),
                               gridspec_kw={'width_ratios': [1.25, 1]})
# (a) 五分位
qs = np.percentile(fd, [0, 20, 40, 60, 80, 100])
xs, ys, ns = [], [], []
for i in range(5):
    m = (fd >= qs[i]) & (fd <= qs[i+1])
    if m.sum() > 5:
        xs.append(i + 1); ys.append(err_l[m].mean()*100); ns.append(int(m.sum()))
axa.plot(xs, ys, 'o-', color=C2, ms=9, lw=2.2, zorder=3)
for x, yy, c in zip(xs, ys, ns):
    axa.annotate(f'{yy:.1f}%\n(n={c})', (x, yy), textcoords='offset points',
                 xytext=(0, 11), ha='center', fontsize=8.5, color='#555')
axa.set_xticks(xs)
axa.set_xticklabels(['Q1\n(nearest)', 'Q2', 'Q3', 'Q4', 'Q5\n(farthest)'])
axa.set_xlabel('Quintile of feature-space distance to training data')
axa.set_ylabel('LOSO error rate (%)')
axa.set_title('(a) Error rate vs feature-space novelty\n'
              f'(overall Spearman ρ = {rho_all:+.3f}, p = {p_all:.1e})',
              fontsize=11, fontweight='bold')
axa.grid(alpha=0.25); axa.set_ylim(0, 80)
axa.annotate('H1 predicts the opposite trend', xy=(3.4, 45), fontsize=9.5,
             color='#C44E52', style='italic')

# (b) 逐片区（去均值后）
rhos, labs, cols = [], [], []
for z, c in zip(ZONES, ['#4C72B0', '#DD8452', '#55A868']):
    m = zones == z
    r = stats.spearmanr(fd[m], err_l[m])
    rhos.append(r.statistic); labs.append(f'{z}\n(n={m.sum()})'); cols.append(c)
rhos.append(rho_w); labs.append(f'Pooled\n(within-zone)'); cols.append('#8C8C8C')
bars = axb.barh(range(len(rhos)), rhos, color=cols, height=0.62)
axb.axvline(0, color='#333', lw=1)
axb.set_yticks(range(len(rhos))); axb.set_yticklabels(labs, fontsize=10)
axb.set_xlabel('Spearman ρ  (feature distance vs error)')
axb.set_title('(b) Within-zone correlation\n(negative = H1 refuted)',
              fontsize=11, fontweight='bold')
for b, v in zip(bars, rhos):
    axb.text(v - 0.012 if v < 0 else v + 0.012, b.get_y()+b.get_height()/2,
             f'{v:+.3f}', va='center', ha='right' if v < 0 else 'left', fontsize=9.5)
axb.grid(axis='x', alpha=0.25); axb.set_xlim(-0.34, 0.12)

fig.tight_layout()
fig.savefig(os.path.join(OUT, 'Fig10_H1_direct_test.png')); plt.close(fig)

print("\n[OK] 全部图表已生成到 " + OUT)
for f in sorted(os.listdir(OUT)):
    print("   ", f, os.path.getsize(os.path.join(OUT, f)))
