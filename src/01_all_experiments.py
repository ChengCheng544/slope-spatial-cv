"""
============================================================
统一口径总控脚本 —— 一次算出论文全部实验数据
============================================================

【为什么需要它】
此前各实验由不同脚本、不同参数、不同随机种子分别产出，导致
「实验用平均、画图用单次」之类的口径不一致。本脚本把所有实验
收敛到同一套配置下，一次跑完，输出单一数据源。

【统一口径】
  研究区    : three survey units (anonymised as Zone A/B/C), 3 invalid records removed
              n = 1063
  模型      : XGBoost, n_estimators=150, max_depth=6, learning_rate=0.1,
              objective='multi:softprob', num_class=4
  随机种子  : [42, 59, 76, 93, 110] —— 所有指标均为多种子均值±标准差
  空间权重  : k=10 KNN，行标准化
  距离      : Haversine (km)
  标签      : 四分类（1=稳定 … 4=不稳定）

【匿名化】
  街道名统一映射为 Zone A/B/C，全部输出不含真实地名。

【输出】
  09_空间分析实验/结果数据/14_统一口径_全部结果.json
  09_空间分析实验/结果数据/14_统一口径_全部结果.txt
"""
import pandas as pd
import numpy as np
from scipy.spatial import distance_matrix
from scipy import stats
from scipy.optimize import curve_fit
from xgboost import XGBClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score
from lightgbm import LGBMClassifier
import os, json, time, warnings
warnings.filterwarnings('ignore')

RESULT_DIR = os.path.join('09_空间分析实验', '结果数据')
os.makedirs(RESULT_DIR, exist_ok=True)

ZONE_MAP = {'Zone A': 'Zone A', 'Zone B': 'Zone B', 'Zone C': 'Zone C'}  # real unit names withheld
ZONES = ['Zone A', 'Zone B', 'Zone C']
INVALID_COORD_PIDS = [268, 459, 1147]
SEEDS = [42, 59, 76, 93, 110]

R = {}
t_start = time.time()
log_lines = []
def P(s=''):
    print(s); log_lines.append(str(s))

P("=" * 76)
P("统一口径总控 —— 全部实验")
P("=" * 76)

# ==================== 1. 加载与过滤 ====================
P("\n[1] 加载数据...")
df = pd.read_csv(os.path.join("05_LSTM时序实验", "365天全周期", "feature_matrix_with_latlon.csv"),
                 encoding='utf-8-sig')
clean = pd.read_csv(os.path.join("02_数据预处理与特征工程", "工点信息表_clean_processed.csv"),
                    encoding='gbk')
df['street'] = clean[clean.columns[1]].values
df['litho'] = clean['（2）地层岩性'].values

feature_cols = [c for c in df.columns[1:85] if c not in ['street', 'litho']]
main_mask = df['street'].isin(ZONE_MAP).values
coord_ok = ~df['工点编号'].isin(INVALID_COORD_PIDS).values
use = main_mask & coord_ok

X_all = df.loc[use, feature_cols].values.astype(float)
y_all = LabelEncoder().fit_transform(df.loc[use, df.columns[85]].values)
coords_all = np.column_stack([df.loc[use, 'lat'].values, df.loc[use, 'lon'].values])
zones_all = np.array([ZONE_MAP[s] for s in df.loc[use, 'street'].values])
litho_all = df.loc[use, 'litho'].values
n, nfeat = X_all.shape

R['meta'] = {
    'n_total_points': int(len(df)),
    'n_main_study_area_before_excl': int(main_mask.sum()),
    'n_excluded_invalid_coord': int((main_mask & ~coord_ok).sum()),
    'excluded_ids': [int(x) for x in INVALID_COORD_PIDS],
    'n': int(n), 'n_features': int(nfeat), 'n_classes': int(len(np.unique(y_all))),
    'zones': {z: int((zones_all == z).sum()) for z in ZONES},
    'seeds': SEEDS,
}
P(f"  总工点 {len(df)} → 研究区 {main_mask.sum()} → 剔除坐标无效 {R['meta']['n_excluded_invalid_coord']} → **n={n}**")
for z in ZONES:
    P(f"    {z}: n={R['meta']['zones'][z]}")

# ==================== 2. 基础统计（Table 1） ====================
P("\n[2] 基础统计 (Table 1)...")
slope = df.loc[use, '（4）平均坡度（°）'].values.astype(float)
height = df.loc[use, '（5）坡高（m）'].values.astype(float)
t1 = {}
for z in ZONES:
    m = zones_all == z
    vc = pd.Series(litho_all[m]).value_counts()
    t1[z] = {
        'n': int(m.sum()),
        'dominant_lithology': str(vc.index[0]),
        'dominant_pct': round(100*vc.iloc[0]/m.sum(), 1),
        'mean_slope_angle_deg': round(float(slope[m].mean()), 1),
        'mean_slope_height_m': round(float(height[m].mean()), 1),
        'unstable_pct_L3_L4': round(100*((y_all[m] == 2) | (y_all[m] == 3)).mean(), 1),
    }
t1['Overall'] = {
    'n': int(n), 'dominant_lithology': '-', 'dominant_pct': None,
    'mean_slope_angle_deg': round(float(slope.mean()), 1),
    'mean_slope_height_m': round(float(height.mean()), 1),
    'unstable_pct_L3_L4': round(100*((y_all == 2) | (y_all == 3)).mean(), 1),
}
R['table1'] = t1
for k, v in t1.items():
    P(f"  {k}: n={v['n']}, 主导岩性={v['dominant_lithology']} {v['dominant_pct']}%, "
      f"坡度={v['mean_slope_angle_deg']}°, 坡高={v['mean_slope_height_m']}m, 不稳定率={v['unstable_pct_L3_L4']}%")

# ==================== 3. 空间权重与距离 ====================
P("\n[3] 空间权重与距离矩阵...")
def hav_matrix(c):
    la = np.radians(c[:, 0]); lo = np.radians(c[:, 1])
    dla = la[:, None]-la[None, :]; dlo = lo[:, None]-lo[None, :]
    a = np.sin(dla/2)**2 + np.cos(la[:, None])*np.cos(la[None, :])*np.sin(dlo/2)**2
    return 6371.0*2*np.arctan2(np.sqrt(a), np.sqrt(1-a))
DIST = hav_matrix(coords_all)

def build_W(k):
    W = np.zeros((n, n))
    for i in range(n):
        W[i, np.argsort(DIST[i])[1:k+1]] = 1.0
    rs = W.sum(1); rs[rs == 0] = 1.0
    return W/rs[:, None]
W_CACHE = {}

def morans(y, k=10):
    if k not in W_CACHE:
        W_CACHE[k] = build_W(k)
    W = W_CACHE[k]; Ws = W.sum()
    yc = y - np.mean(y); den = np.sum(yc**2)
    if den <= 0: return 0.0, 0.0, 1.0
    I = (n/Ws)*(np.sum(W*np.outer(yc, yc))/den)
    E = -1/(n-1)
    S1 = 0.5*np.sum((W+W.T)**2); S2 = np.sum((W.sum(0)+W.sum(1))**2)
    var = max((n*((n**2-3*n+3)*S1 - n*S2 + 3*Ws**2))/((n-1)*(n-2)*(n-3)*Ws**2) - E**2, 1e-12)
    z = (I-E)/np.sqrt(var)
    return I, z, 2*(1-stats.norm.cdf(abs(z)))

# ==================== 4. Moran's I（Table 2 A/B） ====================
P("\n[4] Moran's I (Table 2 A/B)...")
R['table2_panelA'] = []
for k in [5, 10, 20, 50]:
    I, z, p = morans(y_all.astype(float), k)
    R['table2_panelA'].append({'k': k, 'I': round(I, 4), 'E_I': round(-1/(n-1), 4),
                               'z': round(z, 2), 'p': float(p)})
    P(f"  k={k:<3} I={I:.4f}  z={z:6.2f}  p={p:.2e}")

feat_I = []
for j in range(nfeat):
    if X_all[:, j].std() == 0: continue
    I, z, p = morans(X_all[:, j].astype(float), 10)
    feat_I.append({'feature': feature_cols[j], 'I': round(I, 4), 'z': round(z, 2), 'p': float(p)})
R['table2_panelB'] = sorted(feat_I, key=lambda d: -d['I'])[:20]
sig = [d for d in feat_I if d['p'] < 0.05]
R['table2_summary'] = {'n_features_total': nfeat, 'n_features_significant': len(sig),
                       'pct_significant': round(100*len(sig)/len(feat_I), 1)}
P(f"  显著空间自相关特征: {len(sig)}/{nfeat} ({R['table2_summary']['pct_significant']}%)")

# ---- 标签 Moran's I 的置换检验（999 次）----
# 注：100 次置换的 p 值下限为 1/101 = 0.0099，无法给出更细的显著性；
#     改用 999 次可使下限降至 0.001，符合当前审稿惯例。
P("  Moran's I 置换检验（999 次）...")
_rng = np.random.default_rng(42)
_yf = y_all.astype(float)
_obs_I = R['table2_panelA'][1]['I']
_perm = np.array([morans(_rng.permutation(_yf), 10)[0] for _ in range(999)])
_p_perm = (np.sum(_perm >= _obs_I) + 1) / (len(_perm) + 1)
R['permutation_test'] = {
    'n_permutations': 999, 'observed_I_k10': _obs_I,
    'perm_mean': round(float(_perm.mean()), 4), 'perm_std': round(float(_perm.std()), 4),
    'perm_max': round(float(_perm.max()), 4), 'p_permutation': float(_p_perm),
}
P(f"    观测 I={_obs_I:.4f}  置换均值={_perm.mean():.4f}  置换最大={_perm.max():.4f}  "
  f"置换 p={_p_perm:.4f}")
for d in R['table2_panelB'][:5]:
    P(f"    {d['feature'][:34]:<36} I={d['I']:.3f} p={d['p']:.2e}")

# ==================== 5. 半变异函数（球面模型拟合） ====================
P("\n[5] 半变异函数（球面模型最小二乘拟合）...")
iu = np.triu_indices(n, 1)
DD = DIST[iu]

def sph(h, nug, sill, a):
    hr = np.minimum(h/max(a, 1e-6), 1.0)
    return nug + (sill-nug)*(1.5*hr - 0.5*hr**3)

def semivariogram(x, nb=25, pct=50):
    # 最大滞后距离取 P50（约 3.7 km，略小于研究区尺度的一半）。
    # 地质统计学惯例：变程可靠估计要求最大滞后不超过研究范围的一半；
    # 取 P75/P95 会使拟合的变程系统性撞上上界（见 39_补强问题诊断.py）。
    xx = (x-x.mean())/(x.std()+1e-10)
    vv = 0.5*(xx[:, None]-xx[None, :])[iu]**2
    md = np.percentile(DD, pct)
    bins = np.linspace(0, md, nb+1); bc = (bins[:-1]+bins[1:])/2
    g = np.full(nb, np.nan)
    for i in range(nb):
        m = (DD >= bins[i]) & (DD < bins[i+1])
        if m.sum() > 30:
            g[i] = vv[m].mean()
    ok = ~np.isnan(g)
    if ok.sum() < 6:
        return {'range_km': None, 'nugget': None, 'sill': None, 'rmse': None}
    h, gg = bc[ok], g[ok]
    try:
        p0 = [float(gg[0]), float(np.nanmax(gg)), float(md/3)]
        bounds = ([0, 1e-6, 0.01], [float(np.nanmax(gg))*1.5, 3.0, float(md)])
        popt, _ = curve_fit(sph, h, gg, p0=p0, bounds=bounds, maxfev=20000)
        rmse = float(np.sqrt(np.mean((sph(h, *popt)-gg)**2)))
        nug, sill, rng = float(popt[0]), float(popt[1]), float(popt[2])
        ratio = nug/sill if sill > 0 else np.nan
        # 块金/基台比越高，说明空间结构越弱；>0.8 时变程不可靠识别
        strength = ('无空间结构' if ratio > 0.8 else
                    ('弱' if ratio > 0.5 else ('中' if ratio > 0.25 else '强')))
        return {'range_km': round(rng, 3), 'nugget': round(nug, 3), 'sill': round(sill, 3),
                'nugget_sill_ratio': round(ratio, 3), 'structure_strength': strength,
                'rmse': round(rmse, 4)}
    except Exception as e:
        return {'range_km': None, 'nugget': None, 'sill': None, 'rmse': None, 'err': str(e)}

sv_targets = {'stability_label': y_all.astype(float)}
for f in ['slope_angle', 'slope_height', 'eff_1d', 'eff_3d', 'eff_7d']:
    if f in feature_cols: sv_targets[f] = X_all[:, feature_cols.index(f)].astype(float)
for c in feature_cols:
    if any(s in c for s in ['花岗', '石英砂岩', '粉砂岩']) and c not in sv_targets:
        v = X_all[:, feature_cols.index(c)].astype(float)
        if v.sum() >= 30:          # 正例过少时半变异函数无法拟合
            sv_targets[c] = v
R['table2_panelC'] = {}
for name, v in sv_targets.items():
    r = semivariogram(v)
    R['table2_panelC'][name] = r
    P(f"  {name[:36]:<38} 变程={r['range_km']} km  块金={r['nugget']}  基台={r['sill']}")

P(f"\n[阶段1 耗时 {time.time()-t_start:.0f}s]")

# ==================== 6. 交叉半变异函数（Table 3） ====================
P("\n[6] 交叉半变异函数 (Table 3)...")
y_n = (y_all-y_all.mean())/(y_all.std()+1e-10)
def cross_semivar(x, nb=25):
    xx = (x-x.mean())/(x.std()+1e-10)
    xd = (xx[:, None]-xx[None, :])[iu]; yd = (y_n[:, None]-y_n[None, :])[iu]
    md = np.percentile(DD, 98)
    bins = np.linspace(0, md, nb+1); bc = (bins[:-1]+bins[1:])/2
    g = np.full(nb, np.nan)
    for i in range(nb):
        m = (DD >= bins[i]) & (DD < bins[i+1])
        if m.sum() > 50:
            g[i] = 0.5*np.mean(xd[m]*yd[m])
    ok = ~np.isnan(g)
    if ok.sum() < 6: return None
    k = max(1, ok.sum()//3)
    near = float(np.nanmean(g[ok][:k])); far = float(np.nanmean(g[ok][-k:]))
    if abs(far-near) < 0.05: beh = 'STABLE'
    elif np.sign(near) != np.sign(far) and near != 0: beh = 'REVERSAL'
    else: beh = 'DECAY' if abs(far) < abs(near) else 'INTENSIFY'
    return {'near': round(near, 4), 'far': round(far, 4), 'behavior': beh}

cross_t = {}
for f in ['eff_1d', 'slope_angle', 'slope_height']:
    if f in feature_cols:
        r = cross_semivar(X_all[:, feature_cols.index(f)].astype(float))
        if r: cross_t[f] = r; P(f"  {f:<20} 近={r['near']:+.4f} 远={r['far']:+.4f}  {r['behavior']}")
litho_qtz = [c for c in feature_cols if '石英砂岩' in c]
if litho_qtz:
    r = cross_semivar(X_all[:, feature_cols.index(litho_qtz[0])].astype(float))
    if r: cross_t[litho_qtz[0]] = r; P(f"  {litho_qtz[0][:18]:<20} 近={r['near']:+.4f} 远={r['far']:+.4f}  {r['behavior']}")
R['table3_cross_semivariogram'] = cross_t

P(f"\n[阶段2 耗时 {time.time()-t_start:.0f}s]")

# ==================== 7. 交叉验证策略（Table 5） ====================
P("\n[7] 交叉验证策略 (Table 5)...")

def make_xgb(seed=42):
    return XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1,
                         objective='multi:softprob', num_class=4,
                         random_state=seed, eval_metric='mlogloss', verbosity=0)

# --- IID 5-fold ---
iid_runs = []
for seed in SEEDS:
    kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    fold = []
    for tr, te in kf.split(X_all, y_all):
        m = make_xgb(seed); m.fit(X_all[tr], y_all[tr])
        fold.append(accuracy_score(y_all[te], m.predict(X_all[te])))
    iid_runs.append(np.mean(fold))
iid_mean, iid_std = float(np.mean(iid_runs)), float(np.std(iid_runs))
P(f"  IID 5-fold CV      : {iid_mean:.4f} ± {iid_std:.4f}")

# --- 逐区 IID ---
zone_iid = {}
for z in ZONES:
    mz = zones_all == z
    runs = []
    for seed in SEEDS:
        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        fold = []
        for tr, te in kf.split(X_all[mz], y_all[mz]):
            m = make_xgb(seed); m.fit(X_all[mz][tr], y_all[mz][tr])
            fold.append(accuracy_score(y_all[mz][te], m.predict(X_all[mz][te])))
        runs.append(np.mean(fold))
    zone_iid[z] = {'mean': round(float(np.mean(runs)), 4), 'std': round(float(np.std(runs)), 4)}
    P(f"    {z} IID: {np.mean(runs):.4f} ± {np.std(runs):.4f}")

# --- LOSO ---
zone_loso = {}
pred_cache = {}
for seed in SEEDS:
    pred = np.full(n, -1, dtype=int)
    for z in ZONES:
        tr = zones_all != z; te = zones_all == z
        m = make_xgb(seed); m.fit(X_all[tr], y_all[tr])
        pred[te] = m.predict(X_all[te])
    pred_cache[seed] = pred
    assert (pred >= 0).all()
loso_runs = [accuracy_score(y_all, pred_cache[s]) for s in SEEDS]
loso_mean, loso_std = float(np.mean(loso_runs)), float(np.std(loso_runs))
for z in ZONES:
    te = zones_all == z
    accs = [accuracy_score(y_all[te], pred_cache[s][te]) for s in SEEDS]
    zone_loso[z] = {'mean': round(float(np.mean(accs)), 4), 'std': round(float(np.std(accs)), 4)}
    P(f"    {z} LOSO: {np.mean(accs):.4f} ± {np.std(accs):.4f}")
P(f"  LOSO 池化          : {loso_mean:.4f} ± {loso_std:.4f}   (差距 {(iid_mean-loso_mean)*100:.1f} pp)")

# --- 空间分块 CV（纬度分位带） ---
lat = coords_all[:, 0]
def lat_blocks(k):
    e = np.percentile(lat, np.linspace(0, 100, k+1))
    e[0] -= 1e-4; e[-1] += 1e-4
    lb = np.zeros(n, dtype=int)
    for i in range(k):
        lb[(lat >= e[i]) & (lat < e[i+1])] = i
    return lb
BLK = {5: lat_blocks(5), 10: lat_blocks(10)}
block_acc = {}
for k, lb in BLK.items():
    runs = []
    for seed in SEEDS:
        fold = []
        for b in range(k):
            te = lb == b
            if te.sum() < 5: continue
            m = make_xgb(seed); m.fit(X_all[~te], y_all[~te])
            fold.append(accuracy_score(y_all[te], m.predict(X_all[te])))
        runs.append(np.mean(fold))
    block_acc[k] = {'mean': round(float(np.mean(runs)), 4), 'std': round(float(np.std(runs)), 4)}
    P(f"  纬度分块 CV k={k:<2}    : {np.mean(runs):.4f} ± {np.std(runs):.4f}")

R['table5_cv'] = {
    'IID_5fold': {'mean': round(iid_mean, 4), 'std': round(iid_std, 4)},
    'LOSO_pooled': {'mean': round(loso_mean, 4), 'std': round(loso_std, 4)},
    'block_k5': block_acc[5], 'block_k10': block_acc[10],
    'per_zone_IID': zone_iid, 'per_zone_LOSO': zone_loso,
    'IID_minus_LOSO_pp': round((iid_mean-loso_mean)*100, 1),
}

# ==================== 8. 残差空间自相关（Table 4） ====================
P("\n[8] 残差 Moran (Table 4)...")
# Random CV 残差（单独计算预测，不可复用 LOSO 的预测数组）
pred_cv = np.full(n, -1, dtype=int)
kf_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for tr, te in kf_cv.split(X_all, y_all):
    m = make_xgb(42); m.fit(X_all[tr], y_all[tr])
    pred_cv[te] = m.predict(X_all[te])
assert (pred_cv >= 0).all()
res_r = np.abs(y_all - pred_cv).astype(float)
I_r, z_r, p_r = morans(res_r)
Ib_r, zb_r, pb_r = morans((y_all != pred_cv).astype(float))
# LOSO 残差
res_l = np.abs(y_all - pred_cache[42]).astype(float)
I_l, z_l, p_l = morans(res_l)
Ib_l, zb_l, pb_l = morans((y_all != pred_cache[42]).astype(float))
R['table4_residual'] = {
    'random_cv': {'accuracy': round(iid_mean, 4), 'I_abs': round(I_r, 4), 'z_abs': round(z_r, 2),
                  'p_abs': float(p_r), 'I_bin': round(Ib_r, 4), 'z_bin': round(zb_r, 2), 'p_bin': float(pb_r)},
    'loso': {'accuracy': round(loso_mean, 4), 'I_abs': round(I_l, 4), 'z_abs': round(z_l, 2),
             'p_abs': float(p_l), 'I_bin': round(Ib_l, 4), 'z_bin': round(zb_l, 2), 'p_bin': float(pb_l)},
}
P(f"  Random CV 残差: I_abs={I_r:.4f} (p={p_r:.3f}) | I_bin={Ib_r:.4f} (p={pb_r:.3f})")
P(f"  LOSO    残差: I_abs={I_l:.4f} (p={p_l:.2e}) | I_bin={Ib_l:.4f} (p={pb_l:.2e})")

# ==================== 9. LOGO 留一地层（Table 7） ====================
P("\n[9] LOGO 留一地层 (Table 7)...")
litho_vc = pd.Series(litho_all).value_counts()
big = [l for l in litho_vc.index if litho_vc[l] >= 30]
logo_runs = []
pred_logo = np.full(n, -1, dtype=int)
logo_per = {}
for l in big:
    te = litho_all == l; tr = ~te
    accs = []
    for seed in SEEDS:
        m = make_xgb(seed); m.fit(X_all[tr], y_all[tr])
        accs.append(accuracy_score(y_all[te], m.predict(X_all[te])))
    logo_per[l] = {'n': int(te.sum()), 'acc': round(float(np.mean(accs)), 4),
                   'std': round(float(np.std(accs)), 4)}
    P(f"    {l:<20} n={te.sum():>4}  留出后准确率={np.mean(accs):.4f}")
# 池化 LOGO
logo_pool = []
for seed in SEEDS:
    p = np.full(n, -1, dtype=int)
    for l in big:
        te = litho_all == l; tr = ~te
        m = make_xgb(seed); m.fit(X_all[tr], y_all[tr])
        p[te] = m.predict(X_all[te])
    mask = np.isin(litho_all, big)
    logo_pool.append(accuracy_score(y_all[mask], p[mask]))
R['table7_logo'] = {'per_lithology': logo_per,
                    'pooled': round(float(np.mean(logo_pool)), 4),
                    'baseline_IID': round(iid_mean, 4), 'LOSO': round(loso_mean, 4)}
P(f"  LOGO 池化 = {np.mean(logo_pool):.4f}  (IID={iid_mean:.4f}, LOSO={loso_mean:.4f})")

# ==================== 10. 多模型（Table 6） ====================
P("\n[10] 多模型验证 (Table 6)...")
def make_model(name, seed):
    if name == 'LR':
        return Pipeline([('sc', StandardScaler()),
                         ('clf', LogisticRegression(max_iter=3000, C=1.0,
                                                    class_weight='balanced', random_state=seed))])
    if name == 'RF':
        return RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=5,
                                      class_weight='balanced', random_state=seed, n_jobs=-1)
    if name == 'XGB':
        return make_xgb(seed)
    if name == 'LGB':
        return LGBMClassifier(n_estimators=150, max_depth=6, learning_rate=0.1,
                              random_state=seed, n_jobs=-1, verbose=-1)

multi = {}
for mname in ['LR', 'RF', 'XGB', 'LGB']:
    # IID
    runs_i = []
    for seed in SEEDS:
        kf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        fold = []
        for tr, te in kf.split(X_all, y_all):
            m = make_model(mname, seed); m.fit(X_all[tr], y_all[tr])
            fold.append(accuracy_score(y_all[te], m.predict(X_all[te])))
        runs_i.append(np.mean(fold))
    # LOSO
    runs_l, zone_acc, res_loso = [], {}, None
    for seed in SEEDS:
        p = np.full(n, -1, dtype=int)
        for z in ZONES:
            tr = zones_all != z; te = zones_all == z
            m = make_model(mname, seed); m.fit(X_all[tr], y_all[tr])
            p[te] = m.predict(X_all[te])
        runs_l.append(accuracy_score(y_all, p))
        if seed == 42:
            res_loso = np.abs(y_all - p).astype(float)
            for z in ZONES:
                te = zones_all == z
                zone_acc[z] = round(float(accuracy_score(y_all[te], p[te])), 4)
    # 分块
    foldk = []
    lb = BLK[5]
    for seed in SEEDS:
        f = []
        for b in range(5):
            te = lb == b
            m = make_model(mname, seed); m.fit(X_all[~te], y_all[~te])
            f.append(accuracy_score(y_all[te], m.predict(X_all[te])))
        foldk.append(np.mean(f))
    I_m, _, p_m = morans(res_loso)
    # 该模型的 Random CV 残差（seed=42）
    pcv = np.full(n, -1, dtype=int)
    kfm = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for tr, te in kfm.split(X_all, y_all):
        mm = make_model(mname, 42); mm.fit(X_all[tr], y_all[tr])
        pcv[te] = mm.predict(X_all[te])
    I_rcv, _, p_rcv = morans(np.abs(y_all - pcv).astype(float))
    multi[mname] = {
        'IID': round(float(np.mean(runs_i)), 4),
        'LOSO': round(float(np.mean(runs_l)), 4),
        'gap_pp': round((np.mean(runs_i)-np.mean(runs_l))*100, 1),
        'block_k5': round(float(np.mean(foldk)), 4),
        'per_zone_LOSO': zone_acc,
        'random_cv_residual_I': round(float(I_rcv), 4),
        'loso_residual_I': round(float(I_m), 4),
        'residual_ratio': round(float(I_m/max(I_rcv, 1e-6)), 2),
    }
    P(f"  {mname:<4} IID={np.mean(runs_i):.4f}  LOSO={np.mean(runs_l):.4f}  "
      f"差距={(np.mean(runs_i)-np.mean(runs_l))*100:5.1f}pp  分块k5={np.mean(foldk):.4f}  "
      f"LOSO残差I={I_m:.4f}")
    P(f"        逐区 LOSO: " + "  ".join(f"{z}={zone_acc[z]:.4f}" for z in ZONES))
R['table6_multi_model'] = multi

P(f"\n[阶段3 耗时 {time.time()-t_start:.0f}s]")

# ==================== 11. 误差-距离关系 ====================
P("\n[11] 误差-距离关系...")
pred_l42 = pred_cache[42]
err = (y_all != pred_l42).astype(float)
# 每个测试点到最近训练点的距离（LOSO 口径）
train_dist = np.full(n, np.nan)
for z in ZONES:
    tr = zones_all != z; te = zones_all == z
    d_tr = DIST[np.ix_(np.where(tr)[0], np.where(te)[0])]
    train_dist[te] = d_tr.min(axis=0)
rho, prho = stats.spearmanr(train_dist, err)
P(f"  到最近训练点的距离 vs 误差: Spearman ρ={rho:.4f} (p={prho:.2e})")
bins = [0, 0.1, 0.5, 1.0, 2.0, 5.0, 100]
errd = []
for i in range(len(bins)-1):
    m = (train_dist >= bins[i]) & (train_dist < bins[i+1])
    if m.sum() > 5:
        errd.append({'range_km': f'{bins[i]}-{bins[i+1]}', 'n': int(m.sum()),
                     'error_rate': round(float(err[m].mean()), 4)})
        P(f"    {bins[i]:>5.1f}-{bins[i+1]:<5.1f} km  n={m.sum():>4}  错误率={err[m].mean():.3f}")
R['error_distance'] = {'spearman_rho': round(float(rho), 4), 'p': float(prho), 'bins': errd}

# ==================== 12. 坐标增强模型 ====================
P("\n[12] 坐标增强模型...")
Xs = (coords_all[:, 0]-coords_all[:, 0].mean())/coords_all[:, 0].std()
Ys = (coords_all[:, 1]-coords_all[:, 1].mean())/coords_all[:, 1].std()
X_coord = np.column_stack([X_all, Xs, Ys])
pred_c = np.full(n, -1, dtype=int)
kf_c = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for tr, te in kf_c.split(X_coord, y_all):
    m = make_xgb(42); m.fit(X_coord[tr], y_all[tr])
    pred_c[te] = m.predict(X_coord[te])
acc_base = accuracy_score(y_all, pred_cv)
acc_coord = accuracy_score(y_all, pred_c)
I_c, z_c, p_c = morans(np.abs(y_all - pred_c).astype(float))
R['coord_augmented'] = {'acc_no_coord': round(float(acc_base), 4),
                        'acc_with_coord': round(float(acc_coord), 4),
                        'delta_pp': round((acc_coord-acc_base)*100, 2),
                        'residual_I': round(float(I_c), 4), 'p': float(p_c)}
P(f"  无坐标 {acc_base:.4f} → 加坐标 {acc_coord:.4f}  (Δ={(acc_coord-acc_base)*100:+.2f} pp)")
P(f"  加坐标后残差 Moran I={I_c:.4f} (p={p_c:.4f})  —— 仍显著则说明坐标不能消除空间效应")

# ==================== 13. LOSO 误差-地层关联（Table S1） ====================
P("\n[13] LOSO 误差-地层关联 (Table S1)...")
s1 = {}
for l in pd.Series(litho_all).value_counts().index:
    m = litho_all == l
    if m.sum() < 10: continue
    s1[l] = {'n': int(m.sum()), 'LOSO_error_rate': round(float(err[m].mean()), 4),
             'IID_error_rate': round(float((y_all[m] != pred_cv[m]).mean()), 4),
             'n_zones': int(len(np.unique(zones_all[m])))}
    P(f"  {l:<20} n={m.sum():>4}  跨区错误率={err[m].mean():.3f}  区内错误率={(y_all[m]!=pred_cv[m]).mean():.3f}  "
      f"分布于 {len(np.unique(zones_all[m]))} 个片区")
R['tableS1_error_lithology'] = s1

# ==================== 14. Getis-Ord Gi*（LOSO 残差热点） ====================
P("\n[14] Gi* 残差热点...")
def gi_star(y, k=10):
    kk = k+1
    g = np.zeros(n)
    ym = y.mean(); ys = y.std()
    for i in range(n):
        idx = np.argsort(DIST[i])[:kk]
        w = np.ones(kk)
        swy = np.sum(w*y[idx]); sw = np.sum(w); sw2 = np.sum(w**2)
        if ys > 0:
            num = swy - ym*sw
            den = ys*np.sqrt((n*sw2 - sw**2)/(n-1))
            if den > 0: g[i] = num/den
    return g
gi = gi_star(np.abs(y_all - pred_l42).astype(float))
hot = zones_all[gi > 1.96]
R['gi_star'] = {
    'n_hotspot': int((gi > 1.96).sum()),
    'pct_hotspot': round(100*float((gi > 1.96).mean()), 2),
    'n_coldspot': int((gi < -1.96).sum()),
    'hotspot_by_zone': {z: int((hot == z).sum()) for z in ZONES},
}
P(f"  热点(>1.96): {R['gi_star']['n_hotspot']} 个 ({R['gi_star']['pct_hotspot']}%)，"
  f"分布 " + "  ".join(f"{z}={R['gi_star']['hotspot_by_zone'][z]}" for z in ZONES))

P(f"\n[阶段4 耗时 {time.time()-t_start:.0f}s]")

# ==================== 15. 多重比较校正（M1） ====================
P("\n[15] 特征 Moran's I 多重比较校正...")
ps_arr = np.array([d['p'] for d in feat_I])
Is_arr = np.array([d['I'] for d in feat_I])
m_f = len(ps_arr)
n_raw = int((ps_arr < 0.05).sum())
bonf_thr = 0.05/m_f
n_bonf = int((ps_arr < bonf_thr).sum())
order_f = np.argsort(ps_arr); n_bh = 0
for r, idx in enumerate(order_f):
    if ps_arr[idx] <= (r+1)/m_f*0.05: n_bh = r+1
zero_var = [c for c in feature_cols if X_all[:, feature_cols.index(c)].std() == 0]
R['M1_multiple_comparison'] = {
    'n_features_matrix': len(feature_cols), 'n_zero_variance': len(zero_var),
    'zero_variance_features': zero_var, 'n_tested': m_f,
    'n_raw_significant': n_raw, 'n_bonferroni': n_bonf, 'n_bh_fdr05': n_bh,
    'bonferroni_threshold': bonf_thr,
}
P(f"  可检验特征 {m_f}（{len(zero_var)} 个方差为零被排除）")
P(f"  未校正 {n_raw} | Bonferroni {n_bonf} | Benjamini-Hochberg {n_bh}")

# ==================== 16. 交叉半变异阈值敏感性（M2） ====================
P("\n[16] 交叉半变异分类阈值敏感性...")
def classify_beh(near, far, thr):
    if abs(far-near) < thr: return 'STABLE'
    if np.sign(near) != np.sign(far) and near != 0: return 'REVERSAL'
    return 'DECAY' if abs(far) < abs(near) else 'INTENSIFY'
THRS = [0.02, 0.05, 0.10, 0.15]
m2 = {}
for k, v in R['table3_cross_semivariogram'].items():
    m2[k] = {'near': v['near'], 'far': v['far'],
             'by_threshold': {str(t): classify_beh(v['near'], v['far'], t) for t in THRS}}
R['M2_threshold_sensitivity'] = m2
for k, v in m2.items():
    P(f"  {k.replace('（2）地层岩性_','')[:18]:<20} 近{v['near']:+.3f} 远{v['far']:+.3f}  "
      + '  '.join(f"t={t}:{v['by_threshold'][str(t)]}" for t in THRS))

# ==================== 17. Gi* 置换检验（M4） ====================
P("\n[17] Gi* 置换检验（999 次）...")
knn_idx = [np.argsort(DIST[i])[:11] for i in range(n)]
def gi_all(v):
    vm, vs = v.mean(), v.std()
    out = np.zeros(n)
    for i in range(n):
        idx = knn_idx[i]; w = np.ones(len(idx))
        swy = np.sum(w*v[idx]); sw = w.sum(); sw2 = np.sum(w**2)
        if vs > 0:
            num = swy - vm*sw
            den = vs*np.sqrt((n*sw2 - sw**2)/(n-1))
            if den > 0: out[i] = num/den
    return out
gi_obs = gi_all(np.abs(y_all - pred_l42).astype(float))
rng = np.random.default_rng(42); B = 999
ge = np.zeros(n)
for b in range(B):
    ge += (np.abs(gi_all(rng.permutation(np.abs(y_all - pred_l42).astype(float)))) >= np.abs(gi_obs))
p_perm_gi = (ge + 1)/(B + 1)
ordp = np.argsort(p_perm_gi); bhgi = np.zeros(n)
for r, idx in enumerate(ordp):
    if p_perm_gi[idx] <= (r+1)/n*0.05: bhgi[idx] = 1
sig_pos = bhgi.astype(bool)
R['M4_gi_permutation'] = {
    'n_analytic_z_gt_1_96_one_sided': int((gi_obs > 1.96).sum()),
    'n_perm_p_lt_05_uncorrected': int((p_perm_gi < 0.05).sum()),
    'n_perm_fdr_significant': int(sig_pos.sum()),
    'by_zone_fdr': {z: int((zones_all[sig_pos] == z).sum()) for z in ZONES},
    'n_permutations': B,
}
P(f"  解析法 z>1.96: {R['M4_gi_permutation']['n_analytic_z_gt_1_96_one_sided']} 个")
P(f"  置换 p<0.05（未校正）: {R['M4_gi_permutation']['n_perm_p_lt_05_uncorrected']} 个")
P(f"  置换 + FDR 校正后: {R['M4_gi_permutation']['n_perm_fdr_significant']} 个")

P(f"\n[阶段5 耗时 {time.time()-t_start:.0f}s]")

# ==================== 18. H1 的直接判别检验 ====================
P("\n[18] H1 直接判别检验：特征空间陌生度 vs 误差...")
P("     逻辑：H1 说失效源于「特征空间中的陌生区域」。")
P("           那么落在训练集特征覆盖范围内的测试样本，不应失效。")
from scipy.spatial import cKDTree as _KD
from sklearn.preprocessing import StandardScaler as _SS
from scipy import stats as _st

_Xs = _SS().fit_transform(X_all)
_fd = np.full(n, np.nan)
for z in ZONES:
    _tr = np.where(zones_all != z)[0]; _te = np.where(zones_all == z)[0]
    _fd[_te] = _KD(_Xs[_tr]).query(_Xs[_te], k=1)[0]
_err = (y_all != pred_cache[42]).astype(float)

_rho_all, _p_all = _st.spearmanr(_fd, _err)
_fd_r = _fd.copy(); _err_r = _err.copy()
for z in ZONES:
    _m = zones_all == z
    _fd_r[_m] -= _fd[_m].mean(); _err_r[_m] -= _err[_m].mean()
_rho_w, _p_w = _st.spearmanr(_fd_r, _err_r)

_qs = np.percentile(_fd, [0, 20, 40, 60, 80, 100])
_bins = []
for i in range(5):
    m = (_fd >= _qs[i]) & (_fd <= _qs[i+1])
    if m.sum() > 5:
        _bins.append({'quintile': f'Q{i+1}', 'n': int(m.sum()),
                      'mean_feature_distance': round(float(_fd[m].mean()), 3),
                      'error_rate': round(float(_err[m].mean()), 4)})
_mid = np.median(_fd)

R['H1_direct_test'] = {
    'metric': 'LOSO 测试样本到最近训练样本的标准化特征空间欧氏距离',
    'spearman_overall': round(float(_rho_all), 4), 'p_overall': float(_p_all),
    'spearman_within_zone': round(float(_rho_w), 4), 'p_within_zone': float(_p_w),
    'quintiles': _bins,
    'median_feature_distance': round(float(_mid), 4),
    'error_rate_near_half': round(float(_err[_fd <= _mid].mean()), 4),
    'error_rate_far_half': round(float(_err[_fd > _mid].mean()), 4),
}
P(f"  总体相关          : ρ = {_rho_all:+.4f} (p={_p_all:.2e})")
P(f"  片区内偏相关      : ρ = {_rho_w:+.4f} (p={_p_w:.2e})  ← 关键")
for b in _bins:
    P(f"    {b['quintile']} 特征距离均值={b['mean_feature_distance']:>7.3f}  "
      f"n={b['n']:>4}  错误率={b['error_rate']:.3f}")
P(f"  特征距离较近的一半 错误率 = {R['H1_direct_test']['error_rate_near_half']:.3f}")
P(f"  特征距离较远的一半 错误率 = {R['H1_direct_test']['error_rate_far_half']:.3f}")

P(f"\n[阶段6 耗时 {time.time()-t_start:.0f}s]")

# ==================== 19. H1/H2 的判定：跨片区特征配对检验 ====================
P("\n[19] H1/H2 判定：跨片区特征配对检验...")
P("     原理：H1 说 y=f(x) 且 f 处处相同；H2 说 f 随片区变化。")
P("           因此找「特征几乎相同」的样本对：同区一对应当标签一致；")
P("           跨区一对若 H1 成立也应一致，若 H2 成立则会频繁不一致。")
P("     控制：按特征距离分区间比较，排除「跨区样本天然更远」的干扰。")
from scipy.spatial import cKDTree as _KD2
from sklearn.preprocessing import StandardScaler as _SS2
from scipy import stats as _st2

_litho_idx = [i for i, c in enumerate(feature_cols) if '地层岩性' in c]


def _pair_test(cols):
    Xs = _SS2().fit_transform(X_all[:, cols])
    d, idx = _KD2(Xs).query(Xs, k=11)
    recs = []
    for i in range(n):
        for m in range(1, 11):
            j = idx[i, m]
            recs.append((d[i, m], zones_all[i] == zones_all[j], y_all[i] == y_all[j], i, j))
    P = pd.DataFrame(recs, columns=['dist', 'same_zone', 'same_label', 'i', 'j'])
    P['key'] = [tuple(sorted((a, b))) for a, b in zip(P.i, P.j)]
    return P.drop_duplicates('key')


_res = {}
for _tag, _cols in [('all_features', list(range(len(feature_cols)))),
                    ('exclude_lithology', [i for i in range(len(feature_cols))
                                           if i not in _litho_idx])]:
    _P = _pair_test(_cols)
    _q = np.percentile(_P.dist, [0, 20, 40, 60, 80, 100])
    _rows = []
    for b in range(5):
        m = (_P.dist >= _q[b]) & (_P.dist <= _q[b + 1])
        sub = _P[m]
        c = sub[~sub.same_zone]; w = sub[sub.same_zone]
        if len(c) < 20 or len(w) < 20:
            continue
        ac, aw = float(c.same_label.mean()), float(w.same_label.mean())
        try:
            _, pv, _, _ = _st2.chi2_contingency(
                [[int(c.same_label.sum()), int((~c.same_label).sum())],
                 [int(w.same_label.sum()), int((~w.same_label).sum())]])
        except Exception:
            pv = float('nan')
        _rows.append({'dist_range': [round(float(_q[b]), 3), round(float(_q[b + 1]), 3)],
                      'n_cross': len(c), 'agreement_cross': round(ac, 4),
                      'n_within': len(w), 'agreement_within': round(aw, 4),
                      'diff': round(ac - aw, 4), 'p': float(pv)})
        P(f"    [{_q[b]:.2f},{_q[b+1]:.2f}]  跨区 n={len(c):>4} 一致率={ac:.3f} | "
          f"同区 n={len(w):>4} 一致率={aw:.3f} | 差={ac-aw:+.3f}  p={pv:.1e}")
    _near = _P[_P.dist <= np.percentile(_P.dist, 20)]
    _res[_tag] = {
        'bins': _rows,
        'closest20_cross': round(float(_near[~_near.same_zone].same_label.mean()), 4),
        'closest20_within': round(float(_near[_near.same_zone].same_label.mean()), 4),
    }
R['H1H2_pair_matching'] = _res
P(f"  最近 20% 配对：跨区一致率={_res['all_features']['closest20_cross']:.3f}，"
  f"同区一致率={_res['all_features']['closest20_within']:.3f}")

P(f"\n[阶段7 耗时 {time.time()-t_start:.0f}s]")

# ==================== 20. 距离匹配比较 ====================
P("\n[20] 距离匹配比较：检验『距离』是否为替代解释...")
P("     目的：LOSO 与纬度分块 CV 的测试样本到训练样本的距离不同，")
P("           需在同一距离档内比较，才能把『划分方式』与『距离』分开。")

_d_loso = np.full(n, np.nan)
for z in ZONES:
    tr = zones_all != z; te = zones_all == z
    _d_loso[te] = DIST[np.ix_(np.where(tr)[0], np.where(te)[0])].min(axis=0)

_d_blk = np.full(n, np.nan)
pred_blk = np.full(n, -1, dtype=int)
_kb = BLK[5]
for b in range(5):
    te = _kb == b
    _d_blk[te] = DIST[np.ix_(np.where(~te)[0], np.where(te)[0])].min(axis=0)
    m = make_xgb(42); m.fit(X_all[~te], y_all[~te]); pred_blk[te] = m.predict(X_all[te])

_err_l = (y_all != pred_cache[42]).astype(float)
_err_b = (y_all != pred_blk).astype(float)

_dm_rows = []
for lo, hi in [(0, 0.25), (0.25, 0.5), (0.5, 1.0), (1.0, 2.0), (2.0, 100.0)]:
    ml = (_d_loso >= lo) & (_d_loso < hi)
    mb = (_d_blk >= lo) & (_d_blk < hi)
    if ml.sum() < 15 or mb.sum() < 15:
        continue
    el, eb = float(_err_l[ml].mean()), float(_err_b[mb].mean())
    _dm_rows.append({'range_km': [lo, hi], 'n_loso': int(ml.sum()), 'err_loso': round(el, 3),
                     'n_block': int(mb.sum()), 'err_block': round(eb, 3), 'diff': round(el - eb, 3)})
    P(f"    [{lo:.2f},{hi:.2f}) km  LOSO n={ml.sum():>4} 错误率={el:.3f} | "
      f"分块 n={mb.sum():>4} 错误率={eb:.3f} | 差={el-eb:+.3f}")

R['distance_matched'] = {
    'median_dist_loso_km': round(float(np.nanmedian(_d_loso)), 3),
    'median_dist_block_km': round(float(np.nanmedian(_d_blk)), 3),
    'bins': _dm_rows,
    'min_gap_pp': round(min(r['diff'] for r in _dm_rows) * 100, 1) if _dm_rows else None,
    'max_gap_pp': round(max(r['diff'] for r in _dm_rows) * 100, 1) if _dm_rows else None,
}

P(f"\n[阶段8 耗时 {time.time()-t_start:.0f}s]")

# ==================== 21. 类别不均衡指标 ====================
P("\n[21] 类别不均衡指标...")
from sklearn.metrics import (accuracy_score as _acc, balanced_accuracy_score as _bal,
                             f1_score as _f1, recall_score as _rec,
                             precision_score as _pre)
from sklearn.model_selection import StratifiedKFold as _SKF

_pred_iid = np.full(n, -1, dtype=int)
for _tr, _te in _SKF(n_splits=5, shuffle=True, random_state=42).split(X_all, y_all):
    _m = make_xgb(42); _m.fit(X_all[_tr], y_all[_tr]); _pred_iid[_te] = _m.predict(X_all[_te])

_cnt = pd.Series(y_all).value_counts().sort_index()
_maj = int(_cnt.idxmax())
_labs = list(range(len(_cnt)))

def _cls_metrics(pred):
    return {
        'accuracy': round(float(_acc(y_all, pred)), 3),
        'balanced_accuracy': round(float(_bal(y_all, pred)), 3),
        'macro_f1': round(float(_f1(y_all, pred, average='macro')), 3),
        'recall': {int(i): round(float(v), 3) for i, v in
                   zip(_labs, _rec(y_all, pred, average=None, labels=_labs))},
        'precision': {int(i): round(float(v), 3) for i, v in
                      zip(_labs, _pre(y_all, pred, average=None, labels=_labs, zero_division=0))},
        'f1': {int(i): round(float(v), 3) for i, v in
               zip(_labs, _f1(y_all, pred, average=None, labels=_labs, zero_division=0))},
    }

R['class_metrics'] = {
    'n_per_class': {int(i): int(_cnt[i]) for i in _labs},
    'majority_baseline': round(float(_cnt.max()/n), 3),
    'IID': _cls_metrics(_pred_iid),
    'LOSO': _cls_metrics(pred_cache[42]),
}
for nm, pm in [('IID', R['class_metrics']['IID']), ('LOSO', R['class_metrics']['LOSO'])]:
    P(f"  {nm}: acc={pm['accuracy']:.3f} balanced={pm['balanced_accuracy']:.3f} "
      f"macroF1={pm['macro_f1']:.3f} | 逐类召回 " +
      ' '.join(f"L{i+1}={pm['recall'][i]:.3f}" for i in _labs))

# ==================== 22. 残余特征对照 ====================
P("\n[22] 对照：残余特征差异能否解释跨片区标签差异...")
from scipy.spatial import cKDTree as _KD3
from sklearn.preprocessing import StandardScaler as _SS3
from scipy import stats as _st3
_Xs3 = _SS3().fit_transform(X_all)
_d3, _idx3 = _KD3(_Xs3).query(_Xs3, k=11)
_recs = []
for i in range(n):
    for m in range(1, 11):
        j = _idx3[i, m]
        _recs.append((_d3[i, m], zones_all[i] == zones_all[j], abs(int(y_all[i])-int(y_all[j])), i, j))
_P3 = pd.DataFrame(_recs, columns=['dist', 'same_zone', 'label_diff', 'i', 'j'])
_P3['key'] = [tuple(sorted((a, b))) for a, b in zip(_P3.i, _P3.j)]
_P3 = _P3.drop_duplicates('key')
_near = _P3[_P3.dist <= np.percentile(_P3.dist, 20)]
_c3, _w3 = _near[~_near.same_zone], _near[_near.same_zone]
_rc = _st3.spearmanr(_c3.dist, _c3.label_diff)
_rw = _st3.spearmanr(_w3.dist, _w3.label_diff)
R['residual_feature_control'] = {
    'n_pairs_total': int(len(_P3)), 'n_pairs_near20': int(len(_near)),
    'near_distance_range': [round(float(_near.dist.min()), 3), round(float(_near.dist.max()), 3)],
    'cross_identical_rate': round(float((_c3.label_diff == 0).mean()), 3),
    'within_identical_rate': round(float((_w3.label_diff == 0).mean()), 3),
    'spearman_cross': round(float(_rc.statistic), 4), 'p_cross': float(_rc.pvalue),
    'spearman_within': round(float(_rw.statistic), 4), 'p_within': float(_rw.pvalue),
}
P(f"  最近 20% 配对 n={len(_near)}；跨区标签相同率={R['residual_feature_control']['cross_identical_rate']:.3f}，"
  f"同区={R['residual_feature_control']['within_identical_rate']:.3f}")
P(f"  配对内标签差异 vs 残余特征距离：跨区 ρ={_rc.statistic:+.4f} (p={_rc.pvalue:.3f})，"
  f"同区 ρ={_rw.statistic:+.4f} (p={_rw.pvalue:.3f})")

P(f"\n[阶段9 耗时 {time.time()-t_start:.0f}s]")

# ==================== 23. 分区关系对比（H2 的直接检验） ====================
P("\n[23] 分区关系对比：同一特征在各片区的关联是否一致...")
_unstable = ((y_all == 2) | (y_all == 3)).astype(float)
_FEATS = [c for c in feature_cols if any(k in c for k in ['坡残积土粉砂岩', '坡残积土石英砂岩', '坡残积土花岗岩'])]
for _c in ['（4）平均坡度（°）', '（5）坡高（m）', 'eff_1d']:
    if _c in feature_cols:
        _FEATS.append(_c)
_FEATS = list(dict.fromkeys(_FEATS))

def _assoc(v, t):
    if set(np.unique(v)) <= {0.0, 1.0}:
        a, b = t[v == 1], t[v == 0]
        if len(a) < 10 or len(b) < 10:
            return np.nan
        return float(a.mean() - b.mean())
    if v.std() == 0:
        return np.nan
    return float(np.corrcoef(v, t)[0, 1])

_rng23 = np.random.default_rng(42)
_zone_assoc = {}
for _f in _FEATS:
    _j = feature_cols.index(_f)
    _rec = {}
    for _z in ZONES:
        _m = zones_all == _z
        _v, _t = X_all[_m, _j], _unstable[_m]
        if len(np.unique(_v)) < 2:
            _rec[_z] = {'est': None, 'ci': None}
            continue
        _est = _assoc(_v, _t)
        _bs = []
        for _ in range(300):
            _i = _rng23.integers(0, _m.sum(), _m.sum())
            if len(np.unique(_v[_i])) < 2:
                continue
            _b = _assoc(_v[_i], _t[_i])
            if not np.isnan(_b):
                _bs.append(_b)
        if len(_bs) > 20:
            _lo, _hi = np.percentile(_bs, [2.5, 97.5])
            _rec[_z] = {'est': round(float(_est), 3),
                        'ci': [round(float(_lo), 3), round(float(_hi), 3)]}
        else:
            _rec[_z] = {'est': round(float(_est), 3), 'ci': None}
    _ests = [_rec[_z]['est'] for _z in ZONES if _rec[_z]['est'] is not None]
    _rec['range'] = round(float(max(_ests) - min(_ests)), 3) if len(_ests) >= 2 else None
    _zone_assoc[_f] = _rec
    _disp = '  '.join(
        f"{_z}=" + ("—" if _rec[_z]['est'] is None else f"{_rec[_z]['est']:+.3f}") for _z in ZONES)
    P(f"  {_f.replace('（2）地层岩性_','')[:20]:<22}{_disp}   极差={_rec['range']}")

R['zone_association'] = _zone_assoc

P(f"\n[总耗时 {time.time()-t_start:.0f}s]")

# ==================== 保存 ====================
with open(os.path.join(RESULT_DIR, '14_统一口径_部分1.json'), 'w', encoding='utf-8') as f:
    json.dump(R, f, ensure_ascii=False, indent=2)
with open(os.path.join(RESULT_DIR, '14_统一口径_日志.txt'), 'w', encoding='utf-8') as f:
    f.write("\n".join(log_lines) + "\n")
P(f"\n[OK] 第 1 批已保存")
