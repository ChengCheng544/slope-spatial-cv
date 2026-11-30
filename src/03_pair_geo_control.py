"""
配对检验的关键混淆：配对之间的地理距离
=====================================
问题：同片区的特征配对，地理上也更近；而标签本身有空间自相关。
      => "同区一致率高"可能来自空间自相关，而非"规则相同"。

做法：
  1. 计算每个特征配对双方之间的地理距离
  2. 比较同区 / 跨区配对的地理距离分布
  3. 按地理距离分层，在同一地理距离档内比较标签一致率
  4. 若差异消失 => 原检验被地理距离混淆；若仍在 => H2 得到支持
"""
import pandas as pd, numpy as np, sys
from scipy.spatial import cKDTree
from sklearn.preprocessing import StandardScaler, LabelEncoder
sys.stdout.reconfigure(encoding='utf-8')

ZONE_MAP = {'Zone A': 'Zone A', 'Zone B': 'Zone B', 'Zone C': 'Zone C'}  # real unit names withheld
INVALID = [268, 459, 1147]
df = pd.read_csv('05_LSTM时序实验/365天全周期/feature_matrix_with_latlon.csv', encoding='utf-8-sig')
clean = pd.read_csv('02_数据预处理与特征工程/工点信息表_clean_processed.csv', encoding='gbk')
df['street'] = clean[clean.columns[1]].values
fc = [c for c in df.columns[1:85] if c not in ['street']]
use = df['street'].isin(ZONE_MAP).values & ~df['工点编号'].isin(INVALID).values
X = df.loc[use, fc].values.astype(float)
y = LabelEncoder().fit_transform(df.loc[use, df.columns[85]].values)
zones = np.array([ZONE_MAP[s] for s in df.loc[use, 'street'].values])
coords = np.column_stack([df.loc[use, 'lat'].values, df.loc[use, 'lon'].values])
n = len(y)

def hav(a, b):
    la = np.radians(a[:, 0]); lo = np.radians(a[:, 1])
    lb = np.radians(b[:, 0]); lob = np.radians(b[:, 1])
    dla = la[:, None]-lb[None, :]; dlo = lo[:, None]-lob[None, :]
    x = np.sin(dla/2)**2 + np.cos(la[:, None])*np.cos(lb[None, :])*np.sin(dlo/2)**2
    return 6371.0*2*np.arctan2(np.sqrt(x), np.sqrt(1-x))

Xs = StandardScaler().fit_transform(X)
d, idx = cKDTree(Xs).query(Xs, k=11)
recs = [(i, idx[i, m], d[i, m]) for i in range(n) for m in range(1, 11)]
P = pd.DataFrame(recs, columns=['i', 'j', 'fdist'])
P['key'] = [tuple(sorted((a, b))) for a, b in zip(P.i, P.j)]
P = P.drop_duplicates('key')

# 地理距离
gi = hav(coords, coords)
P['gdist'] = [gi[i, j] for i, j in zip(P.i, P.j)]
P['same_zone'] = [zones[i] == zones[j] for i, j in zip(P.i, P.j)]
P['same_label'] = [y[i] == y[j] for i, j in zip(P.i, P.j)]

print("=" * 80)
print("1. 同区 vs 跨区配对：特征距离与地理距离")
print("=" * 80)
for lab, sub in [('同片区', P[P.same_zone]), ('跨片区', P[~P.same_zone])]:
    print(f"  {lab}: n={len(sub):>5}  特征距离中位数={sub.fdist.median():.3f}  "
          f"地理距离中位数={sub.gdist.median():.2f} km  "
          f"(P10={sub.gdist.quantile(.1):.2f}, P90={sub.gdist.quantile(.9):.2f})")

print()
print("=" * 80)
print("2. 关键检验：按【地理距离】分层，同区 vs 跨区的标签一致率")
print("=" * 80)
bins = [0, 0.5, 1, 2, 3, 5, 100]
print(f"  {'地理距离档(km)':<16}{'同区 n':>8}{'同区一致':>10}{'跨区 n':>8}{'跨区一致':>10}{'差值':>10}")
print("  " + "-" * 66)
rows = []
for lo, hi in zip(bins[:-1], bins[1:]):
    m = (P.gdist >= lo) & (P.gdist < hi)
    s = P[m]
    w, c = s[s.same_zone], s[~s.same_zone]
    if len(w) < 15 or len(c) < 15:
        print(f"  [{lo},{hi}){'':<10}{len(w):>8}{'—':>10}{len(c):>8}{'—':>10}{'样本不足':>10}")
        continue
    aw, ac = w.same_label.mean(), c.same_label.mean()
    print(f"  [{lo},{hi}){'':<10}{len(w):>8}{aw:>10.3f}{len(c):>8}{ac:>10.3f}{ac-aw:>+10.3f}")
    rows.append({'range': (lo, hi), 'n_w': len(w), 'aw': round(float(aw), 3),
                 'n_c': len(c), 'ac': round(float(ac), 3), 'diff': round(float(ac-aw), 3)})

print()
print("=" * 80)
print("3. 双重控制：同时限制在【特征近】且【地理近】的配对中")
print("=" * 80)
near_f = P[P.fdist <= np.percentile(P.fdist, 20)]
print(f"  特征最近的 20% 配对: n={len(near_f)}，其地理距离中位数={near_f.gdist.median():.2f} km")
for lo, hi in [(0, 1), (1, 2), (2, 5)]:
    s = near_f[(near_f.gdist >= lo) & (near_f.gdist < hi)]
    w, c = s[s.same_zone], s[~s.same_zone]
    if len(w) < 10 or len(c) < 10:
        print(f"  [{lo},{hi}) km: 同区 n={len(w)}, 跨区 n={len(c)} —— 样本不足")
        continue
    print(f"  [{lo},{hi}) km: 同区 n={len(w)} 一致率={w.same_label.mean():.3f} | "
          f"跨区 n={len(c)} 一致率={c.same_label.mean():.3f} | 差={c.same_label.mean()-w.same_label.mean():+.3f}")

print()
print("=" * 80)
print("4. 解读")
print("=" * 80)
print("  若第 2 节中，在同一地理距离档内差值仍显著为负 → 说明区域效应独立于地理距离，H2 得到支持")
print("  若差值在各档内接近 0 → 说明原检验的差异主要由『同区配对地理更近 + 标签空间自相关』造成")
