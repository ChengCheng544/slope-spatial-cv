"""
更直接的 H2 检验：同一特征在不同片区的关联方向是否一致
=====================================================
H2 的定义是「特征—标签关系随空间单元变化」。
比交叉半变异更直接的做法：在每个片区内部单独估计「特征与不稳定性的关联」，
然后比较三个片区之间的差异是否超出抽样误差。

指标：
  二元特征：P(不稳定 | 特征=1) − P(不稳定 | 特征=0)
  连续特征：与「是否不稳定」的点二列相关
不确定性：bootstrap 95% 置信区间
"""
import pandas as pd, numpy as np, sys, json
from sklearn.preprocessing import LabelEncoder
sys.stdout.reconfigure(encoding='utf-8')

ZONE_MAP = {'Zone A': 'Zone A', 'Zone B': 'Zone B', 'Zone C': 'Zone C'}  # real unit names withheld
ZONES = ['Zone A', 'Zone B', 'Zone C']
INVALID = [268, 459, 1147]

df = pd.read_csv('05_LSTM时序实验/365天全周期/feature_matrix_with_latlon.csv', encoding='utf-8-sig')
clean = pd.read_csv('02_数据预处理与特征工程/工点信息表_clean_processed.csv', encoding='gbk')
df['street'] = clean[clean.columns[1]].values
fc = [c for c in df.columns[1:85] if c not in ['street']]
use = df['street'].isin(ZONE_MAP).values & ~df['工点编号'].isin(INVALID).values
X = df.loc[use, fc].values.astype(float)
y = LabelEncoder().fit_transform(df.loc[use, df.columns[85]].values)
zones = np.array([ZONE_MAP[s] for s in df.loc[use, 'street'].values])
unstable = ((y == 2) | (y == 3)).astype(float)

# 选特征：三类地质 + 坡度 + 坡高 + 降雨
FEATS = [c for c in fc if any(k in c for k in ['坡残积土粉砂岩', '坡残积土石英砂岩', '坡残积土花岗岩'])]
for c in ['（4）平均坡度（°）', '（5）坡高（m）', 'eff_1d']:
    if c in fc: FEATS.append(c)
FEATS = list(dict.fromkeys(FEATS))

def assoc(v, t):
    """二元特征返回率差；连续特征返回点二列相关"""
    if set(np.unique(v)) <= {0.0, 1.0}:
        a, b = t[v == 1], t[v == 0]
        if len(a) < 10 or len(b) < 10: return np.nan
        return a.mean() - b.mean()
    if v.std() == 0: return np.nan
    return np.corrcoef(v, t)[0, 1]

rng = np.random.default_rng(42)
print("=" * 88)
print("同一特征在三个片区内的关联强度（括号内为 bootstrap 95% CI）")
print("=" * 88)
print(f"{'特征':<24}{'Zone A':>20}{'Zone B':>20}{'Zone C':>20}{'跨区极差':>12}")
print("-" * 88)

out = {}
for f in FEATS:
    j = fc.index(f)
    vals = {}
    for z in ZONES:
        m = zones == z
        v, t = X[m, j], unstable[m]
        if len(np.unique(v)) < 2:
            vals[z] = (np.nan, np.nan, np.nan); continue
        est = assoc(v, t)
        # bootstrap
        bs = []
        for _ in range(300):
            i = rng.integers(0, m.sum(), m.sum())
            if len(np.unique(v[i])) < 2: continue
            bs.append(assoc(v[i], t[i]))
        bs = np.array([b for b in bs if not np.isnan(b)])
        lo, hi = (np.percentile(bs, [2.5, 97.5]) if len(bs) > 20 else (np.nan, np.nan))
        vals[z] = (est, lo, hi)
    ests = [vals[z][0] for z in ZONES]
    rng_ = (max(ests) - min(ests)) if all(not np.isnan(e) for e in ests) else np.nan
    def fmt(t):
        if np.isnan(t[0]): return '—'
        return f"{t[0]:+.3f} [{t[1]:+.2f},{t[2]:+.2f}]"
    print(f"{f.replace('（2）地层岩性_','')[:22]:<24}{fmt(vals['Zone A']):>20}"
          f"{fmt(vals['Zone B']):>20}{fmt(vals['Zone C']):>20}{rng_:>12.3f}")
    out[f] = {z: [None if np.isnan(vals[z][0]) else round(float(vals[z][0]), 3) for _ in [0]][0] for z in ZONES}
    out[f]['_ci'] = {z: ([None if np.isnan(vals[z][1]) else round(float(vals[z][1]),3),
                          None if np.isnan(vals[z][2]) else round(float(vals[z][2]),3)]) for z in ZONES}
    out[f]['_range'] = None if np.isnan(rng_) else round(float(rng_), 3)

print()
print("=" * 88)
print("解读")
print("=" * 88)
print("  若各片区的点估计方向相反、且置信区间不重叠 → 关系随片区变化（H2 的直接证据）")
print("  若三点估计接近、置信区间大量重叠 → 关系在各片区一致（H2 证据弱）")
print()
print("  注：二元特征的率差 = P(不稳定|有该特征) − P(不稳定|无该特征)，取值范围约 −1~+1")
print("      连续特征为点二列相关，取值范围 −1~+1")

json.dump(out, open('09_空间分析实验/结果数据/21_分区关系对比.json','w',encoding='utf-8'),
          ensure_ascii=False, indent=2)
print("\n[OK] 已保存 结果数据/21_分区关系对比.json")
