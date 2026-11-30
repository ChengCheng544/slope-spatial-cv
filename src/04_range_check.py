"""
3.2.3「同一特征在各片区关联方向反转」的取值范围稳健性检查
=========================================================
质疑：片区内计算的是**边际**关联，若两片的该特征取值范围不同，
     非线性关系在不同区段会呈现不同斜率/方向，这不等于"关系随空间变化"。

做法：把两个片区同时限制在**共同取值范围**内（各自 5–95 百分位的交集），
     在该子集上重新估计关联强度与方向。若反转仍存在，则该解释被排除。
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

FEATS = [c for c in ['（4）平均坡度（°）', '（5）坡高（m）'] if c in fc]
rng = np.random.default_rng(42)


def assoc(v, t):
    if v.std() == 0:
        return np.nan
    return float(np.corrcoef(v, t)[0, 1])


def boot_ci(v, t, n_boot=300):
    m = len(v)
    out = []
    for _ in range(n_boot):
        i = rng.integers(0, m, m)
        if v[i].std() == 0:
            continue
        out.append(assoc(v[i], t[i]))
    out = np.array([o for o in out if not np.isnan(o)])
    return (np.percentile(out, [2.5, 97.5]) if len(out) > 20 else (np.nan, np.nan))


out = {}
print("=" * 92)
print("共同取值范围内的关联强度（5–95 百分位交集）")
print("=" * 92)
for f in FEATS:
    j = fc.index(f)
    v = X[:, j]
    print(f"\n【{f}】")
    # 各片区的取值范围
    for z in ZONES:
        m = zones == z
        q = np.percentile(v[m], [5, 50, 95])
        print(f"  {z}: P5={q[0]:.2f}  P50={q[1]:.2f}  P95={q[2]:.2f}  (n={m.sum()})")

    rec = {}
    for a, b in [('Zone A', 'Zone C'), ('Zone A', 'Zone B'), ('Zone B', 'Zone C')]:
        ma, mb = zones == a, zones == b
        lo = max(np.percentile(v[ma], 5), np.percentile(v[mb], 5))
        hi = min(np.percentile(v[ma], 95), np.percentile(v[mb], 95))
        print(f"\n  {a} vs {b}：共同区间 [{lo:.2f}, {hi:.2f}]")
        pair = {}
        for z, mz in [(a, ma), (b, mb)]:
            sel = mz & (v >= lo) & (v <= hi)
            est = assoc(v[sel], unstable[sel])
            ci = boot_ci(v[sel], unstable[sel])
            pair[z] = {'n': int(sel.sum()), 'est': round(est, 3),
                       'ci': [round(float(ci[0]), 3), round(float(ci[1]), 3)]}
            print(f"    {z}: n={sel.sum():>4}  关联={est:+.3f}  CI[{ci[0]:+.2f}, {ci[1]:+.2f}]")
        ea, eb = pair[a]['est'], pair[b]['est']
        flag = '方向反转' if ea * eb < 0 else '方向一致'
        print(f"    → 差 {eb-ea:+.3f}（{flag}）")
        rec[f'{a}|{b}'] = {'range': [round(float(lo), 2), round(float(hi), 2)],
                           'zones': pair, 'diff': round(float(eb - ea), 3), 'reversed': ea * eb < 0}
    out[f] = rec


print()
print("=" * 92)
print("解读：若共同取值范围内方向仍反转且置信区间不重叠 → 反转不能由取值范围不同解释")
print("=" * 92)
json.dump(out, open('09_空间分析实验/结果数据/23_关联反转取值范围检验.json', 'w', encoding='utf-8'),
          ensure_ascii=False, indent=2)
print("[OK] 已保存 结果数据/23_关联反转取值范围检验.json")
