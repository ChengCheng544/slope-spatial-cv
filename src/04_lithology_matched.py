"""
岩性匹配的 LOSO：直接回答"LOGO 掉点少，说明失效是不是只由岩性陌生造成？"
=====================================================================
思路：
  对每个被留出的片区，只保留【其岩性类别在训练片区中也出现过】的测试样本。
  若这些"岩性也见过"的样本仍然大幅失效，则岩性（LOGO 检验的那个量）
  不可能是主因；LOGO 掉点少只是因为它的测试样本仍来自训练过的单元。

同时报告：
  - 匹配子集上的 LOSO 准确率
  - 未匹配子集（岩性在训练集中缺席）上的 LOSO 准确率
  - 匹配子集上 IID 5 折准确率（作为对照）
"""
import pandas as pd, numpy as np, sys, json
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
sys.stdout.reconfigure(encoding='utf-8')

ZONE_MAP = {'Zone A': 'Zone A', 'Zone B': 'Zone B', 'Zone C': 'Zone C'}  # real unit names withheld
ZONES = ['Zone A', 'Zone B', 'Zone C']
INVALID = [268, 459, 1147]
SEEDS = [42, 59, 76, 93, 110]

df = pd.read_csv('05_LSTM时序实验/365天全周期/feature_matrix_with_latlon.csv', encoding='utf-8-sig')
clean = pd.read_csv('02_数据预处理与特征工程/工点信息表_clean_processed.csv', encoding='gbk')
df['street'] = clean[clean.columns[1]].values
fc = [c for c in df.columns[1:85] if c not in ['street']]
use = df['street'].isin(ZONE_MAP).values & ~df['工点编号'].isin(INVALID).values
X = df.loc[use, fc].values.astype(float)
y = LabelEncoder().fit_transform(df.loc[use, df.columns[85]].values)
zones = np.array([ZONE_MAP[s] for s in df.loc[use, 'street'].values])
n = len(y)

# 岩性类别 = 9 个 one-hot 列中的取值
LITH = [c for c in fc if c.startswith('（2）地层岩性')]
lith = np.array(LITH)[X[:, [fc.index(c) for c in LITH]].argmax(1)]


def xgb(seed=42):
    return XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1,
                         objective='multi:softprob', num_class=4,
                         random_state=seed, eval_metric='mlogloss', verbosity=0)


print("=" * 86)
print("1. 各岩性的分布（三个片区是否都出现）")
print("=" * 86)
print(f"  {'岩性':<28}" + "".join(f"{z:>10}" for z in ZONES) + f"{'合计':>8}")
for l in sorted(set(lith)):
    cnts = [(int(((zones == z) & (lith == l)).sum())) for z in ZONES]
    print(f"  {l.replace('（2）地层岩性_', '')[:26]:<28}" + "".join(f"{c:>10d}" for c in cnts)
          + f"{sum(cnts):>8d}")

# LOSO 预测
pred = np.full(n, -1, dtype=int)
matched = np.zeros(n, dtype=bool)
for z in ZONES:
    tr, te = zones != z, zones == z
    m = xgb(); m.fit(X[tr], y[tr])
    pred[te] = m.predict(X[te])
    lith_tr = set(lith[tr])
    matched[te] = [l in lith_tr for l in lith[te]]

print()
print("=" * 86)
print("2. 岩性匹配子集 vs 未匹配子集：LOSO 表现")
print("=" * 86)
print(f"  {'子集':<22}{'n':>8}{'LOSO准确率':>14}{'平衡准确率':>14}")
res = {}
for name, m_ in [('已匹配（岩性见过）', matched), ('未匹配（岩性缺席）', ~matched),
                 ('全部', np.ones(n, dtype=bool))]:
    if m_.sum() == 0:
        continue
    a = accuracy_score(y[m_], pred[m_])
    b = balanced_accuracy_score(y[m_], pred[m_])
    print(f"  {name:<22}{int(m_.sum()):>8}{a:>14.3f}{b:>14.3f}")
    res[name] = {'n': int(m_.sum()), 'acc': round(float(a), 3), 'balanced_acc': round(float(b), 3)}

print()
print("=" * 86)
print("3. 匹配子集上的 IID 5 折（对照）")
print("=" * 86)
Xm, ym = X[matched], y[matched]
accs = []
for s in SEEDS:
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=s)
    p = np.full(len(ym), -1, dtype=int)
    for tri, tei in skf.split(Xm, ym):
        mm = xgb(s); mm.fit(Xm[tri], ym[tri]); p[tei] = mm.predict(Xm[tei])
    accs.append(accuracy_score(ym, p))
iid_m = float(np.mean(accs))
print(f"  匹配子集 IID 5 折 = {iid_m:.3f} ± {np.std(accs):.3f}  (n={len(ym)})")
res['matched_IID'] = {'acc': round(iid_m, 3), 'std': round(float(np.std(accs)), 3), 'n': len(ym)}

print()
print("=" * 86)
print("4. 结论")
print("=" * 86)
gap = (iid_m - res['已匹配（岩性见过）']['acc']) * 100
print(f"  在岩性全部出现于训练集的样本中，LOSO 相对 IID 仍下降 {gap:.1f} pp。")
print("  → 若该降幅接近全体样本的降幅，则岩性陌生度不足以解释失效。")

res['gap_matched_pp'] = round(float(gap), 1)
json.dump(res, open('09_空间分析实验/结果数据/24_岩性匹配LOSO.json', 'w', encoding='utf-8'),
          ensure_ascii=False, indent=2)
print("\n[OK] 已保存 结果数据/24_岩性匹配LOSO.json")
