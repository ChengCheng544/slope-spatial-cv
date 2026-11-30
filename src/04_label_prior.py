"""
H3（标签先验偏移）控制实验
=========================
问题：三个片区的类别构成差异很大（Zone A 以 L1 为主、Zone C 以 L2 为主）。
     LOSO 的失效，有多少能归结为「训练区类别先验 ≠ 目标区类别先验」？

做法（两条互补路径）：
  1. 先验校正（oracle）：已知目标区真实类别先验 π_t，将模型输出的 p(y|x)
     按 π_t(y)/π_train(y) 重加权后重新 argmax。这是先验校正能带来的【上界】
     （真实先验在线部署时未知，需用 EM 估计，效果只会更差）。
  2. 训练集重加权重训：对训练样本按 π_t(y)/π_train(y) 加权后重新训练，
     再在目标区上预测。

判据：
  若校正后准确率/宏 F1 大幅回升 → H3 是主因；
  若几乎不回升 → H3 不足以解释观测到的失效。
"""
import pandas as pd, numpy as np, sys, json
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, recall_score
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
n = len(y)


def xgb():
    return XGBClassifier(n_estimators=150, max_depth=6, learning_rate=0.1,
                         objective='multi:softprob', num_class=4,
                         random_state=42, eval_metric='mlogloss', verbosity=0)


def prior(v):
    c = np.bincount(v, minlength=4).astype(float)
    return c / c.sum()


print("=" * 84)
print("0. 各片区的类别构成（标签先验）")
print("=" * 84)
print(f"  {'片区':<8}" + "".join(f"{'L'+str(i+1):>10}" for i in range(4)) + f"{'n':>8}{'多数类':>10}")
for z in ZONES:
    p = prior(y[zones == z])
    print(f"  {z:<8}" + "".join(f"{q:>10.3f}" for q in p) + f"{(zones==z).sum():>8d}{p.max():>10.3f}")

res = {}
pred0_all = np.full(n, -1)
pred1_all = np.full(n, -1)
pred2_all = np.full(n, -1)

print()
print("=" * 84)
print("1. 逐片区：基线与两种先验校正")
print("=" * 84)
print(f"  {'片区':<9}{'方案':<22}{'准确率':>9}{'宏F1':>9}{'平衡准确率':>12}")

for z in ZONES:
    tr, te = zones != z, zones == z
    m = xgb(); m.fit(X[tr], y[tr])
    P = m.predict_proba(X[te])

    pt = prior(y[te])            # 目标区真实先验（oracle）
    ptr = prior(y[tr])           # 训练区先验

    p0 = P.argmax(1)
    # 先验校正
    w = np.where(ptr > 0, pt / ptr, 0.0)
    Pc = P * w[None, :]
    Pc = Pc / Pc.sum(1, keepdims=True)
    p1 = Pc.argmax(1)

    # 训练集重加权重训
    sw = np.where(ptr > 0, pt / ptr, 0.0)[y[tr]]
    m2 = xgb(); m2.fit(X[tr], y[tr], sample_weight=sw)
    p2 = m2.predict(X[te])

    pred0_all[te] = p0; pred1_all[te] = p1; pred2_all[te] = p2
    yt = y[te]
    rec = {}
    for name, pp in [('基线（无校正）', p0), ('先验校正（oracle）', p1), ('训练集重加权重训', p2)]:
        a = accuracy_score(yt, pp)
        f = f1_score(yt, pp, average='macro', zero_division=0)
        b = balanced_accuracy_score(yt, pp)
        print(f"  {z:<9}{name:<22}{a:>9.3f}{f:>9.3f}{b:>12.3f}")
        rec[name] = {'acc': round(float(a), 3), 'macro_f1': round(float(f), 3),
                     'balanced_acc': round(float(b), 3),
                     'recall': {str(i): round(float(v), 3) for i, v in
                                enumerate(recall_score(yt, pp, average=None, labels=range(4), zero_division=0))}}
    rec['prior_target'] = {str(i): round(float(v), 3) for i, v in enumerate(pt)}
    rec['prior_train'] = {str(i): round(float(v), 3) for i, v in enumerate(ptr)}
    res[z] = rec
    print()

print("=" * 84)
print("2. 池化（全部 1063 例）")
print("=" * 84)
for name, pp in [('基线（无校正）', pred0_all), ('先验校正（oracle）', pred1_all),
                 ('训练集重加权重训', pred2_all)]:
    a = accuracy_score(y, pp)
    f = f1_score(y, pp, average='macro', zero_division=0)
    b = balanced_accuracy_score(y, pp)
    print(f"  {name:<22}{'准确率':>7}{a:>8.3f}{'宏F1':>8}{f:>8.3f}{'平衡准确率':>10}{b:>9.3f}")
    res.setdefault('_pooled', {})[name] = {
        'acc': round(float(a), 3),
        'macro_f1': round(float(f), 3),
        'balanced_acc': round(float(b), 3),
        'recall': {str(i): round(float(v), 3) for i, v in enumerate(
            recall_score(y, pp, average=None, labels=range(4), zero_division=0))}}

print()
print("=" * 84)
print("3. 逐类召回（池化）——先验校正能否救回 L1？")
print("=" * 84)
print(f"  {'类别':<6}{'基线':>10}{'先验校正':>12}{'重加权重训':>14}")
for i in range(4):
    r0 = recall_score(y, pred0_all, average=None, labels=range(4), zero_division=0)[i]
    r1 = recall_score(y, pred1_all, average=None, labels=range(4), zero_division=0)[i]
    r2 = recall_score(y, pred2_all, average=None, labels=range(4), zero_division=0)[i]
    print(f"  L{i+1:<5}{r0:>10.3f}{r1:>12.3f}{r2:>14.3f}")

print()
print("=" * 84)
print("4. 解读")
print("=" * 84)
a0 = res['_pooled']['基线（无校正）']['acc']
a1 = res['_pooled']['先验校正（oracle）']['acc']
a2 = res['_pooled']['训练集重加权重训']['acc']
print(f"  先验校正带来的准确率变化（上界）：{a1-a0:+.3f}")
print(f"  重加权重训带来的准确率变化：      {a2-a0:+.3f}")
print("  若两项变化都很小 → 类别构成差异（H3）不足以解释观测到的空间失效。")

json.dump(res, open('09_空间分析实验/结果数据/22_标签先验控制.json', 'w', encoding='utf-8'),
          ensure_ascii=False, indent=2)
print("\n[OK] 已保存 结果数据/22_标签先验控制.json")
