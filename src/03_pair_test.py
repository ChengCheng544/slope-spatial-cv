"""
配对检验的严谨化 + 生成全部补充材料表
=====================================
针对学弟/学长意见：「10 个最近邻」构造的配对相互重叠，不是独立配对，
直接做卡方会重复计数、低估方差。

本脚本做三件事：
  A. 用「互为最近邻」(mutual nearest neighbour) 重做，配对之间重叠大幅减少
  B. 用样本层面的置换检验求 p 值（保留配对结构，不假设独立）
  C. 输出全部补充材料表为 Excel
"""
import pandas as pd
import numpy as np
from scipy.spatial import cKDTree
from scipy import stats
from sklearn.preprocessing import StandardScaler, LabelEncoder
import json, sys, os
sys.stdout.reconfigure(encoding='utf-8')

ZONE_MAP = {'Zone A': 'Zone A', 'Zone B': 'Zone B', 'Zone C': 'Zone C'}  # real unit names withheld
ZONES = ['Zone A', 'Zone B', 'Zone C']
INVALID = [268, 459, 1147]

df = pd.read_csv('05_LSTM时序实验/365天全周期/feature_matrix_with_latlon.csv', encoding='utf-8-sig')
clean = pd.read_csv('02_数据预处理与特征工程/工点信息表_clean_processed.csv', encoding='gbk')
df['street'] = clean[clean.columns[1]].values
df['litho'] = clean['（2）地层岩性'].values
feature_cols = [c for c in df.columns[1:85] if c not in ['street', 'litho']]
use = df['street'].isin(ZONE_MAP).values & ~df['工点编号'].isin(INVALID).values
X = df.loc[use, feature_cols].values.astype(float)
y = LabelEncoder().fit_transform(df.loc[use, df.columns[85]].values)
zones = np.array([ZONE_MAP[s] for s in df.loc[use, 'street'].values])
n = len(y)

Xs = StandardScaler().fit_transform(X)
d, idx = cKDTree(Xs).query(Xs, k=2)
nn = idx[:, 1]                      # 每个样本的最近邻
d_nn = d[:, 1]

# ---------- A. 互为最近邻 ----------
pairs = []
for i in range(n):
    j = nn[i]
    if nn[j] == i and i < j:
        pairs.append((i, j, d_nn[i]))
Pm = pd.DataFrame(pairs, columns=['i', 'j', 'dist'])
Pm['same_zone'] = [zones[i] == zones[j] for i, j in zip(Pm.i, Pm.j)]
Pm['same_label'] = [y[i] == y[j] for i, j in zip(Pm.i, Pm.j)]
Pm['label_diff'] = [abs(int(y[i]) - int(y[j])) for i, j in zip(Pm.i, Pm.j)]

print("=" * 78)
print("A. 互为最近邻 (mutual NN) 的配对")
print("=" * 78)
print(f"  互 NN 配对总数: {len(Pm)}  （普通 KNN 去重后为 7261）")
print(f"  参与配对的唯一样本数: {len(set(Pm.i) | set(Pm.j))} / {n}")
c, w = Pm[~Pm.same_zone], Pm[Pm.same_zone]
print(f"  跨片区: n={len(c)}  一致率={c.same_label.mean():.3f}  平均标签差={c.label_diff.mean():.3f}")
print(f"  同片区: n={len(w)}  一致率={w.same_label.mean():.3f}  平均标签差={w.label_diff.mean():.3f}")
print(f"  差值: {c.same_label.mean() - w.same_label.mean():+.3f}")

# ---------- B. 置换检验 ----------
print()
print("=" * 78)
print("B. 置换检验（样本层面，保留配对结构）")
print("=" * 78)
print("  做法：随机重排每个样本的片区标签 999 次，每次重算「跨区一致率 − 同区一致率」")
obs = c.same_label.mean() - w.same_label.mean()
rng = np.random.default_rng(42)
null = np.zeros(999)
for b in range(999):
    zp = rng.permutation(zones)
    sz = np.array([zp[i] == zp[j] for i, j in zip(Pm.i, Pm.j)])
    cc = Pm.same_label[~sz].mean() if (~sz).sum() else np.nan
    ww = Pm.same_label[sz].mean() if sz.sum() else np.nan
    null[b] = cc - ww
p_perm = (np.sum(null <= obs) + 1) / 1000
print(f"  观测差值 = {obs:+.4f}")
print(f"  置换分布: 均值={np.nanmean(null):+.4f}, 标准差={np.nanstd(null):.4f}, 最小={np.nanmin(null):+.4f}")
print(f"  置换 p = {p_perm:.4f}  （即：随机重排片区后，差值小于实测值的概率）")

# 对照：普通 KNN 配对的同一个检验
recs = []
for i in range(n):
    for m in range(1, 11):
        recs.append((i, idx[i, m] if idx.shape[1] > 10 else None))
d2, idx2 = cKDTree(Xs).query(Xs, k=11)
recs = [(i, idx2[i, m], d2[i, m]) for i in range(n) for m in range(1, 11)]
Pk = pd.DataFrame(recs, columns=['i', 'j', 'dist'])
Pk['key'] = [tuple(sorted((a, b))) for a, b in zip(Pk.i, Pk.j)]
Pk = Pk.drop_duplicates('key')
Pk['same_zone'] = [zones[i] == zones[j] for i, j in zip(Pk.i, Pk.j)]
Pk['same_label'] = [y[i] == y[j] for i, j in zip(Pk.i, Pk.j)]
obs_knn = Pk.same_label[~Pk.same_zone].mean() - Pk.same_label[Pk.same_zone].mean()
print()
print(f"  对照：普通 KNN(10) 配对 n={len(Pk)}，差值={obs_knn:+.4f}")

# ---------- C. 补充材料表 ----------
print()
print("=" * 78)
print("C. 生成补充材料表")
print("=" * 78)
R = json.load(open('09_空间分析实验/结果数据/14_统一口径_部分1.json', encoding='utf-8'))
out_dir = '07_论文与文档/01_当前工作'
os.makedirs(out_dir, exist_ok=True)
xls_path = os.path.join(out_dir, '补充材料表_S1-S10.xlsx')

with pd.ExcelWriter(xls_path, engine='openpyxl') as w_:

    # S1 空间自相关最强的特征
    pd.DataFrame(R['table2_panelB']).to_excel(w_, sheet_name='S1_特征Moran', index=False)

    # S2 半变异函数参数
    pd.DataFrame([{'变量': k, **v} for k, v in R['table2_panelC'].items()]).to_excel(
        w_, sheet_name='S2_半变异参数', index=False)

    # S3 残差空间自相关
    t4 = R['table4_residual']
    pd.DataFrame([
        {'指标': 'Accuracy', 'Random CV': t4['random_cv']['accuracy'], 'LOSO': t4['loso']['accuracy']},
        {'指标': 'Abs residual Moran I', 'Random CV': t4['random_cv']['I_abs'], 'LOSO': t4['loso']['I_abs']},
        {'指标': 'z', 'Random CV': t4['random_cv']['z_abs'], 'LOSO': t4['loso']['z_abs']},
        {'指标': 'p', 'Random CV': t4['random_cv']['p_abs'], 'LOSO': t4['loso']['p_abs']},
        {'指标': 'Binary error Moran I', 'Random CV': t4['random_cv']['I_bin'], 'LOSO': t4['loso']['I_bin']},
        {'指标': 'z', 'Random CV': t4['random_cv']['z_bin'], 'LOSO': t4['loso']['z_bin']},
        {'指标': 'p', 'Random CV': t4['random_cv']['p_bin'], 'LOSO': t4['loso']['p_bin']},
    ]).to_excel(w_, sheet_name='S3_残差Moran', index=False)

    # S4 交叉半变异
    pd.DataFrame([{'特征': k, **v} for k, v in R['table3_cross_semivariogram'].items()]).to_excel(
        w_, sheet_name='S4_交叉半变异', index=False)

    # S5 LOGO
    pd.DataFrame([{'留出地层': k, **v} for k, v in R['table7_logo']['per_lithology'].items()]).to_excel(
        w_, sheet_name='S5_LOGO', index=False)

    # S6 误差-距离
    pd.DataFrame(R['error_distance']['bins']).to_excel(w_, sheet_name='S6_误差距离', index=False)

    # S7 多重比较
    pd.DataFrame([R.get('M1_multiple_comparison', {})]).T.to_excel(w_, sheet_name='S7_多重比较')

    # S8 距离匹配
    dm = R.get('distance_matched', {})
    if dm.get('bins'):
        pd.DataFrame(dm['bins']).to_excel(w_, sheet_name='S8_距离匹配', index=False)

    # S9 逐类指标
    cm = R.get('class_metrics', {})
    if cm:
        rows = []
        for cls in ['0', '1', '2', '3']:
            rows.append({
                '类别': f'L{int(cls)+1}', 'n': cm['n_per_class'][cls],
                'IID_precision': cm['IID']['precision'][cls], 'IID_recall': cm['IID']['recall'][cls],
                'IID_F1': cm['IID']['f1'][cls],
                'LOSO_precision': cm['LOSO']['precision'][cls], 'LOSO_recall': cm['LOSO']['recall'][cls],
                'LOSO_F1': cm['LOSO']['f1'][cls]})
        pd.DataFrame(rows).to_excel(w_, sheet_name='S9_逐类指标', index=False)

    # S10 残余特征对照
    rf = R.get('residual_feature_control', {})
    if rf:
        pd.DataFrame([rf]).T.to_excel(w_, sheet_name='S10_残余特征对照')

    # 新增：互为最近邻的检验结果
    pd.DataFrame([
        {'方法': '普通 KNN(10) 去重配对', '配对数': len(Pk),
         '跨区一致率': round(float(Pk.same_label[~Pk.same_zone].mean()), 3),
         '同区一致率': round(float(Pk.same_label[Pk.same_zone].mean()), 3),
         '差值': round(float(obs_knn), 3)},
        {'方法': '互为最近邻 (mutual NN)', '配对数': len(Pm),
         '跨区一致率': round(float(c.same_label.mean()), 3),
         '同区一致率': round(float(w.same_label.mean()), 3),
         '差值': round(float(obs), 3)},
    ]).to_excel(w_, sheet_name='S11_独立性检验', index=False)

print(f"  [OK] {xls_path}")
print(f"  工作表: S1–S11")

json.dump({
    'mutual_nn': {'n_pairs': int(len(Pm)), 'n_samples_involved': int(len(set(Pm.i) | set(Pm.j))),
                  'cross_rate': round(float(c.same_label.mean()), 4),
                  'within_rate': round(float(w.same_label.mean()), 4),
                  'diff': round(float(obs), 4)},
    'knn10': {'n_pairs': int(len(Pk)), 'diff': round(float(obs_knn), 4)},
    'permutation': {'observed': round(float(obs), 4), 'p': float(p_perm), 'n_perm': 999,
                    'null_mean': round(float(np.nanmean(null)), 4),
                    'null_sd': round(float(np.nanstd(null)), 4)},
}, open('09_空间分析实验/结果数据/20_配对独立性检验.json', 'w', encoding='utf-8'),
    ensure_ascii=False, indent=2)
