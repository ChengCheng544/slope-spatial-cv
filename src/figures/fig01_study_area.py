"""
Fig. 1  研究区与三个单元（Zone A–C）
==================================
输入：02_图表/map/地图数据_匿名版.csv（x_local, y_local 为相似变换后的相对坐标）
输出：main/Fig1_study_area.png/.pdf、data/Fig1_points.csv

说明：坐标已做随机旋转+平移，距离关系保持不变但不含地理配准；
     因此图中给出比例尺（km），不给经纬度与指北针定位信息。
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from scipy.spatial import ConvexHull
from _figstyle import *

CSV = os.path.join(BASE, '02_图表', 'map', '地图数据_匿名版.csv')
import csv as _csv
xs, ys, zs, lab = [], [], [], []
with open(CSV, encoding='utf-8-sig') as f:
    for r in _csv.DictReader(f):
        xs.append(float(r['x_local'])); ys.append(float(r['y_local']))
        zs.append(r['zone']); lab.append(r['stability_label'])
x = np.array(xs) / 1000.0      # 若原单位为 m，转为 km
y = np.array(ys) / 1000.0

COL = {'Zone A': '#4C72B0', 'Zone B': '#DD8452', 'Zone C': '#55A868'}
MK = {'1': 'o', '2': 's', '3': '^', '4': 'D'}

fig, ax = plt.subplots(figsize=(MM['double'], 95 / 25.4))
lo_x, hi_x = np.percentile(x, 0.5), np.percentile(x, 99.5)
lo_y, hi_y = np.percentile(y, 0.5), np.percentile(y, 99.5)
keep = (x >= lo_x) & (x <= hi_x) & (y >= lo_y) & (y <= hi_y)
for z in ['Zone A', 'Zone B', 'Zone C']:
    m = (np.array(zs) == z) & keep
    pts = np.column_stack([x[m], y[m]])
    if m.sum() >= 3:
        h = ConvexHull(pts)
        ax.add_patch(Polygon(pts[h.vertices], closed=True, facecolor=COL[z],
                             alpha=0.10, edgecolor=COL[z], lw=0.8, zorder=1))
    ax.scatter(x[m], y[m], s=2.2, c=COL[z], marker='o', linewidths=0,
               alpha=0.8, label=f'{z} (n={int((np.array(zs)==z).sum())})', zorder=2)
    cx, cy = np.median(pts, axis=0)
    ax.text(cx, cy, z, ha='center', va='center', fontsize=7.5,
            color=COL[z], fontweight='bold', zorder=3,
            bbox=dict(boxstyle='round,pad=0.2', fc='white', ec='none', alpha=0.8))

# 比例尺（10 km）
x0, y0 = lo_x + 0.07 * (hi_x - lo_x), hi_y - 0.12 * (hi_y - lo_y)
ax.plot([x0, x0 + 5], [y0, y0], color='k', lw=1.2,
        solid_capstyle='butt', path_effects=None, zorder=5)
ax.plot([x0, x0], [y0 - 0.3, y0 + 0.3], color='k', lw=1.2)
ax.plot([x0 + 5, x0 + 5], [y0 - 0.2, y0 + 0.2], color='k', lw=1.0)
ax.text(x0 + 2.5, y0 - 0.45, '5 km', ha='center', va='top', fontsize=6,
        bbox=dict(boxstyle='square,pad=0.15', fc='white', ec='none'))

ax.set_xlim(lo_x - 0.5, hi_x + 0.5)
ax.set_ylim(lo_y - 0.5, hi_y + 0.5)
ax.set_aspect('equal')
ax.set_xlabel('Relative easting (km)')
ax.set_ylabel('Relative northing (km)')
ax.set_xticks([]); ax.set_yticks([])
ax.legend(loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=3,
          markerscale=3, handletextpad=0.4, columnspacing=1.6)
save(fig, 'Fig1_study_area')
dump('Fig1_points', ['x_km', 'y_km', 'zone', 'stability_label'],
     [[round(a, 3), round(b, 3), c, d] for a, b, c, d in zip(x, y, zs, lab)])
print('[OK] Fig1')
