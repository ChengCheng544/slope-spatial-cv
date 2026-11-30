"""全项目统一绘图风格（BEG 规范）
单栏 84 mm，通栏 174 mm；Arial 7 pt；导出 PNG(600 dpi) + PDF(矢量) + 绘图数据 CSV。
"""
import os, json, csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

BASE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = os.path.dirname(BASE)                       # D:\边坡预警
JSON = os.path.join(ROOT, '09_空间分析实验', '结果数据', '14_统一口径_部分1.json')
MAIN = os.path.join(BASE, '02_图表', 'main')
DATA = os.path.join(BASE, '02_图表', 'data')
SUPP = os.path.join(BASE, '02_图表', 'supp')

MM = {'single': 84 / 25.4, 'double': 174 / 25.4}

# 配色：色盲友好 + 灰度可区分（BEG 印刷可能转灰）
C_IID   = '#4C72B0'
C_LOSO  = '#C44E52'
C_BLOCK = '#55A868'
C_ACC   = '#8172B2'
GREY    = '#8C8C8C'

plt.rcParams.update({
    'font.family': 'Arial', 'font.size': 7,
    'axes.linewidth': 0.6,
    'xtick.major.width': 0.6, 'ytick.major.width': 0.6,
    'xtick.labelsize': 6.5, 'ytick.labelsize': 6.5,
    'legend.fontsize': 6.5, 'legend.frameon': False,
    'axes.spines.top': False, 'axes.spines.right': False,
    'savefig.dpi': 600, 'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02,
})


def load():
    return json.load(open(JSON, encoding='utf-8'))


def save(fig, name, sub='main'):
    d = {'main': MAIN, 'supp': SUPP}[sub]
    os.makedirs(d, exist_ok=True); os.makedirs(DATA, exist_ok=True)
    fig.savefig(os.path.join(d, name + '.png'))
    fig.savefig(os.path.join(d, name + '.pdf'))
    plt.close(fig)


def dump(name, header, rows):
    os.makedirs(DATA, exist_ok=True)
    with open(os.path.join(DATA, name + '.csv'), 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
