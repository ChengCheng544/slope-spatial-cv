"""
Generate a synthetic dataset with the same structure as the study data.

IMPORTANT
---------
This file does NOT contain, perturb, or otherwise derive from the original
survey data. Every value is drawn from the explicitly specified generative
model below. The output exists only so that the analysis code can be executed
end to end; it reproduces neither the paper's numbers nor its conclusions.

Run:  python make_synthetic.py
Out:  features.csv
"""
import numpy as np
import pandas as pd
from pathlib import Path

RNG = np.random.default_rng(2026)
ZONES = ['Zone A', 'Zone B', 'Zone C']
N_ZONE = {'Zone A': 443, 'Zone B': 388, 'Zone C': 232}

BLOCKS = {'lith': 9, 'struct': 4, 'catch': 2, 'protect': 39, 'history': 25}
LABELS = [1, 2, 3, 4]

PRIOR = {
    'Zone A': [0.47, 0.13, 0.32, 0.08],
    'Zone B': [0.06, 0.50, 0.24, 0.20],
    'Zone C': [0.15, 0.66, 0.18, 0.01],
}
COEF = {
    'Zone A': dict(angle=-0.9, height=+0.4, lith=+0.6),
    'Zone B': dict(angle=+0.3, height=-0.7, lith=+0.1),
    'Zone C': dict(angle=+1.0, height=-0.3, lith=+0.2),
}

rows = []
for z in ZONES:
    n = N_ZONE[z]
    centre = {'Zone A': (6.0, 3.0), 'Zone B': (-9.0, -4.0), 'Zone C': (2.0, -8.0)}[z]
    xy = RNG.normal(centre, 4.0, size=(n, 2))
    field = np.sin(xy[:, 0] / 3.0) + np.cos(xy[:, 1] / 2.5)

    angle = np.clip(RNG.normal(68, 14, n), 15, 90)
    height = np.clip(RNG.normal(10, 7, n), 1, 60)
    rain = np.abs(RNG.normal(110, 45, size=(n, 3)))

    cats = {}
    for name, k in BLOCKS.items():
        p = RNG.dirichlet(np.ones(k) * 3.0)
        cats[name] = RNG.choice(k, size=n, p=p)

    c = COEF[z]
    score = (c['angle'] * (angle - 68) / 14
             + c['height'] * (height - 10) / 7
             + c['lith'] * (cats['lith'] / (BLOCKS['lith'] - 1) - 0.5)
             + 0.35 * field
             + RNG.normal(0, 1.0, n))

    order = np.argsort(score)
    counts = np.round(np.array(PRIOR[z]) * n).astype(int)
    counts[-1] = n - counts[:-1].sum()
    lab = np.empty(n, dtype=int)
    start = 0
    for cls, c_ in zip(LABELS, counts):
        lab[order[start:start + c_]] = cls
        start += c_

    for i in range(n):
        r = {'x': round(xy[i, 0], 2), 'y': round(xy[i, 1], 2), 'zone': z,
             'slope_angle': round(angle[i], 1), 'slope_height': round(height[i], 1),
             'rain_1d': round(rain[i, 0], 1), 'rain_3d': round(rain[i, 1], 1),
             'rain_7d': round(rain[i, 2], 1), 'label': int(lab[i])}
        for name, k in BLOCKS.items():
            for j in range(k):
                r[f'{name}_{j}'] = int(cats[name][i] == j)
        rows.append(r)

df = pd.DataFrame(rows)
out = Path(__file__).with_name('features.csv')
df.to_csv(out, index=False)
print(f'[OK] {out}  shape={df.shape}')
print(df.groupby('zone')['label'].value_counts(normalize=True).round(3).to_string())
