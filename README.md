# slope-spatial-cv

Code and derived results for the manuscript *Survey-unit boundaries, rather than
geographic distance, bound the spatial generalisation of data-driven
slope-stability models*.

The analysis asks a single question: when a slope-stability model trained in one
survey unit is applied to another, does it fail because the **features** are
unfamiliar (covariate shift), or because the **feature–label relationship** has
changed (concept shift)? Three tiers of diagnostics separate the two.

## Repository layout

```
src/            analysis code (Python 3.13)
 01_all_experiments.py      all spatial statistics and cross-validation runs
 03_*.py                    mechanism tests (pairing, association, controls)
 04_*.py                    label-prior control, range check, lithology-matched CV
 02_all_figures.py          renders every figure
 figures/                   one module per figure
results/         JSON output of a full run (numbers quoted in the paper)
data/synthetic/  synthetic dataset for a code smoke test
docs/            method notes
```

## Install

```bash
python -m venv .venv && .venv\Scripts\activate
pip install -r requirements.txt
```

## Run

```bash
python src/01_all_experiments.py     # writes results/*.json
python src/02_all_figures.py         # writes figures
```

`results/14_统一口径_部分1.json` is committed, so every number in the paper can be
checked without running anything.

## Data

The field survey data used in the paper were provided by a third party under a
commercial confidentiality agreement and cannot be released. `data/synthetic/`
contains a **statistically generated** dataset with the same column structure,
produced only so that the code can be executed end to end. It is **not** a
perturbed copy of the real data and **cannot** be used to reproduce the results.

Regenerate it with:

```bash
python data/synthetic/make_synthetic.py    # writes data/synthetic/features.csv
```

Every value in that file is drawn from the explicit generative model in the
script (fixed seed 2026). No value is derived from the original survey data.

## Citation

```
Cheng X, Zhang Q (2026) Survey-unit boundaries, rather than geographic distance,
bound the spatial generalisation of data-driven slope-stability models.
Bulletin of Engineering Geology and the Environment (submitted)
```

## Licence

MIT
