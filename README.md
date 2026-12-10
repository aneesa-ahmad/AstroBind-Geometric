<p align="center">
  <img src="docs/astrobind_logo.png" alt="AstroBind logo" width="480">
</p>

# AstroBind-Geometric

This repository contains the code, trained model and data for Ahmad & Walsh (2026), which tests
how far the geometry of a binding site determines how strongly a molecule binds to interstellar
water ice. Under cross-validation, the model predicts the DFT binding energies of 1308 binding
sites with R² = 0.89 and a mean absolute error of 329 K. One script reproduces every results
figure and table in the paper.

## The paper

This repository accompanies:

> Ahmad, A. and Walsh, C., *AstroBind: Machine learning prediction of binding energy
> distributions on interstellar water ice from geometric surface descriptors*, in revision at
> The Astrophysical Journal, arXiv:2608.22069.

The results in this release match the revised manuscript and supersede those in arXiv v1.

## Installation

```
conda env create -f environment.yml
conda activate astrobind-geometric
```

or, in an existing Python 3.9 environment:

```
pip install -r requirements.txt
```

Both environments pin jupyter, so the notebooks run in either.

## Reproducing the paper

```
python3 scripts/run_all.py
```

This assigns every structure to its held-out set, builds the target, runs the cross-validation
and reduced-input tests, writes the figures and tables, assembles the data files and simulates
the desorption spectra.

Run time: about 4 minutes on a laptop.

Figure 1 of the paper is a workflow diagram, drawn by hand rather than produced by this code.

- Figures 2 to 7 and Tables 2 to 8 come from `scripts/04_figures_and_tables.py`, which
  writes Tables 4, 5, 7 and 8 from the results of `scripts/03_evaluate.py`.
- Figure 8 comes from `scripts/07_tpd.py`.
- Table 1 and the numbers quoted in the text come from `scripts/06_manuscript_numbers.py`.

`scripts/verify_deposit.py` is a check rather than a step of the pipeline: it rebuilds all 1,308
model inputs and the target from the deposited data and the published structures and compares
them with what the pipeline builds.

## Notebooks

Three notebooks, each executed and saved as HTML in `notebooks/html/` so they can be read
without running anything:

| notebook | what it shows | executed |
|---|---|---|
| `notebooks/01_groups_and_target.ipynb` | how each structure is assigned to its held-out set, and how the target is built | [HTML](notebooks/html/01_groups_and_target.html) |
| `notebooks/02_model_results.ipynb` | Figures 2 to 8 and Tables 1 to 8, with the headline performance | [HTML](notebooks/html/02_model_results.html) |
| `notebooks/03_tpd.ipynb` | the simulated desorption spectra of Appendix B | [HTML](notebooks/html/03_tpd.html) |

Run `python3 scripts/run_all.py` before running any of them; they read what the pipeline
writes. The HTML was produced from a clean clone in the environment of `environment.yml`
with `jupyter nbconvert --execute --to html`.

## Layout

```
data/                 structures, per-functional energies, zero-point corrections, input definitions
deposit/              the data files released alongside this code, CC BY 4.0
figures/              the seven figures the code draws, named figure_2 to figure_8
notebooks/            three notebooks: the held-out sets and target, the results, and the
                      desorption spectra; executed copies in notebooks/html/
results/              result tables and the trained model
scripts/              the pipeline, in order, with run_all.py as the entry point
src/astrobind/        the package: geometry, groups, target, descriptors, models, evaluation, figures, desorption
```

## Reproducibility

Every model is seeded, so a run from a clean clone in the `environment.yml` environment
reproduces every figure and table byte for byte. In a pip environment the comparison of
machine-learning methods can differ in the third decimal place of R², because the two
environments link different linear-algebra libraries, and the paper reports the conda values.

## Data

The binding energies derive from the dataset of Ahmad et al. (2026), ApJ, 1006, 225, which covers
15 ASW12 clusters. The 894 geometries in that dataset record (doi:10.5281/zenodo.20764134, CC BY
4.0) and the 535 in the data record for this work (doi:10.5281/zenodo.24284769) together cover
all 1,429 structures, and the repository uses both. The binding energies here agree with those
in the dataset record to the precision given there.

`deposit/README.md` describes every deposited file, its columns and its units.

## Citing

Please cite the paper, the software and both datasets:

- Ahmad, A. and Walsh, C. (2026), arXiv:2608.22069
- Ahmad, A. and Walsh, C. (2026), *AstroBind-Geometric*, version 1.0.0, Zenodo
- Ahmad, A. and Walsh, C. (2026), *Dataset for "AstroBind: Machine learning prediction of
  binding energy distributions on interstellar water ice from geometric surface descriptors"*,
  doi:10.5281/zenodo.24284769
- Ahmad, A., Walsh, C., Vogt-Geisse, S., Silva Vera, G. and Sainsbury-Martinez, F. (2026),
  *Binding energy distributions and associated optimised structures for binding of
  methanol-related species to water ice clusters*, doi:10.5281/zenodo.20764134

Machine-readable metadata is in `CITATION.cff`.

## Licences

The code is released under the BSD 3-Clause licence (`LICENSE`). The data in `data/` and
`deposit/` are under Creative Commons Attribution 4.0 (`deposit/LICENSE`); the structures from
the dataset of Ahmad et al. (2026) keep that record's CC BY 4.0 licence.
