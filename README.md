<p align="center">
  <img src="docs/astrobind_logo.png" alt="AstroBind logo" width="480">
</p>

# AstroBind-Geometric

This repository holds the code for a machine-learning model that tests how far the geometry of
a binding site alone determines how strongly a molecule binds to interstellar water ice. The
geometries the model reads come from density functional theory.

A gradient-boosted regression model is trained on 1,308 adsorbate-cluster structures using 41
inputs: 27 geometric descriptors, one binary indicator and 13 species-identity columns. Every
result comes from leave-one-cluster-out (LOCO) cross-validation, in which clusters of
near-identical ice geometry are held out together, giving a pooled coefficient of determination
of 0.890 and a mean absolute error of 329 K.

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

This assigns every structure to its cross-validation held-out set, builds the target, runs the
cross-validation and ablations, writes the figures and tables, assembles the data files, and
simulates the desorption spectra. It takes about four minutes on a laptop, most of it in
the cross-validation of `03_evaluate.py`.

## Notebooks

Four notebooks, each executed and saved as HTML in `notebooks/html/` so they can be read
without running anything:

| notebook | what it shows | executed |
|---|---|---|
| `notebooks/01_groups_and_target.ipynb` | how each structure is assigned to its held-out set, and how the target is built | [HTML](notebooks/html/01_groups_and_target.html) |
| `notebooks/02_model_results.ipynb` | Figures 2 to 8 and Tables 1 to 8, with the headline performance | [HTML](notebooks/html/02_model_results.html) |
| `notebooks/03_tpd.ipynb` | the simulated desorption spectra of Appendix B | [HTML](notebooks/html/03_tpd.html) |
| `notebooks/structure_gallery.ipynb` | six methanol binding sites rendered from the DFT geometries | [HTML](notebooks/html/structure_gallery.html) |

Run `python3 scripts/run_all.py` before running any of them; they read what the pipeline
writes. The HTML was produced from a clean clone in the environment of `environment.yml`
with `jupyter nbconvert --execute --to html`.

## Layout

```
data/                 structures, per-functional energies, zero-point corrections, input definitions
deposit/              the data files released alongside this code, CC BY 4.0
figures/              the seven figures the code draws, named figure_2 to figure_8
notebooks/            four notebooks: the held-out sets and target, the results, the desorption
                      spectra, and the structure gallery; executed copies in notebooks/html/
overleaf_figures/     the same figures under the file names the manuscript uses
results/              result tables and the trained model
scripts/              the pipeline, in order, with run_all.py as the entry point
src/astrobind/        the package: geometry, groups, target, descriptors, models, evaluation, figures, desorption
```

## What produces what

Figure 1 of the paper is a workflow diagram, drawn by hand rather than produced by this
code. The appendix figures and tables are described by appendix and content, because
their numbers depend on the typesetting of the final version.

| figure | produced by |
|---|---|
| Figure 2, cross-validated predictions against DFT | `scripts/04_figures_and_tables.py` |
| Figure 3, per-species accuracy and radical withholding | `scripts/04_figures_and_tables.py` |
| Figure 4, predicted and DFT binding-energy distributions | `scripts/04_figures_and_tables.py` |
| Figure 5, SHAP summary | `scripts/04_figures_and_tables.py` |
| Appendix A, gain importance | `scripts/04_figures_and_tables.py` |
| Appendix A, input correlation matrix | `scripts/04_figures_and_tables.py` |
| Appendix B, simulated desorption spectra | `scripts/07_tpd.py` |

| table | produced by |
|---|---|
| Table 1, summary statistics and performance | `scripts/06_manuscript_numbers.py` |
| Appendix A, input definitions | `scripts/04_figures_and_tables.py`, from `data/input_definitions.csv` |
| Appendix A, hyperparameter sensitivity | `scripts/04_figures_and_tables.py` |
| Appendix A, comparison with other machine-learning methods | `scripts/04_figures_and_tables.py`, from the results of `scripts/03_evaluate.py` |
| Appendix A, reduced-input tests | `scripts/04_figures_and_tables.py`, from the results of `scripts/03_evaluate.py` |
| Appendix A, cross-validation by held-out set | `scripts/04_figures_and_tables.py`, from the results of `scripts/03_evaluate.py` |
| Appendix A, training-set size | `scripts/04_figures_and_tables.py`, from the results of `scripts/03_evaluate.py` |
| Appendix A, uncertainty calibration | `scripts/04_figures_and_tables.py`, from the results of `scripts/03_evaluate.py` |

| other output | produced by |
|---|---|
| descriptors regenerated from the structures | `scripts/00_regenerate_descriptors.py` |
| held-out set assignment | `scripts/01_assign_groups.py` |
| target construction | `scripts/02_build_target.py` |
| numbers quoted in the text | `scripts/06_manuscript_numbers.py` |

`scripts/verify_deposit.py` is a check rather than a step of the pipeline: it rebuilds all 1,308
model inputs and the target from the deposited data and the published structures and compares
them with what the pipeline builds.

## Reproducibility

Every model is seeded, and a run from a clean clone reproduces every table, figure
and data file byte for byte when the environment is the same. Between the two pinned
environments (the conda environment in `environment.yml` and the pip environment in
`requirements.txt`) every cross-validated prediction of the model is identical, and so
is every number in the abstract, in Table 1 and in the appendix tables of input
definitions, hyperparameter sensitivity, cross-validation by held-out set, training-set
size and uncertainty calibration. Other library versions are not pinned, and can give
slightly different predictions.

The comparison with other machine-learning methods (Appendix A) is the exception.
Between a conda environment, which links MKL, and a pip environment, which links
OpenBLAS, the linear regression moves from an R2 of 0.870 and a mean absolute error of
381 K to 0.871 and 376 K, and the random forest and gradient boosting rows move in the
third decimal place of R2.
The baselines are fitted with the thirteen collinear species columns, so the
least-squares problem behind the linear model is rank deficient and its solution
depends on the library. The values reported in the paper are those of the conda
environment in `environment.yml`.

## Cross-validation

Cross-validation holds out one cluster at a time, and clusters of near-identical ice geometry are
held out together, giving 14 held-out sets. Each structure is assigned to its set by aligning
its twelve water oxygens with reference cluster geometries; the cluster label from the file name is kept as
`file_label`.

## Data

The binding energies derive from the dataset of Ahmad et al. (2026), ApJ, 1006, 225, which covers
15 ASW12 clusters. The 894 geometries in that dataset record (doi:10.5281/zenodo.20764134, CC BY
4.0) and the 535 in the data record for this work (doi:10.5281/zenodo.24284769) together cover
all 1,429 structures, and the repository reproduces from both together rather than from either
alone. The binding energies here agree with those in the dataset record to the precision given
there.

`deposit/README.md` describes every deposited file, its columns and its units.

## Citing

Please cite the paper, the software and the data:

- Ahmad, A. and Walsh, C. (2026), arXiv:2608.22069
- Ahmad, A. and Walsh, C. (2026), *AstroBind-Geometric*, version 1.0.0, Zenodo
- Ahmad, A. and Walsh, C. (2026), *Dataset for "AstroBind: Machine learning prediction of
  binding energy distributions on interstellar water ice from geometric surface descriptors"*,
  version 1.0.0, doi:10.5281/zenodo.24284769

Machine-readable metadata is in `CITATION.cff`.

## Licences

The code is released under the BSD 3-Clause licence (`LICENSE`). Everything in `deposit/`, the
data released with this work, is under Creative Commons Attribution 4.0 (`deposit/LICENSE`).
