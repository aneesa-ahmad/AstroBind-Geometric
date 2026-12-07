"""Regenerate the results figures and tables of the paper.

Figures 2 to 7 are written to figures/ and copied to overleaf_figures/ under the
file names the manuscript uses. Tables 2 to 8 are written to results/tables/.
Every result comes from leave-one-group-out cross-validation. Figure 1 of the
paper is the workflow schematic, which this code does not draw. Figure 8, the
desorption simulation of Appendix B, is produced by scripts/07_tpd.py, and
Table 1 by scripts/06_manuscript_numbers.py.
"""

import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from astrobind import figures as fig
from astrobind.dataset import features, load_dataset
from astrobind.evaluation import (
    K_PER_KCAL,
    TARGET,
    leave_one_group_out,
    metrics,
    per_group,
    per_species,
    radical_withholding,
)
from astrobind.models import XGB_PARAMS, xgboost
from astrobind.targets import RADICALS

FIGURES = ROOT / "figures"
OVERLEAF = ROOT / "overleaf_figures"
TABLES = ROOT / "results" / "tables"

# The file names the manuscript already uses.
MANUSCRIPT_NAMES = {
    "figure_2_cross_validated_scatter.png": "nb09_loco_cv_scatter_by_adsorbate.png",
    "figure_3_per_species_and_withholding.png": "fig4_loco_and_withholding.png",
    "figure_4_distributions.png": "nb05_be_distributions_test.png",
    "figure_5_shap.png": "nb11_shap_beeswarm_global.png",
    "figure_6_importance.png": "nb04_feature_importance_all.png",
    "figure_7_correlation.png": "nb10_correlation_heatmap.png",
}

# Constant for every structure: the ice model is twelve water molecules throughout.
CONSTANT_INPUTS = ["n_atoms_surface"]

# Table 5 of the manuscript, in its wording and its order. The keys are the
# variant names of results/ablation.csv, which 03_evaluate.py writes.
REDUCED_INPUT_LABELS = {
    "a species identity only": "Species identity only",
    "b geometry only": "All except species identity",
    "e geometry only without atom counts": "All except species identity and atom counts",
    "d full model without H-bond descriptors": "All except H-bond descriptors",
    "c full model": "All inputs (full model)",
}


def save_table(frame, number, name):
    TABLES.mkdir(parents=True, exist_ok=True)
    frame.to_csv(TABLES / f"table_{number}_{name}.csv")
    (TABLES / f"table_{number}_{name}.tex").write_text(
        frame.to_latex(float_format="%.3f")
    )


def hyperparameter_sensitivity(table, columns):
    grid = {
        "max_depth": [3, 5, 7],
        "n_estimators": [50, 100, 200],
        "learning_rate": [0.05, 0.1, 0.2],
        "min_child_weight": [1, 3, 5],
    }
    rows = []
    for name, values in grid.items():
        for value in values:
            params = dict(XGB_PARAMS)
            params[name] = value
            predictions = leave_one_group_out(
                table, columns, lambda p=params: XGBRegressor(**p)
            )
            row = metrics(predictions[TARGET], predictions.predicted_kcal)
            row.update(
                {
                    "parameter": name,
                    "value": value,
                    "baseline": value == XGB_PARAMS[name],
                }
            )
            rows.append(row)
    return pd.DataFrame(rows).set_index(["parameter", "value"])


def main():
    fig.apply_style()
    for folder in (FIGURES, OVERLEAF, TABLES):
        folder.mkdir(parents=True, exist_ok=True)
    # Only the figures this script regenerates are cleared; Figure 8 is produced
    # by 07_tpd.py and must survive a rerun of this one.
    for name in MANUSCRIPT_NAMES:
        (FIGURES / name).unlink(missing_ok=True)

    table, _, exclusions = load_dataset(ROOT, report=True)
    columns = features(table)
    labels, categories = fig.input_labels(ROOT / "data" / "input_definitions.csv")

    loco = leave_one_group_out(table, columns)
    species_table = per_species(loco)
    group_table = per_group(loco)
    radicals, all_zero = radical_withholding(table, columns)
    withheld = per_species(radicals.assign(is_radical=True))

    pooled = metrics(loco[TARGET], loco.predicted_kcal)
    fig.figure_cross_validated_scatter(
        loco,
        FIGURES / "figure_2_cross_validated_scatter.png",
        pooled["R2"],
        pooled["RMSE_K"],
        pooled["MAE_K"],
    )

    comparison = pd.DataFrame(
        {
            "MAE_K_full": species_table.loc[sorted(RADICALS), "MAE_K"],
            "MAE_K_withheld": withheld.MAE_K.reindex(sorted(RADICALS)),
        }
    )
    fig.figure_per_species_and_withholding(
        species_table, comparison, FIGURES / "figure_3_per_species_and_withholding.png"
    )
    fig.figure_distributions(loco, FIGURES / "figure_4_distributions.png")

    # SHAP. The model is fitted on a target that is negative for a bound
    # structure, so the sign is flipped on conversion to kelvin: a positive SHAP
    # value then means a higher binding energy.
    import shap

    scaler = StandardScaler()
    scaled = pd.DataFrame(scaler.fit_transform(table[columns]), columns=columns)
    model = xgboost().fit(scaled, table[TARGET])
    shap_values = shap.TreeExplainer(model).shap_values(scaled) * -K_PER_KCAL
    geometric = [
        c
        for c in columns
        if not c.startswith("adsorbate_") and not c.endswith("_missing")
    ]
    keep = [columns.index(c) for c in geometric]
    fig.figure_shap(
        shap_values[:, keep], scaled[geometric], labels, FIGURES / "figure_5_shap.png"
    )

    gains = model.get_booster().get_score(importance_type="gain")
    total = sum(gains.values())
    importance = pd.Series({k: v / total for k, v in gains.items()}).sort_values(
        ascending=False
    )
    fig.figure_importance(
        importance, labels, categories, FIGURES / "figure_6_importance.png"
    )

    continuous = [
        c
        for c in columns
        if not c.startswith("adsorbate_") and c not in CONSTANT_INPUTS
    ]
    corr = fig.figure_correlation(
        table, continuous, labels, FIGURES / "figure_7_correlation.png"
    )

    for source, name in MANUSCRIPT_NAMES.items():
        shutil.copy2(FIGURES / source, OVERLEAF / name)

    mean_shap = pd.Series(np.abs(shap_values).mean(0), index=columns).sort_values(
        ascending=False
    )
    (importance * 100).to_csv(
        ROOT / "results" / "gain_importance.csv", header=["gain_per_cent"]
    )
    mean_shap.to_csv(
        ROOT / "results" / "mean_abs_shap_K.csv", header=["mean_abs_shap_K"]
    )
    corr.to_csv(ROOT / "results" / "input_correlations.csv")
    np.save(ROOT / "results" / "shap_values_K.npy", shap_values)
    model.save_model(str(ROOT / "results" / "xgboost_model.json"))

    # Table 1 is written by 06_manuscript_numbers.py, in the layout of the
    # manuscript. Both scripts once wrote it, so which run came last decided its
    # row order.
    definitions = pd.read_csv(ROOT / "data" / "input_definitions.csv").set_index(
        "column"
    )
    undefined = [name for name in columns if name not in definitions.index]
    if undefined:
        raise SystemExit(f"no definition for the model inputs {undefined}")
    # The table documents exactly the inputs the model is given, in the order the
    # model receives them, so it cannot drift from the feature list.
    save_table(definitions.loc[columns], 2, "input_definitions")
    save_table(
        hyperparameter_sensitivity(table, columns).round(4),
        3,
        "hyperparameter_sensitivity",
    )
    save_table(
        pd.read_csv(ROOT / "results" / "model_comparison.csv", index_col=0).round(4),
        4,
        "model_comparison",
    )
    ablation = pd.read_csv(ROOT / "results" / "ablation.csv", index_col=0)
    unknown = [v for v in REDUCED_INPUT_LABELS if v not in ablation.index]
    if unknown:
        raise SystemExit(f"results/ablation.csv has no row for {unknown}")
    save_table(
        ablation.loc[list(REDUCED_INPUT_LABELS)]
        .rename(index=REDUCED_INPUT_LABELS)
        .round(4),
        5,
        "reduced_input_tests",
    )
    save_table(group_table.round(3), 6, "cross_validation_by_group")
    save_table(
        pd.read_csv(ROOT / "results" / "learning_curve.csv")
        .set_index("n_groups")
        .round(3),
        7,
        "learning_curve",
    )

    boot = pd.read_csv(ROOT / "results" / "bootstrap_uncertainty.csv")
    edges = np.percentile(boot.ensemble_sd_K, np.linspace(0, 100, 6))
    edges[-1] += 1
    rows = []
    for i in range(5):
        mask = (boot.ensemble_sd_K >= edges[i]) & (boot.ensemble_sd_K < edges[i + 1])
        rows.append(
            {
                "quintile": i + 1,
                "n": int(mask.sum()),
                "mean_predicted_sd_K": boot.ensemble_sd_K[mask].mean(),
                "observed_RMSE_K": float(np.sqrt((boot.abs_error_K[mask] ** 2).mean())),
            }
        )
    save_table(
        pd.DataFrame(rows).set_index("quintile").round(2), 8, "uncertainty_calibration"
    )
    rho, _ = spearmanr(boot.ensemble_sd_K, boot.abs_error_K)

    summary = {
        "structures": len(table),
        "groups": int(table.group.nunique()),
        "inputs": len(columns),
        "exclusions": exclusions.set_index("step").structures.to_dict(),
        "cross_validated": pooled,
        "radicals_withheld": metrics(radicals[TARGET], radicals.predicted_kcal),
        "radical_identity_zero_in_training": all_zero,
        "top_gain_input": importance.index[0],
        "top_gain_per_cent": float(importance.iloc[0] * 100),
        "identity_share_of_gain_per_cent": float(
            importance[
                [c for c in importance.index if c.startswith("adsorbate_")]
            ].sum()
            * 100
        ),
        "mean_abs_shap_top": mean_shap.head(5).round(0).to_dict(),
        "bootstrap_mean_sd_K": float(boot.ensemble_sd_K.mean()),
        "bootstrap_spearman": float(rho),
    }
    (ROOT / "results" / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nfigures written to {FIGURES.name}/ and copied to {OVERLEAF.name}/")


if __name__ == "__main__":
    main()
