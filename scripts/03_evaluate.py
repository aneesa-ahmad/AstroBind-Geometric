"""Evaluate the model by leave-one-group-out cross-validation.

Writes the result tables used by the figures and tables of the paper.
"""

import sys
from pathlib import Path

import pandas as pd
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from astrobind.dataset import (
    ATOM_COUNT_DESCRIPTORS,
    HBOND_DESCRIPTORS,
    features,
    load_dataset,
)
from astrobind.evaluation import (
    TARGET,
    bootstrap_uncertainty,
    learning_curve,
    leave_one_group_out,
    metrics,
    per_group,
    per_species,
    radical_withholding,
)
from astrobind.models import comparison_models

RESULTS = ROOT / "results"


def show(name, values):
    print(
        f"  {name:<44} R2 {values['R2']:.4f}  RMSE {values['RMSE_K']:6.1f} K  "
        f"MAE {values['MAE_K']:6.1f} K  n {values['n']}"
    )


def main():
    table, _, exclusions = load_dataset(ROOT, report=True)
    columns = features(table)
    RESULTS.mkdir(exist_ok=True)
    exclusions.to_csv(RESULTS / "exclusions.csv", index=False)

    print("structures retained at each step")
    print(exclusions.to_string(index=False))
    print(f"\ninputs {len(columns)}, groups {table.group.nunique()}")
    print(table.groupby("group").size().rename("structures").to_frame().T.to_string())

    print("\n=== leave one group out, full model ===")
    loco = leave_one_group_out(table, columns)
    loco.to_csv(RESULTS / "loco_predictions.csv", index=False)
    show("pooled", metrics(loco[TARGET], loco.predicted_kcal))
    species_table = per_species(loco)
    group_table = per_group(loco)
    species_table.to_csv(RESULTS / "loco_per_species.csv")
    group_table.to_csv(RESULTS / "loco_per_group.csv")
    print(species_table.round(3).to_string())
    print(group_table.round(3).to_string())

    print("\n=== model comparison, same cross-validation ===")
    rows = []
    for name, model in comparison_models().items():
        predictions = leave_one_group_out(table, columns, lambda m=model: m)
        row = metrics(predictions[TARGET], predictions.predicted_kcal)
        row["model"] = name
        rows.append(row)
        show(name, row)
    comparison = (
        pd.DataFrame(rows).set_index("model").sort_values("R2", ascending=False)
    )
    comparison.to_csv(RESULTS / "model_comparison.csv")

    print("\n=== ablations ===")
    variants = {
        "a species identity only": features(table, include_descriptors=False),
        "b geometry only": features(table, include_identity=False),
        "c full model": columns,
        "d full model without H-bond descriptors": features(
            table, drop=HBOND_DESCRIPTORS
        ),
        "e geometry only without atom counts": features(
            table, include_identity=False, drop=ATOM_COUNT_DESCRIPTORS
        ),
    }
    rows, per_variant = [], {}
    for name, cols in variants.items():
        predictions = leave_one_group_out(table, cols)
        row = metrics(predictions[TARGET], predictions.predicted_kcal)
        row["variant"] = name
        row["n_inputs"] = len(cols)
        rows.append(row)
        show(name, row)
        per_variant[name] = per_species(predictions)[["R2", "MAE_K"]]
    pd.DataFrame(rows).set_index("variant").to_csv(RESULTS / "ablation.csv")
    combined = pd.concat(per_variant, axis=1)
    combined.to_csv(RESULTS / "ablation_per_species.csv")
    print("\nper species R2 by variant")
    print(combined.xs("R2", axis=1, level=1).round(3).to_string())

    print("\n=== radicals withheld, fold by fold ===")
    radicals, all_zero = radical_withholding(table, columns)
    radicals.to_csv(RESULTS / "radical_withholding.csv", index=False)
    show("pooled", metrics(radicals[TARGET], radicals.predicted_kcal))
    print(f"  radical identity inputs are all zero in training: {all_zero}")
    print(per_species(radicals.assign(is_radical=True)).round(3).to_string())

    print("\n=== bootstrap within each fold ===")
    boot = bootstrap_uncertainty(table, columns)
    boot.to_csv(RESULTS / "bootstrap_uncertainty.csv", index=False)
    rho, _ = spearmanr(boot.ensemble_sd_K, boot.abs_error_K)
    print(
        f"  mean predicted uncertainty {boot.ensemble_sd_K.mean():.0f} K, Spearman rho {rho:.3f}"
    )

    print("\n=== learning curve ===")
    curve = learning_curve(table, columns, sizes=[4, 6, 8, 10, 12, 14])
    curve.to_csv(RESULTS / "learning_curve.csv", index=False)
    print(curve.round(3).to_string(index=False))

    print("\n=== sensitivity: grouping at the stricter 0.6 A cut-off ===")
    strict = pd.read_csv(RESULTS / "group_assignment_strict.csv")[
        ["structure_id", "group"]
    ]
    alternative = table.drop(columns=["group"]).merge(strict, on="structure_id")
    predictions = leave_one_group_out(alternative, columns)
    show(
        f"{alternative.group.nunique()} groups",
        metrics(predictions[TARGET], predictions.predicted_kcal),
    )


if __name__ == "__main__":
    main()
