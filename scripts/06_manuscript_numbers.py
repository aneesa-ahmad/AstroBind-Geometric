"""Numbers quoted in the text, grouped by manuscript section.

Writes results/manuscript_numbers.json and results/tables/table_1_summary.tex.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from astrobind.dataset import features, load_dataset
from astrobind.evaluation import (
    TARGET,
    leave_one_group_out,
    metrics,
    per_species,
    radical_withholding,
)
from astrobind.figures import DISPLAY_ORDER, SPECIES_LATEX, kelvin

RESULTS = ROOT / "results"
SHUFFLES = 10


def table_1_latex(summary):
    """Table 1 in the format and row order of the manuscript."""
    lines = [
        r"\renewcommand{\arraystretch}{1.25}",
        r"\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l c cc cc cc c@{}}",
        r"\toprule",
        (
            r" & & \multicolumn{2}{c}{DFT (K)} & \multicolumn{2}{c}{ML (K)}"
            r" & \multicolumn{2}{c}{Cross-validated} & Withheld \\"
        ),
        r"\cmidrule(lr){3-4}",
        r"\cmidrule(lr){5-6}",
        r"\cmidrule(lr){7-8}",
        r"\cmidrule(l){9-9}",
        r"Species & $N$ & $\mu$ & $\sigma$ & $\mu$ & $\sigma$ & $R^{2}$ & MAE (K) & MAE (K) \\",
        r"\midrule",
    ]
    for species, row in summary.iterrows():
        withheld = (
            f"{row.withheld_MAE_K:.0f}" if np.isfinite(row.withheld_MAE_K) else r"\dots"
        )
        lines.append(
            f"{SPECIES_LATEX[species]:<12} & {int(row.n)} & {row.DFT_mean_K:.0f} & {row.DFT_sd_K:.0f}"
            f" & {row.ML_mean_K:.0f} & {row.ML_sd_K:.0f} & {row.R2:.2f} & {row.MAE_K:.0f}"
            f" & {withheld} \\\\"
        )
    lines += [r"\bottomrule", r"\end{tabular*}"]
    return "\n".join(lines)


def main():
    table, _ = load_dataset(ROOT)
    columns = features(table)
    loco = leave_one_group_out(table, columns)
    species_table = per_species(loco)
    radicals, _ = radical_withholding(table, columns)
    withheld = per_species(radicals.assign(is_radical=True))

    actual = kelvin(loco[TARGET].values)
    predicted = kelvin(loco.predicted_kcal.values)

    rows = []
    for species in species_table.index:
        part = loco[loco.species == species]
        rows.append(
            {
                "species": species,
                "n": len(part),
                "DFT_mean_K": float(kelvin(part[TARGET]).mean()),
                "DFT_sd_K": float(kelvin(part[TARGET]).std(ddof=1)),
                "ML_mean_K": float(kelvin(part.predicted_kcal).mean()),
                "ML_sd_K": float(kelvin(part.predicted_kcal).std(ddof=1)),
                "R2": species_table.loc[species, "R2"],
                "MAE_K": species_table.loc[species, "MAE_K"],
                "withheld_MAE_K": withheld.MAE_K.get(species, np.nan),
            }
        )
    # The rows follow the order of the table in the paper, which is the order the
    # figures use, not the order of any column.
    summary = pd.DataFrame(rows).set_index("species").loc[DISPLAY_ORDER]
    (RESULTS / "tables" / "table_1_summary.tex").write_text(table_1_latex(summary))
    summary.round(3).to_csv(RESULTS / "tables" / "table_1_summary.csv")

    # Section 3.1, calibration and error across the binding-energy range
    slope = np.polyfit(actual, predicted, 1)[0]
    quartiles = pd.qcut(actual, 4, labels=["weakest", "second", "third", "strongest"])
    quartile_mae = {
        str(q): float(np.abs(actual[quartiles == q] - predicted[quartiles == q]).mean())
        for q in quartiles.categories
    }
    edges = np.percentile(actual, [25, 75])

    # Section 3.2, gain shares and SHAP by binding strength
    gain = pd.read_csv(RESULTS / "gain_importance.csv", index_col=0).gain_per_cent
    identity_share = float(
        gain[[c for c in gain.index if c.startswith("adsorbate_")]].sum()
    )
    shap_values = np.load(RESULTS / "shap_values_K.npy")
    strong = actual > edges[1]
    weak = actual < edges[0]
    regime = {}
    for name in ("min_hbond_distance", "n_hbonds_total", "min_ads_surf_distance"):
        index = columns.index(name)
        weak_value = float(np.abs(shap_values[weak, index]).mean())
        strong_value = float(np.abs(shap_values[strong, index]).mean())
        regime[name] = {
            "weak_K": weak_value,
            "strong_K": strong_value,
            "ratio": strong_value / weak_value if weak_value else np.nan,
        }

    # Section 3.3, shuffled labels
    shuffled = []
    for seed in range(SHUFFLES):
        rng = np.random.RandomState(seed)
        permuted = table.copy()
        permuted[TARGET] = rng.permutation(permuted[TARGET].values)
        predictions = leave_one_group_out(permuted, columns)
        shuffled.append(metrics(predictions[TARGET], predictions.predicted_kcal)["R2"])

    numbers = {
        "3.1 per-species accuracy": {
            "pooled": metrics(loco[TARGET], loco.predicted_kcal),
            "calibration_slope": float(slope),
            "sd_ratio_predicted_over_actual": float(
                predicted.std(ddof=1) / actual.std(ddof=1)
            ),
            "quartile_MAE_K": quartile_mae,
            "quartile_edges_K": {"25th": float(edges[0]), "75th": float(edges[1])},
            "learning_curve": pd.read_csv(RESULTS / "learning_curve.csv").to_dict(
                "records"
            ),
        },
        "3.2 feature importance": {
            "top_inputs_by_gain_per_cent": gain.head(5).round(2).to_dict(),
            "identity_share_of_gain_per_cent": identity_share,
            "mean_abs_shap_by_binding_strength_K": regime,
        },
        "3.3 radical transferability": {
            "pooled_withheld": metrics(radicals[TARGET], radicals.predicted_kcal),
            "per_species_withheld_MAE_K": withheld.MAE_K.round(1).to_dict(),
            "shuffled_label_R2": {
                "mean": float(np.mean(shuffled)),
                "min": float(np.min(shuffled)),
                "max": float(np.max(shuffled)),
                "n_shuffles": SHUFFLES,
            },
        },
    }
    (RESULTS / "manuscript_numbers.json").write_text(json.dumps(numbers, indent=2))
    print(json.dumps(numbers, indent=2))


if __name__ == "__main__":
    main()
