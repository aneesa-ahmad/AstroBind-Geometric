"""Simulated temperature-programmed desorption of CH3OH (Appendix B).

Produces figures/figure_8_tpd.png, a copy in overleaf_figures/ under the name the
manuscript uses, and results/tpd_ch3oh.json.
"""

import json
import shutil
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from astrobind import figures as fig
from astrobind import tpd
from astrobind.dataset import features, load_dataset
from astrobind.evaluation import TARGET, leave_one_group_out

KCAL_TO_KJ = 4.184
SPECIES = "ch3oh"
FIGURE = ROOT / "figures" / "figure_8_tpd.png"
MANUSCRIPT_NAME = "nb08_tpd_ch3oh_tst_comparison.png"


def main():
    fig.apply_style()
    table, _ = load_dataset(ROOT)
    columns = features(table)
    predictions = leave_one_group_out(table, columns)
    part = predictions[predictions.species == SPECIES]

    dft_kJ = part[TARGET].abs().values * KCAL_TO_KJ
    ml_kJ = part.predicted_kcal.abs().values * KCAL_TO_KJ

    curves, peaks = {}, {}
    for title, nu, key in (
        (r"$\nu$ = 10$^{12}$ s$^{-1}$ (Redhead)", tpd.NU_REDHEAD, "redhead"),
        (r"$\nu_{\mathrm{TST}}$ = 3.04 $\times$ 10$^{16}$ s$^{-1}$", tpd.NU_TST, "tst"),
    ):
        temperature, dft_rate = tpd.simulate(dft_kJ, nu=nu)
        _, ml_rate = tpd.simulate(ml_kJ, nu=nu)
        dft_peak = tpd.peak_temperature(temperature, dft_rate)
        ml_peak = tpd.peak_temperature(temperature, ml_rate)
        curves[title] = (temperature, dft_rate, ml_rate, dft_peak, ml_peak)
        peaks[key] = {
            "DFT_peak_K": dft_peak,
            "ML_peak_K": ml_peak,
            "difference_K": ml_peak - dft_peak,
        }

    fig.figure_tpd(curves, FIGURE)
    shutil.copy2(FIGURE, ROOT / "overleaf_figures" / MANUSCRIPT_NAME)

    sites_per_species_group = (
        table.groupby(["species", "group"])
        .size()
        .describe(percentiles=[0.25, 0.5, 0.75])
        .round(1)
        .to_dict()
    )
    summary = {
        "species": SPECIES,
        "sites": len(part),
        "sites_below_threshold": {
            "DFT": tpd.excluded_sites(dft_kJ),
            "ML": tpd.excluded_sites(ml_kJ),
            "threshold_kJ_per_mol": tpd.MIN_BINDING_ENERGY_KJ,
            "threshold_K": round(tpd.MIN_BINDING_ENERGY_KJ * tpd.KJ_TO_K, 2),
        },
        "peak_temperatures": peaks,
        "sites_per_species_per_group": sites_per_species_group,
    }
    (ROOT / "results" / "tpd_ch3oh.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
