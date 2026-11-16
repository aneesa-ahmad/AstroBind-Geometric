"""Regenerate the 27 geometric descriptors from the XYZ structures.

Compares the result column by column against data/descriptors_stored.csv and
writes results/descriptor_regeneration.csv.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from astrobind.dataset import DESCRIPTORS
from astrobind.descriptors import build_descriptor_table


def main():
    fresh = build_descriptor_table(ROOT / "data" / "structures").set_index("name")
    fresh.to_csv(ROOT / "results" / "descriptors_from_xyz.csv")
    stored = pd.read_csv(ROOT / "data" / "descriptors_stored.csv").set_index("name")
    common = fresh.index.intersection(stored.index)
    print(
        f"regenerated {len(fresh)} structures, stored {len(stored)}, compared {len(common)}"
    )

    rows = []
    for column in DESCRIPTORS:
        a = fresh.loc[common, column].astype(float)
        b = stored.loc[common, column].astype(float)
        both_nan = a.isna() & b.isna()
        difference = (a - b).abs()
        rows.append(
            {
                "descriptor": column,
                "max_abs_difference": float(difference.max(skipna=True)),
                "n_differing_above_1e-6": int((difference > 1e-6).sum()),
                "n_nan_stored": int(b.isna().sum()),
                "n_nan_regenerated": int(a.isna().sum()),
                "n_nan_both": int(both_nan.sum()),
            }
        )
    report = pd.DataFrame(rows).set_index("descriptor")
    report.to_csv(ROOT / "results" / "descriptor_regeneration.csv")
    print(report.to_string())
    worst = report.max_abs_difference.max()
    print(f"\nlargest difference across all descriptors: {worst:.3e}")
    # Coordinates in the deposited XYZ files carry six decimal places, so distances
    # agree to about 1e-6 Angstrom and angles, which amplify coordinate noise, to
    # about 1e-4 degrees. Recomputed from full-precision coordinates the agreement
    # is at machine precision, 6e-14 degrees on the worst angle.
    tolerance = {"avg_hbond_angle": 1e-3}
    exceeded = [
        d
        for d, row in report.iterrows()
        if row.max_abs_difference > tolerance.get(d, 1e-5)
    ]
    print(
        "identical to the precision of the deposited coordinates"
        if not exceeded
        else f"DIFFERENCES FOUND in {exceeded}: resolve before using the regenerated values"
    )


if __name__ == "__main__":
    main()
