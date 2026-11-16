"""Check that the deposited data rebuild every model input.

Stands in for a reader who has only the two data records and this code. It
assembles all 1,429 geometries from the XYZ files in deposit/ and the XYZ files
of the published dataset record, recomputes all 27 geometric descriptors from
those coordinates rather than reading them from any table, rebuilds the 41 model
inputs and the target for the retained structures out of
deposit/binding_energies.csv alone, and compares the result with the table the
pipeline builds from the repository's own intermediate files. It writes nothing
except a temporary copy of the geometries.

Run from anywhere: python3 scripts/verify_deposit.py
"""

import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from astrobind.dataset import DESCRIPTORS, INDICATORS, SPECIES, load_dataset
from astrobind.descriptors import build_descriptor_table
from astrobind.targets import K_PER_KCAL

DEPOSIT = ROOT / "deposit"
# Angles amplify the rounding of the six decimal places the XYZ files carry.
TOLERANCE = {"avg_hbond_angle": 1e-3}

# The dataset record's binding energies and its geometry files are not the same
# set. These two have a binding energy there but no geometry file, and this one
# has a geometry file but no binding energy.
WITHOUT_PUBLISHED_GEOMETRY = {"h2o_w12_5_0002", "ch3oh_w12_16_0005"}
PUBLISHED_WITHOUT_BINDING_ENERGY = {"ch3oh_w12_19_0012"}


def published_geometries():
    """The structures whose geometry the dataset record holds."""
    energies = set(
        pd.read_csv(ROOT / "data" / "published_binding_energies.csv").structure_id
    )
    return (energies - WITHOUT_PUBLISHED_GEOMETRY) | PUBLISHED_WITHOUT_BINDING_ENERGY


def assemble_geometries(destination):
    """Copy the deposited and the published structures into one tree."""
    published = published_geometries()
    counts = {"deposit": 0, "dataset record": 0, "in both": 0}
    for path in sorted((DEPOSIT / "xyz_structures").glob("*/*.xyz")):
        target = destination / path.parent.name
        target.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target / path.name)
        counts["deposit"] += 1
    for path in sorted((ROOT / "data" / "structures").glob("*/*.xyz")):
        if path.stem not in published:
            continue
        target = destination / path.parent.name
        target.mkdir(parents=True, exist_ok=True)
        if (target / path.name).exists():
            counts["in both"] += 1
        shutil.copy2(path, target / path.name)
        counts["dataset record"] += 1
    return counts


def rebuild_inputs(descriptors, targets):
    """Build the model inputs and the target from the deposited tables only."""
    table = targets.merge(
        descriptors.rename(columns={"name": "structure_id"}),
        on="structure_id",
        validate="one_to_one",
    )
    for column in DESCRIPTORS:
        indicator = f"{column}_missing"
        if indicator in INDICATORS:
            table[indicator] = table[column].isna().astype(int)
        table[column] = table[column].fillna(0.0)
    for species in SPECIES:
        table[f"adsorbate_{species}"] = (table.species == species).astype(int)
    table["target_K"] = table.binding_energy_K
    table["target_kcal"] = -table.binding_energy_K / K_PER_KCAL
    return table.set_index("structure_id")


def main():
    failures = []
    deposited = pd.read_csv(DEPOSIT / "descriptors.csv")
    targets = pd.read_csv(DEPOSIT / "binding_energies.csv")
    retained = pd.read_csv(DEPOSIT / "structures_retained.csv")

    with tempfile.TemporaryDirectory() as tmp:
        counts = assemble_geometries(Path(tmp))
        unique = counts["deposit"] + counts["dataset record"] - counts["in both"]
        print(
            f"geometries assembled: {counts['deposit']} from the deposit and "
            f"{counts['dataset record']} from the dataset record, "
            f"{counts['in both']} in both, {unique} distinct structures"
        )
        if unique != len(deposited):
            failures.append(
                f"{unique} geometries against {len(deposited)} rows of descriptors.csv"
            )
        fresh = build_descriptor_table(Path(tmp))

    print("\nall 27 descriptors recomputed from those XYZ coordinates:")
    a = fresh.set_index("name")
    b = deposited.set_index("name")
    common = a.index.intersection(b.index)
    if len(common) != len(b):
        failures.append(f"{len(common)} of {len(b)} structures recomputed")
    worst = 0.0
    for column in DESCRIPTORS:
        x = a.loc[common, column].astype(float)
        y = b.loc[common, column].astype(float)
        if not x.isna().equals(y.isna()):
            failures.append(f"{column}: undefined for a different set of structures")
        difference = float((x - y).abs().max(skipna=True))
        worst = max(worst, 0.0 if np.isnan(difference) else difference)
        if difference > TOLERANCE.get(column, 1e-5):
            failures.append(f"{column}: differs by {difference:.3e}")
    print(f"  largest difference over all {len(DESCRIPTORS)} descriptors: {worst:.3e}")

    print("\nexclusion chain:")
    print(f"  {len(deposited)} structures, {len(targets)} retained")
    if int(retained.structures.iloc[0]) != len(deposited):
        failures.append("structures_retained.csv does not start at the full set")
    if int(retained.structures.iloc[-1]) != len(targets):
        failures.append("structures_retained.csv does not end at the retained set")

    rebuilt = rebuild_inputs(deposited, targets)
    reference, _ = load_dataset(ROOT)
    reference = reference.set_index("structure_id")
    columns = DESCRIPTORS + INDICATORS + [f"adsorbate_{s}" for s in SPECIES]
    print(f"\nmodel inputs rebuilt: {len(rebuilt)} rows, {len(columns)} inputs")
    if set(rebuilt.index) != set(reference.index):
        failures.append("the rebuilt table covers a different set of structures")
    else:
        rebuilt = rebuilt.loc[reference.index]
        # The deposited energies are rounded to six decimal places in kcal/mol
        # and four in kelvin, so the target is reproduced to about 0.0005 K
        # rather than exactly. The inputs are deposited at full precision.
        tolerance = {"target_K": 1e-3, "target_kcal": 1e-6}
        worst_input = 0.0
        for column in columns + ["target_K", "target_kcal"]:
            difference = float(
                (rebuilt[column].astype(float) - reference[column].astype(float))
                .abs()
                .max()
            )
            if column in columns:
                worst_input = max(worst_input, difference)
            if difference > tolerance.get(column, 1e-9):
                failures.append(f"{column}: rebuilt value differs by {difference:.3e}")
        print(f"  every input agrees with the pipeline to {worst_input:.3e}")
        print("  the target agrees to the precision the deposited values carry")

    published = pd.read_csv(ROOT / "data" / "published_binding_energies.csv")
    merged = published.merge(targets, on="structure_id", validate="one_to_one")
    difference = (merged.published_be_K - merged.binding_energy_K).abs().max()
    print(
        f"\n{len(merged)} binding energies also in the dataset record: "
        f"largest difference {difference:.4f} K"
    )
    if len(merged) != len(published):
        failures.append("not every published binding energy is in the deposit")
    # The published values are given to one decimal place, half of which is
    # 0.05 K, and were rounded from energies carried to four decimal places in
    # kcal/mol, another 0.05 K, so 0.1 K is the finest the published precision
    # resolves. The largest difference observed is 0.0511 K, on seven of the 895.
    if difference > 0.1:
        failures.append(f"a published binding energy differs by {difference:.4f} K")

    print()
    if failures:
        print("FAILED")
        for failure in failures:
            print(f"  {failure}")
        raise SystemExit(1)
    print("PASSED: the deposited data rebuild every model input and the target")


if __name__ == "__main__":
    main()
