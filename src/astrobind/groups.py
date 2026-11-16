"""Cross-validation groups.

The dataset of Ahmad et al. (2026) is built on 15 ASW12 clusters of twelve water
molecules. The ``w12_N`` label in a structure file name is not a reliable guide to
which of them a structure sits on: two reference geometries are identical, two
more differ by less than the width of a single binding site, and a minority of
structures sit on a geometry other than the one their label names.

Cross-validation therefore groups structures by the geometry they occupy. The
groups are not the clusters of the dataset paper and are called folds or groups
throughout to keep the two apart. The original label is kept as ``file_label``.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from .geometry import kabsch, permutation_invariant_rmsd, read_xyz, water_oxygens

# Reference geometries that are the same ice structure. The smaller of the
# file-order and permutation-matched RMSD is 0.000 A and 0.157 A respectively,
# against 0.80 A or more for every other pair of references.
EQUIVALENT_REFERENCES = {"w12_17": "w12_6", "w12_5": "w12_3"}

# One group has no reference file and is defined by its own structures.
LABEL_WITHOUT_REFERENCE = "w12_13"

ASSIGN_THRESHOLD = 0.8
STRICT_THRESHOLD = 0.6


def _oxygens(path):
    symbols, coords = read_xyz(path)
    return coords[water_oxygens(symbols, coords)]


def pair_rmsd(a, b):
    """The smaller of the file-order and permutation-matched RMSD."""
    file_order, _ = kabsch(a, b)
    return min(file_order, permutation_invariant_rmsd(a, b))


def build_group_references(reference_dir, structure_dir):
    """Return {group: water-oxygen coordinates} for the cross-validation groups."""
    references = {}
    for path in sorted(Path(reference_dir).glob("*.xyz")):
        name = path.stem
        if name in EQUIVALENT_REFERENCES:
            continue
        references[name] = _oxygens(path)

    members = [
        p
        for p in sorted(Path(structure_dir).glob("*/*.xyz"))
        if f"_{LABEL_WITHOUT_REFERENCE}_" in p.stem
    ]
    if members:
        coordinates = [_oxygens(p) for p in members]
        distances = np.array(
            [[pair_rmsd(a, b) for b in coordinates] for a in coordinates]
        )
        references[LABEL_WITHOUT_REFERENCE] = coordinates[
            int(distances.sum(axis=1).argmin())
        ]
    return references


def assign_groups(structure_dir, reference_dir, threshold=ASSIGN_THRESHOLD):
    """Assign every structure to the group whose geometry it sits on."""
    references = build_group_references(reference_dir, structure_dir)
    order = sorted(references, key=lambda c: int(c.split("_")[1]))
    rows, coordinates = [], {}
    for path in sorted(Path(structure_dir).glob("*/*.xyz")):
        structure_id = path.stem
        coordinates[structure_id] = _oxygens(path)
        distances = {
            name: pair_rmsd(coordinates[structure_id], references[name])
            for name in order
        }
        ranked = sorted(distances.items(), key=lambda kv: kv[1])
        label = "w12_" + structure_id.split("_w12_")[1].split("_")[0]
        rows.append(
            {
                "structure_id": structure_id,
                "species": structure_id.split("_w12_")[0],
                "file_label": label,
                "nearest_group": ranked[0][0],
                "rmsd_to_group": ranked[0][1],
                "second_group": ranked[1][0],
                "rmsd_to_second": ranked[1][1],
            }
        )
    table = pd.DataFrame(rows)
    table["group"] = np.where(
        table.rmsd_to_group <= threshold, table.nearest_group, None
    )

    # Structures beyond the threshold form their own small groups.
    leftover = table[table.group.isna()].structure_id.tolist()
    extra = []
    for structure_id in leftover:
        for members in extra:
            if (
                pair_rmsd(coordinates[structure_id], coordinates[members[0]])
                <= threshold
            ):
                members.append(structure_id)
                break
        else:
            extra.append([structure_id])
    for index, members in enumerate(extra, start=1):
        table.loc[table.structure_id.isin(members), "group"] = f"extra_{index}"
    return table
