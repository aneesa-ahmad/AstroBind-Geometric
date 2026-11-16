"""Assign every structure to a cross-validation group.

Writes results/group_assignment.csv.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from astrobind.groups import ASSIGN_THRESHOLD, STRICT_THRESHOLD, assign_groups


def main():
    table = assign_groups(
        ROOT / "data" / "structures", ROOT / "data" / "reference_clusters"
    )
    table.to_csv(ROOT / "results" / "group_assignment.csv", index=False)

    strict = assign_groups(
        ROOT / "data" / "structures",
        ROOT / "data" / "reference_clusters",
        threshold=STRICT_THRESHOLD,
    )
    strict.to_csv(ROOT / "results" / "group_assignment_strict.csv", index=False)

    print(
        f"structures {len(table)}, groups {table.group.nunique()} "
        f"at a {ASSIGN_THRESHOLD} A cut-off"
    )
    counts = table.groupby("group").agg(
        structures=("structure_id", "size"),
        file_labels=("file_label", "nunique"),
        median_rmsd=("rmsd_to_group", "median"),
    )
    print(counts.round(3).to_string())
    print(
        f"\nat the stricter {STRICT_THRESHOLD} A cut-off: {strict.group.nunique()} groups, "
        f"{int(strict.group.str.startswith('extra_').sum())} structures in small groups"
    )
    print("\nfile labels against group")
    print(table.groupby(["file_label", "group"]).size().to_string())


if __name__ == "__main__":
    main()
