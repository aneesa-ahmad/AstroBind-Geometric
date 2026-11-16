"""Build the binding-energy target and report how it was produced.

Writes results/target.csv, results/zpve_linear_relation.csv and
results/functional_coverage.csv.
"""

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from astrobind.targets import ALTERNATIVE_SET_SPECIES, build_target, functionals_for


def functional_coverage(root):
    """Which of the three functionals its species needs each structure has."""
    table = pd.read_csv(root / "data" / "binding_energies_per_functional.csv")
    # Duplicate binding sites are counted once.
    duplicates = set(pd.read_csv(root / "data" / "duplicate_sites.csv").structure_id)
    table = table[~table.name.isin(duplicates)]
    table["species"] = table.name.str.split("_w12_").str[0]
    wide = table.pivot_table(index="name", columns="method", values="be_kj_mol")
    species = table.groupby("name").species.first()
    rows = []
    for structure_id, row in wide.iterrows():
        needed = functionals_for(species[structure_id])
        present = [f for f in needed if f in row.index and pd.notna(row[f])]
        rows.append(
            {
                "structure_id": structure_id,
                "species": species[structure_id],
                "required": ",".join(needed),
                "n_have": len(present),
                "missing": ",".join(sorted(set(needed) - set(present))),
            }
        )
    return pd.DataFrame(rows)


def main():
    table, relation = build_target(ROOT)
    table.to_csv(ROOT / "results" / "target.csv", index=False)
    relation.to_csv(ROOT / "results" / "zpve_linear_relation.csv")
    coverage = functional_coverage(ROOT)
    coverage.to_csv(ROOT / "results" / "functional_coverage.csv", index=False)
    print(
        f"structures missing a functional their species needs: "
        f"{int((coverage.n_have < 3).sum())} of {len(coverage)}"
    )

    print("functionals used, by species")
    for species in sorted(table.species.dropna().unique()):
        marker = " (alternative set)" if species in ALTERNATIVE_SET_SPECIES else ""
        print(f"  {species:<7} {', '.join(functionals_for(species))}{marker}")

    print("\nzero-point correction by source")
    print(table.zpve_source.value_counts().to_string())

    print("\nlinear relation, dZPVE = a * BE + b, in kcal/mol")
    print(relation.round(4).to_string())

    published = pd.read_csv(ROOT / "data" / "published_binding_energies.csv").set_index(
        "structure_id"
    )
    both = table.set_index("structure_id").binding_energy_K
    common = both.index.intersection(published.index)
    difference = (both.loc[common] - published.published_be_K.loc[common]).abs()
    print(f"\nagainst the published binding energies, n = {len(common)}")
    print(f"  largest difference {difference.max():.4f} K")
    print(
        f"  within 0.05 K, the rounding of the published values: {int((difference < 0.05).sum())}"
    )


if __name__ == "__main__":
    main()
