"""Assemble the files for the data record.

Copies the geometries the published dataset record does not hold, writes the
target table, the descriptors with their exclusion reasons, the input
definitions and the record of what was excluded, and writes the README that
accompanies the record. The README text is fixed; the counts it quotes are
checked against the files before it is written.
"""

import shutil
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from astrobind.dataset import exclusion_reasons, load_dataset

DEPOSIT = ROOT / "deposit"
STRUCTURES = DEPOSIT / "xyz_structures"
IDENTITY_COLUMNS = ["name", "adsorbate_formula", "surface_formula"]
# The dataset record's geometry files and its binding energies are not the same
# set, so the geometries it holds are derived from its energy list with these
# three corrections.
WITHOUT_PUBLISHED_GEOMETRY = {"h2o_w12_5_0002", "ch3oh_w12_16_0005"}
PUBLISHED_WITHOUT_BINDING_ENERGY = {"ch3oh_w12_19_0012"}

TARGET_COLUMNS = [
    "structure_id",
    "species",
    "file_label",
    "group",
    "electronic_kcal",
    "delta_zpve_kcal",
    "zpve_source",
    "binding_energy_K",
]

README = """Datasets associated with the following publication.

Title: AstroBind: Machine learning prediction of binding energy distributions on interstellar water ice from geometric surface descriptors
Authors: Aneesa Ahmad (1), Catherine Walsh (1) (1: University of Leeds, UK)

Relationship to other records: The 1,429 structures in this study place 13 species on 15 ASW₁₂ clusters and extend the dataset of Ahmad et al. (2026, ApJ, 1006, 225). The optimised geometries of 894 structures are in that dataset record (doi:10.5281/zenodo.20764134); the geometries of the remaining 535 are in this record. The code that reproduces every results figure and table of the paper (Figures 2 to 8 and Tables 1 to 8) from these files is at https://github.com/aneesa-ahmad/AstroBind-Geometric, with each release archived on Zenodo.

Description of contents of xyz_structures.zip: This archive contains the optimised geometries of 535 structures in thirteen folders, one per species. Each .xyz file contains Cartesian coordinates in Ångström, with the twelve water molecules (36 atoms) listed before the adsorbate. File names follow [species]_w12_[cluster]_[site].xyz, as in the dataset record, where [species] is the species name, [cluster] is the cluster label used in the dataset record and [site] identifies a unique binding site, e.g. c2h2_w12_10_0003.xyz. The second line of each file gives the model name. The binding energy of each retained structure is listed in binding_energies.csv under the same model name; descriptors.csv gives the reason any structure was not retained.

System requirements for xyz_structures.zip: These are standard xyz files (the first line lists the atom count, followed by a comment line, then rows of each element in the structure and its x y z position). They can be opened and read by any text editor and inspected and plotted with any molecular visualisation software running on any operating system, for example, VMD, Avogadro, PyMOL, OVITO, Jmol, or ASE GUI.

Description of contents of binding_energies.csv: One row for each of the 1,308 structures retained to train and test the model. The columns are: structure_id, the model name; species; file_label, the cluster label in the file name; group, the cross-validation held-out set, in which clusters of near-identical ice geometry are held out together; electronic_kcal, the counterpoise-corrected electronic binding energy in kcal/mol, averaged over three density functionals with the def2-TZVP basis set (ωPBE-D3(BJ), ωB97X-V and M06-HF, or B97-2-D3(BJ), ωB97M-V and TPSSh-D3(BJ) for CH₄ and OH), negative for a bound site; delta_zpve_kcal, the zero-point vibrational correction in kcal/mol; zpve_source, the origin of that correction: explicit (a Hessian calculation), stored linear (the per-species linear relation of Ahmad et al. 2026) or fitted linear (the same relation, refitted here, for structures with no stored value); binding_energy_K, the binding energy in kelvin, positive for a bound site, converted at 500 K per kcal/mol; and in_published_record, True where the binding energy also appears in the dataset record.

Description of contents of descriptors.csv: One row for each of the 1,429 structures, including the 121 not retained. The columns are: name, the model name; adsorbate_formula and surface_formula, counted from the atoms of each structure; the 27 geometric descriptors of the binding site, each defined with its unit in input_definitions.csv; retained; and exclusion, the reason a structure was not retained (a duplicate binding site, an adsorbate not bound to the cluster, or a missing functional).

Description of contents of input_definitions.csv: One row for each of the 41 model inputs (the 27 geometric descriptors, the H-bond indicator and the 13 identity inputs), giving the column name used in the data, the name used in the paper, the category, the definition, the unit and the type.

Description of contents of structures_retained.csv: The number of structures remaining after each exclusion step: 1,429 in total, 1,426 after removing duplicate binding sites, 1,362 after removing structures whose adsorbate is not bound to the cluster, and 1,308 after removing structures missing one of the three functionals for their species.

System requirements for the CSV files: Plain comma-separated text files that can be opened with any text editor or spreadsheet program, or read by any code, on any operating system.
"""


def check_readme(targets, descriptors, definitions, exclusions, copied, published):
    """Every count the README quotes, checked against the files."""
    retained = exclusions.structures.tolist()
    expected = {
        "1,429 structures": len(descriptors) == 1429,
        "894 geometries in the dataset record": published == 894,
        "535 geometries here": copied == 535,
        "thirteen species folders": len(list(STRUCTURES.glob("*"))) == 13,
        "1,308 rows in binding_energies.csv": len(targets) == 1308,
        "121 structures not retained": len(descriptors) - len(targets) == 121,
        "41 model inputs": len(definitions) == 41,
        "27 descriptors": len(
            [
                c
                for c in descriptors.columns
                if c not in IDENTITY_COLUMNS and c not in ("retained", "exclusion")
            ]
        )
        == 27,
        "the exclusion chain 1429, 1426, 1362, 1308": retained
        == [1429, 1426, 1362, 1308],
        "500 K per kcal/mol": abs(
            (
                -(targets.electronic_kcal + targets.delta_zpve_kcal) * 500.0
                - targets.binding_energy_K
            )
            .abs()
            .max()
        )
        < 1e-3,
    }
    wrong = [k for k, ok in expected.items() if not ok]
    if wrong:
        raise SystemExit(f"the README text no longer matches the files: {wrong}")
    return len(expected)


def main():
    table, _, exclusions = load_dataset(ROOT, report=True)
    published = set(
        pd.read_csv(ROOT / "data" / "published_binding_energies.csv").structure_id
    )
    published_geometries = (
        published - WITHOUT_PUBLISHED_GEOMETRY
    ) | PUBLISHED_WITHOUT_BINDING_ENERGY

    if STRUCTURES.exists():
        shutil.rmtree(STRUCTURES)
    STRUCTURES.mkdir(parents=True)
    copied = 0
    for path in sorted((ROOT / "data" / "structures").glob("*/*.xyz")):
        if path.stem in published_geometries:
            continue
        target = STRUCTURES / path.parent.name
        target.mkdir(exist_ok=True)
        shutil.copy2(path, target / path.name)
        copied += 1

    targets = table[TARGET_COLUMNS].copy()
    targets["in_published_record"] = targets.structure_id.isin(published)
    # Rounded to a precision the energies support, which also keeps the file
    # byte for byte the same between machines: a least-squares fit behind the
    # zero-point corrections differs in its last digit between linear algebra
    # libraries. Six decimal places in kcal/mol is 0.0005 K.
    targets = targets.round(
        {"electronic_kcal": 6, "delta_zpve_kcal": 6, "binding_energy_K": 4}
    )
    targets.to_csv(DEPOSIT / "binding_energies.csv", index=False)
    exclusions.to_csv(DEPOSIT / "structures_retained.csv", index=False)

    descriptors = pd.read_csv(ROOT / "results" / "descriptors_from_xyz.csv")
    descriptors = descriptors.merge(
        exclusion_reasons(ROOT), on="name", validate="one_to_one"
    )
    descriptors.to_csv(DEPOSIT / "descriptors.csv", index=False)
    shutil.copy2(
        ROOT / "data" / "input_definitions.csv", DEPOSIT / "input_definitions.csv"
    )

    definitions = pd.read_csv(DEPOSIT / "input_definitions.csv")
    checked = check_readme(
        targets, descriptors, definitions, exclusions, copied, len(published_geometries)
    )
    (DEPOSIT / "README.md").write_text(README)

    print(f"structures copied: {copied}")
    print(f"target rows: {len(targets)}")
    print(
        f"descriptor rows: {len(descriptors)}, of which retained {int(descriptors.retained.sum())}"
    )
    print(descriptors[~descriptors.retained].exclusion.value_counts().to_string())
    print(f"statements in the README checked against the files: {checked}")
    for path in sorted(DEPOSIT.rglob("*")):
        if path.is_file() and path.parent == DEPOSIT:
            print(f"  {path.relative_to(DEPOSIT)}  {path.stat().st_size / 1024:.0f} kB")
    total = sum(p.stat().st_size for p in DEPOSIT.rglob("*") if p.is_file())
    print(f"total {total / 1024 / 1024:.1f} MB")


if __name__ == "__main__":
    main()
