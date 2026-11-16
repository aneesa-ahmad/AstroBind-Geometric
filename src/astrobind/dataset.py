"""Assemble the modelling table: descriptors, cross-validation group and target.

The dataset is that of Ahmad et al. (2026): thirteen adsorbates on 15 ASW12
clusters of twelve water molecules. Structures are grouped for cross-validation
by the ice geometry they occupy rather than by their file label; those groups are
called folds or groups throughout and are not the clusters of the dataset paper.
"""

from pathlib import Path

import pandas as pd

from .targets import K_PER_KCAL, RADICALS, build_target

DESCRIPTORS = [
    "n_hbonds_donated",
    "n_hbonds_accepted",
    "n_hbonds_total",
    "avg_hbond_distance",
    "min_hbond_distance",
    "avg_hbond_angle",
    "n_dangling_oh_near",
    "nearest_dangling_oh_dist",
    "avg_dangling_oh_dist",
    "min_ads_surf_distance",
    "avg_ads_surf_distance",
    "ads_com_to_surface",
    "water_density_3A",
    "water_density_5A",
    "water_density_7A",
    "n_water_neighbors_3A",
    "n_water_neighbors_5A",
    "ads_coordination_number",
    "surface_contact_area",
    "ads_com_x",
    "ads_com_y",
    "ads_com_z",
    "surface_com_z",
    "n_atoms_adsorbate",
    "n_atoms_surface",
    "n_surface_hbonds_near_ads",
    "hbond_network_density",
]

# One indicator remains. It marks the structures that form no hydrogen bond, for
# which the three H-bond descriptors are undefined.
INDICATORS = ["avg_hbond_distance_missing"]

SPECIES = [
    "c2h2",
    "ch2o",
    "ch2oh",
    "ch3",
    "ch3o",
    "ch3oh",
    "ch4",
    "co",
    "co2",
    "h2o",
    "hco",
    "hcooh",
    "oh",
]
IDENTITY = [f"adsorbate_{s}" for s in SPECIES]
FEATURES = DESCRIPTORS + INDICATORS + IDENTITY

HBOND_DESCRIPTORS = [
    "n_hbonds_donated",
    "n_hbonds_accepted",
    "n_hbonds_total",
    "avg_hbond_distance",
    "min_hbond_distance",
    "avg_hbond_angle",
    "n_surface_hbonds_near_ads",
    "hbond_network_density",
]
ATOM_COUNT_DESCRIPTORS = ["n_atoms_adsorbate", "n_atoms_surface"]

# Structures whose adsorbate never reached the ice: the nearest adsorbate-cluster
# distance is 4.4 A or more, against a median of 2.0 A elsewhere, and no water in
# the cluster forms a hydrogen bond within reach of the adsorbate.
UNREACHED_FLAG = "hbond_network_density_missing"

DUPLICATE = "duplicate binding site"
UNBOUND = "adsorbate not bound to the cluster"
MISSING_FUNCTIONAL = "missing a required functional"


def _merged(root):
    """Every structure with its descriptors, fold and target, before exclusions."""
    root = Path(root)
    descriptors = pd.read_csv(root / "results" / "descriptors_from_xyz.csv")
    descriptors = descriptors.rename(columns={"name": "structure_id"})
    groups = pd.read_csv(root / "results" / "group_assignment.csv")
    target, relation = build_target(root)

    table = descriptors.merge(
        groups[["structure_id", "species", "file_label", "group", "rmsd_to_group"]],
        on="structure_id",
    )
    table = table.merge(
        target[
            [
                "structure_id",
                "electronic_kcal",
                "delta_zpve_kcal",
                "binding_energy_K",
                "zpve_source",
                "complete_functionals",
            ]
        ],
        on="structure_id",
        how="left",
    )
    return table, relation


def exclusion_reasons(root):
    """Whether each structure was retained, and why it was not.

    The reasons follow the order of the exclusion chain in load_dataset, so a
    structure removed at an earlier step carries that step's reason.
    """
    root = Path(root)
    table, _ = _merged(root)
    duplicates = pd.read_csv(root / "data" / "duplicate_sites.csv").structure_id
    reason = pd.Series("", index=table.index, dtype=object)
    reason[table.structure_id.isin(duplicates)] = DUPLICATE
    reason[(reason == "") & table.hbond_network_density.isna()] = UNBOUND
    reason[(reason == "") & ~table.complete_functionals.fillna(False)] = (
        MISSING_FUNCTIONAL
    )
    return pd.DataFrame(
        {
            "name": table.structure_id,
            "retained": reason == "",
            "exclusion": reason,
        }
    )


def load_dataset(root, report=False):
    """Return the modelling table and a record of what was excluded."""
    root = Path(root)
    table, relation = _merged(root)

    steps = [("all structures", len(table))]

    duplicates = pd.read_csv(root / "data" / "duplicate_sites.csv").structure_id
    table = table[~table.structure_id.isin(duplicates)]
    steps.append(("after removing duplicate binding sites", len(table)))

    table[UNREACHED_FLAG] = table.hbond_network_density.isna().astype(int)
    table = table[table[UNREACHED_FLAG] == 0]
    steps.append(
        (
            "after removing structures whose adsorbate is not bound to the cluster",
            len(table),
        )
    )

    table = table[table.complete_functionals.fillna(False)]
    steps.append(
        (
            "after removing structures missing one of the three functionals for their species",
            len(table),
        )
    )

    table = table.reset_index(drop=True)
    for column in DESCRIPTORS:
        indicator = f"{column}_missing"
        if indicator in INDICATORS:
            table[indicator] = table[column].isna().astype(int)
        table[column] = table[column].fillna(0.0)
    for species in SPECIES:
        table[f"adsorbate_{species}"] = (table.species == species).astype(int)

    table["is_radical"] = table.species.isin(RADICALS)
    table["target_K"] = table.binding_energy_K
    table["target_kcal"] = -table.binding_energy_K / K_PER_KCAL
    exclusions = pd.DataFrame(steps, columns=["step", "structures"])
    if report:
        return table, relation, exclusions
    return table, relation


def features(table, include_identity=True, include_descriptors=True, drop=()):
    """Column list for a model variant."""
    columns = []
    if include_descriptors:
        columns += [c for c in DESCRIPTORS + INDICATORS if c not in drop]
    if include_identity:
        columns += IDENTITY
    return columns
