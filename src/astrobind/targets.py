"""The binding-energy target, following Ahmad et al. (2026).

The binding energy is the counterpoise-corrected electronic energy averaged over
three density functionals, plus a zero-point vibrational correction. The three
functionals are not the same for every species, and the correction comes either
from an explicit Hessian calculation or, for the radicals, from a per-species
linear relation in the binding energy. Energies are converted to kelvin with the
convention of the published values, 500 K per kcal/mol.
"""

import re
from pathlib import Path

import numpy as np
import pandas as pd

KCAL_PER_KJ = 1.0 / 4.184
K_PER_KCAL = 500.0

ALTERNATIVE_SET_SPECIES = {"ch4", "oh"}
DEFAULT_FUNCTIONALS = ["wpbe-d3bj", "wb97x-v", "m06-hf"]
ALTERNATIVE_FUNCTIONALS = ["b97-2-d3bj", "wb97m-v", "tpssh-d3bj"]

CLOSED_SHELL = {"c2h2", "ch2o", "ch3oh", "ch4", "co", "co2", "h2o", "hcooh"}
RADICALS = {"ch2oh", "ch3", "ch3o", "hco", "oh"}


def functionals_for(species):
    """The three functionals used for a species."""
    return (
        ALTERNATIVE_FUNCTIONALS
        if species in ALTERNATIVE_SET_SPECIES
        else DEFAULT_FUNCTIONALS
    )


def electronic_energies(path):
    """Per-structure counterpoise-corrected electronic energies, in kcal/mol."""
    table = pd.read_csv(path)
    table["species"] = table.name.str.split("_w12_").str[0]
    wide = (
        table.pivot_table(index="name", columns="method", values="be_kj_mol")
        * KCAL_PER_KJ
    )
    species = table.groupby("name").species.first()
    values, complete = {}, {}
    for structure_id, row in wide.iterrows():
        needed = functionals_for(species[structure_id])
        present = [f for f in needed if f in row.index and pd.notna(row[f])]
        complete[structure_id] = len(present) == len(needed)
        values[structure_id] = row[present].mean() if present else np.nan
    return pd.DataFrame(
        {
            "electronic_kcal": pd.Series(values),
            "complete_functionals": pd.Series(complete),
            "species": species,
        }
    )


def _read(path):
    table = pd.read_csv(path)
    return table.rename(columns={table.columns[0]: "structure_id"}).set_index(
        "structure_id"
    )


def zpve_sources(directory):
    """Per-structure means from the electronic, explicit and linear files."""
    frames = {}
    for kind in ("electronic", "explicit", "linear"):
        parts = []
        for path in sorted(Path(directory).glob(f"{kind}_*.csv")):
            species = re.match(rf"{kind}_(.+)", path.stem).group(1)
            part = _read(path)[["Mean_Eb_all_dft"]].rename(
                columns={"Mean_Eb_all_dft": kind}
            )
            part["species"] = species
            parts.append(part)
        frames[kind] = pd.concat(parts)
    merged = frames["electronic"].join(frames["explicit"][["explicit"]], how="outer")
    merged = merged.join(frames["linear"][["linear"]], how="outer")
    merged["species"] = merged.species.fillna(frames["explicit"].species).fillna(
        frames["linear"].species
    )
    return merged


def linear_relation(sources):
    """Fit dZPVE = a * BE + b per species, in kcal/mol."""
    rows = []
    usable = sources.dropna(subset=["electronic", "linear"])
    for species, group in usable.groupby("species"):
        delta = group.linear - group.electronic
        a, b = np.polyfit(group.electronic, delta, 1)
        rows.append(
            {
                "species": species,
                "a": a,
                "b": b,
                "n_fit": len(group),
                "pearson_r": float(np.corrcoef(group.electronic, delta)[0, 1]),
            }
        )
    return pd.DataFrame(rows).set_index("species")


def build_target(root):
    """Return one row per structure with the binding energy in kelvin.

    Closed-shell species take the explicit Hessian correction where it exists;
    the radicals take the linear relation, as in the published protocol.
    """
    root = Path(root)
    electronic = electronic_energies(
        root / "data" / "binding_energies_per_functional.csv"
    )
    sources = zpve_sources(root / "data" / "zpve")
    relation = linear_relation(sources)

    explicit_delta = (sources.explicit - sources.electronic).dropna()
    linear_delta = (sources.linear - sources.electronic).dropna()
    table = electronic.reset_index().rename(columns={"index": "structure_id"})
    table["delta_zpve_kcal"] = np.nan
    table["zpve_source"] = None

    # Closed-shell species carry a Hessian at every binding site; the radicals
    # take the linear relation. Where the stored correction exists it is used as
    # it stands, so that the published binding energies are reproduced exactly.
    closed = table.species.isin(CLOSED_SHELL)
    stored_explicit = table.structure_id.map(explicit_delta)
    use_explicit = closed & stored_explicit.notna()
    table.loc[use_explicit, "delta_zpve_kcal"] = stored_explicit[use_explicit]
    table.loc[use_explicit, "zpve_source"] = "explicit"

    stored_linear = table.structure_id.map(linear_delta)
    use_linear = table.delta_zpve_kcal.isna() & stored_linear.notna()
    table.loc[use_linear, "delta_zpve_kcal"] = stored_linear[use_linear]
    table.loc[use_linear, "zpve_source"] = "stored linear"

    a = table.species.map(relation.a)
    b = table.species.map(relation.b)
    fitted = a * table.electronic_kcal + b
    table.loc[table.delta_zpve_kcal.isna(), "zpve_source"] = "fitted linear"
    table["delta_zpve_kcal"] = table.delta_zpve_kcal.fillna(fitted)

    table["binding_energy_kcal"] = table.electronic_kcal + table.delta_zpve_kcal
    table["binding_energy_K"] = -table.binding_energy_kcal * K_PER_KCAL
    return table, relation
