"""Geometry utilities for amorphous solid water clusters.

A structure file holds one adsorbate bound to a twelve-water cluster. The water
cluster is written first, followed by the adsorbate.
"""

from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

N_WATER = 12
N_CLUSTER_ATOMS = 36
COVALENT_RADII = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05}


def read_xyz(path):
    """Return (symbols, coordinates) for an XYZ file, coordinates in Angstrom."""
    lines = [
        l for l in Path(path).read_text(errors="replace").splitlines() if l.strip()
    ]
    body = lines[2:] if lines[0].split()[0].isdigit() else lines
    symbols, coords = [], []
    for line in body:
        parts = line.split()
        if len(parts) < 4:
            continue
        try:
            coords.append([float(parts[1]), float(parts[2]), float(parts[3])])
        except ValueError:
            continue
        symbols.append(parts[0].capitalize())
    return np.array(symbols), np.array(coords)


def water_oxygens(symbols, coords):
    """Indices of the twelve cluster water oxygens.

    A cluster water is an oxygen carrying exactly two hydrogens within 1.2 A and
    no carbon within 1.8 A. A water adsorbate also satisfies this test, so when
    thirteen are found the adsorbate is removed using the file ordering.
    """
    oxygen = np.where(symbols == "O")[0]
    hydrogen = np.where(symbols == "H")[0]
    carbon = np.where(symbols == "C")[0]
    keep = []
    for o in oxygen:
        n_h = (
            (np.linalg.norm(coords[hydrogen] - coords[o], axis=1) < 1.2).sum()
            if len(hydrogen)
            else 0
        )
        near_c = (
            (np.linalg.norm(coords[carbon] - coords[o], axis=1) < 1.8).any()
            if len(carbon)
            else False
        )
        if n_h == 2 and not near_c:
            keep.append(o)
    keep = np.array(keep, dtype=int)
    if len(keep) > N_WATER:
        keep = keep[keep < N_CLUSTER_ATOMS]
    return keep


def kabsch(a, b):
    """Root-mean-square deviation after optimal rotation, and that rotation."""
    a = a - a.mean(0)
    b = b - b.mean(0)
    v, _, w = np.linalg.svd(a.T @ b)
    d = np.diag([1.0, 1.0, np.sign(np.linalg.det(v @ w))])
    rotation = v @ d @ w
    rmsd = float(np.sqrt((((a @ rotation) - b) ** 2).sum() / len(a)))
    return rmsd, rotation


def permutation_invariant_rmsd(a, b, rounds=6):
    """RMSD between two sets of equivalent atoms with unknown correspondence.

    Hungarian assignment on sorted per-atom distance profiles gives a starting
    correspondence, which is then refined against the Kabsch-aligned positions.
    """
    profile_a = np.sort(np.linalg.norm(a[:, None] - a[None], axis=2), axis=1)
    profile_b = np.sort(np.linalg.norm(b[:, None] - b[None], axis=2), axis=1)
    _, order = linear_sum_assignment(
        np.linalg.norm(profile_a[:, None] - profile_b[None], axis=2)
    )
    permuted = b[order]
    best, _ = kabsch(a, permuted)
    for _ in range(rounds):
        centred_a = a - a.mean(0)
        centred_b = permuted - permuted.mean(0)
        _, rotation = kabsch(centred_a, centred_b)
        cost = np.linalg.norm(centred_a[:, None] - (centred_b @ rotation)[None], axis=2)
        _, order = linear_sum_assignment(cost)
        candidate = permuted[order]
        value, _ = kabsch(a, candidate)
        if value < best - 1e-9:
            best, permuted = value, candidate
        else:
            break
    return best


def bond_matrix(symbols, coords, scale=1.15):
    """Boolean covalent-bond adjacency matrix."""
    distances = np.linalg.norm(coords[:, None] - coords[None], axis=2)
    radii = np.array([COVALENT_RADII.get(s, 0.8) for s in symbols])
    cutoff = scale * (radii[:, None] + radii[None, :])
    np.fill_diagonal(cutoff, 0.0)
    return distances < cutoff
