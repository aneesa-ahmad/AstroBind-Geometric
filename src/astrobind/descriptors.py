"""Geometric descriptors of an adsorption site.

The descriptor functions are carried over unchanged from the original analysis.
Only the loading layer differs: structures are read from XYZ files rather than
from a database export, so the descriptors can be regenerated from the deposited
structures alone.
"""

from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .geometry import N_CLUSTER_ATOMS, read_xyz

# Constants
BOHR_TO_ANGSTROM = 0.529177210903
HARTREE_TO_KCAL = 627.5094740631

# H-bond criteria (in Angstroms and degrees)
HBOND_DISTANCE_MAX = 3.5  # D...A distance
HBOND_DISTANCE_MIN = 2.0  # Too close is not H-bond
HBOND_ANGLE_MIN = 120.0  # D-H...A angle minimum

# Dangling OH criteria
DANGLING_OH_HBOND_DIST = 2.5  # If H is further than this from any O, it's dangling

# Covalent radii for bond detection (Angstroms)
COVALENT_RADII = {
    "H": 0.31,
    "C": 0.76,
    "N": 0.71,
    "O": 0.66,
    "F": 0.57,
    "S": 1.05,
    "Cl": 1.02,
    "Br": 1.20,
    "I": 1.39,
}

# Van der Waals radii (Angstroms)
VDW_RADII = {
    "H": 1.20,
    "C": 1.70,
    "N": 1.55,
    "O": 1.52,
    "F": 1.47,
    "S": 1.80,
    "Cl": 1.75,
    "Br": 1.85,
    "I": 1.98,
}

# Atomic masses for COM calculation
ATOMIC_MASSES = {
    "H": 1.008,
    "C": 12.011,
    "N": 14.007,
    "O": 15.999,
    "F": 18.998,
    "S": 32.065,
    "Cl": 35.453,
    "Br": 79.904,
    "I": 126.904,
}


@dataclass
class GeometryFeatures:
    """Container for computed geometry features."""

    # Identifiers
    name: str = ""
    adsorbate_formula: str = ""
    surface_formula: str = ""

    # H-bond features
    n_hbonds_donated: int = 0  # H-bonds adsorbate donates to surface
    n_hbonds_accepted: int = 0  # H-bonds adsorbate accepts from surface
    n_hbonds_total: int = 0
    avg_hbond_distance: float = np.nan
    min_hbond_distance: float = np.nan
    avg_hbond_angle: float = np.nan

    # Dangling OH features (on surface near adsorbate)
    n_dangling_oh_near: int = 0  # Within 5 Å of adsorbate
    nearest_dangling_oh_dist: float = np.nan
    avg_dangling_oh_dist: float = np.nan

    # Adsorbate-surface distance features
    min_ads_surf_distance: float = np.nan  # Minimum adsorbate-surface atom distance
    avg_ads_surf_distance: float = np.nan
    ads_com_to_surface: float = np.nan  # Adsorption depth

    # Local environment features
    water_density_3A: float = np.nan  # O atoms within 3 Å
    water_density_5A: float = np.nan  # O atoms within 5 Å
    water_density_7A: float = np.nan  # O atoms within 7 Å
    n_water_neighbors_3A: int = 0
    n_water_neighbors_5A: int = 0

    # Coordination features
    ads_coordination_number: float = np.nan  # Average coordination of adsorbate atoms
    surface_contact_area: float = np.nan  # Estimated contact area

    # Geometric features
    ads_com_x: float = np.nan
    ads_com_y: float = np.nan
    ads_com_z: float = np.nan
    surface_com_z: float = np.nan

    # Adsorbate internal features
    n_atoms_adsorbate: int = 0
    n_atoms_surface: int = 0

    # Additional H-bond network features
    n_surface_hbonds_near_ads: int = 0  # Surface-surface H-bonds near adsorbate
    hbond_network_density: float = np.nan


def get_distance(coord1: np.ndarray, coord2: np.ndarray) -> float:
    """Calculate Euclidean distance between two points."""
    return np.linalg.norm(coord1 - coord2)


def get_angle(coord1: np.ndarray, coord2: np.ndarray, coord3: np.ndarray) -> float:
    """Calculate angle at coord2 (in degrees). Returns angle 1-2-3."""
    v1 = coord1 - coord2
    v2 = coord3 - coord2

    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-10)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)

    return np.degrees(np.arccos(cos_angle))


def get_center_of_mass(symbols: list[str], coords: np.ndarray) -> np.ndarray:
    """Calculate center of mass."""
    masses = np.array([ATOMIC_MASSES.get(s, 1.0) for s in symbols])
    total_mass = np.sum(masses)

    if total_mass == 0:
        return np.mean(coords, axis=0)

    com = np.sum(coords * masses[:, np.newaxis], axis=0) / total_mass
    return com


def hill_formula(symbols: list[str]) -> str:
    """Molecular formula in Hill notation, carbon then hydrogen then the rest."""
    counts = Counter(symbols)
    if "C" in counts:
        order = ["C"] + (["H"] if "H" in counts else [])
        order += sorted(e for e in counts if e not in ("C", "H"))
    else:
        order = sorted(counts)
    return "".join(f"{e}{counts[e] if counts[e] > 1 else ''}" for e in order)


def identify_adsorbate_surface(
    symbols: list[str], coords: np.ndarray, n_surface_atoms: int
) -> tuple[list[int], list[int]]:
    """
    Identify which atoms belong to adsorbate vs surface.

    Assumes the water-cluster atoms are written before the adsorbate.

    Returns:
        (surface_indices, adsorbate_indices)
    """
    n_total = len(symbols)

    if n_surface_atoms >= n_total:
        # All surface, no adsorbate
        return list(range(n_total)), []

    surface_idx = list(range(n_surface_atoms))
    adsorbate_idx = list(range(n_surface_atoms, n_total))

    return surface_idx, adsorbate_idx


def find_bonds(
    symbols: list[str], coords: np.ndarray, tolerance: float = 1.3
) -> list[tuple[int, int]]:
    """
    Find covalent bonds based on distance criteria.

    Returns list of (atom_i, atom_j) pairs.
    """
    bonds = []
    n_atoms = len(symbols)

    for i in range(n_atoms):
        for j in range(i + 1, n_atoms):
            r_cov_i = COVALENT_RADII.get(symbols[i], 1.5)
            r_cov_j = COVALENT_RADII.get(symbols[j], 1.5)
            max_dist = (r_cov_i + r_cov_j) * tolerance

            dist = get_distance(coords[i], coords[j])
            if dist < max_dist:
                bonds.append((i, j))

    return bonds


def find_oh_groups(
    symbols: list[str], coords: np.ndarray, atom_indices: list[int]
) -> list[tuple[int, int]]:
    """
    Find O-H groups in a set of atoms.

    Returns list of (O_index, H_index) pairs.
    """
    oh_groups = []

    # Find O atoms
    o_atoms = [i for i in atom_indices if symbols[i] == "O"]
    h_atoms = [i for i in atom_indices if symbols[i] == "H"]

    for o_idx in o_atoms:
        for h_idx in h_atoms:
            dist = get_distance(coords[o_idx], coords[h_idx])
            if dist < 1.2:  # O-H covalent bond
                oh_groups.append((o_idx, h_idx))

    return oh_groups


def analyze_hbonds(
    symbols: list[str],
    coords: np.ndarray,
    donor_indices: list[int],
    acceptor_indices: list[int],
    distance_max: float = HBOND_DISTANCE_MAX,
    angle_min: float = HBOND_ANGLE_MIN,
) -> list[dict]:
    """
    Analyze hydrogen bonds between donor and acceptor groups.

    Donor: D-H...A (where D-H is in donor_indices, A is in acceptor_indices)

    Returns list of H-bond dicts with donor, H, acceptor, distance, angle.
    """
    hbonds = []

    # Find OH groups in donors
    oh_groups = find_oh_groups(symbols, coords, donor_indices)

    # Find acceptor O/N atoms
    acceptor_atoms = [i for i in acceptor_indices if symbols[i] in ["O", "N"]]

    for o_donor, h_idx in oh_groups:
        for acceptor in acceptor_atoms:
            if acceptor == o_donor:
                continue

            # H...A distance
            h_a_dist = get_distance(coords[h_idx], coords[acceptor])

            # D...A distance
            d_a_dist = get_distance(coords[o_donor], coords[acceptor])

            if d_a_dist > distance_max or d_a_dist < HBOND_DISTANCE_MIN:
                continue

            # D-H...A angle
            angle = get_angle(coords[o_donor], coords[h_idx], coords[acceptor])

            if angle >= angle_min:
                hbonds.append(
                    {
                        "donor": o_donor,
                        "hydrogen": h_idx,
                        "acceptor": acceptor,
                        "d_a_distance": d_a_dist,
                        "h_a_distance": h_a_dist,
                        "angle": angle,
                    }
                )

    return hbonds


def find_dangling_oh(
    symbols: list[str],
    coords: np.ndarray,
    surface_indices: list[int],
    all_o_indices: list[int],
    hbond_dist_cutoff: float = DANGLING_OH_HBOND_DIST,
) -> list[tuple[int, int]]:
    """
    Find dangling OH groups on the surface.

    A dangling OH is an O-H where the H is not H-bonded to any other O.

    Returns list of (O_index, H_index) pairs for dangling OHs.
    """
    dangling = []

    # Find surface OH groups
    surface_oh = find_oh_groups(symbols, coords, surface_indices)

    for o_idx, h_idx in surface_oh:
        # Check if H is H-bonded to any O (except its own O)
        is_hbonded = False

        for other_o in all_o_indices:
            if other_o == o_idx:
                continue

            h_o_dist = get_distance(coords[h_idx], coords[other_o])
            if h_o_dist < hbond_dist_cutoff:
                # Check angle
                angle = get_angle(coords[o_idx], coords[h_idx], coords[other_o])
                if angle > 100:  # Reasonable H-bond angle
                    is_hbonded = True
                    break

        if not is_hbonded:
            dangling.append((o_idx, h_idx))

    return dangling


def estimate_surface_plane(
    coords: np.ndarray, surface_indices: list[int]
) -> tuple[np.ndarray, float]:
    """
    Estimate the surface plane using PCA or simple averaging.

    Returns:
        (normal_vector, z_position of plane)
    """
    if len(surface_indices) < 3:
        return np.array([0, 0, 1]), 0.0

    surface_coords = coords[surface_indices]

    # Simple approach: use average z as plane height
    # More sophisticated: fit plane using SVD

    # Center the coordinates
    centroid = np.mean(surface_coords, axis=0)
    centered = surface_coords - centroid

    # SVD to find normal
    try:
        _, _, vh = np.linalg.svd(centered)
        normal = vh[-1]  # Last singular vector is normal to best-fit plane

        # Ensure normal points "up" (positive z component)
        if normal[2] < 0:
            normal = -normal
    except:
        normal = np.array([0, 0, 1])

    # Plane z position (use top of surface as reference)
    z_plane = np.max(surface_coords[:, 2])

    return normal, z_plane


def compute_local_density(
    coords: np.ndarray, center: np.ndarray, atom_indices: list[int], radius: float
) -> tuple[int, float]:
    """
    Compute number of atoms within radius of center.

    Returns (count, density in atoms/Å³)
    """
    count = 0
    for idx in atom_indices:
        dist = get_distance(coords[idx], center)
        if dist < radius:
            count += 1

    # Volume of sphere
    volume = (4 / 3) * np.pi * radius**3
    density = count / volume if volume > 0 else 0

    return count, density


def analyze_geometry(
    symbols: list[str],
    coords: np.ndarray,
    n_surface_atoms: int,
    name: str = "",
    adsorbate_formula: str = "",
    surface_formula: str = "",
) -> GeometryFeatures:
    """
    Analyze a single adsorption geometry and compute all features.
    """
    features = GeometryFeatures(
        name=name, adsorbate_formula=adsorbate_formula, surface_formula=surface_formula
    )

    if len(symbols) == 0 or len(coords) == 0:
        return features

    # Identify adsorbate and surface atoms
    surface_idx, adsorbate_idx = identify_adsorbate_surface(
        symbols, coords, n_surface_atoms
    )

    features.n_atoms_surface = len(surface_idx)
    features.n_atoms_adsorbate = len(adsorbate_idx)
    if not features.surface_formula:
        features.surface_formula = hill_formula([symbols[i] for i in surface_idx])
    if not features.adsorbate_formula:
        features.adsorbate_formula = hill_formula([symbols[i] for i in adsorbate_idx])

    if len(adsorbate_idx) == 0:
        return features

    # Get atom subsets
    ads_symbols = [symbols[i] for i in adsorbate_idx]
    ads_coords = coords[adsorbate_idx]
    surf_symbols = [symbols[i] for i in surface_idx]
    surf_coords = coords[surface_idx]

    # All oxygen indices
    all_o_idx = [i for i, s in enumerate(symbols) if s == "O"]
    surf_o_idx = [i for i in surface_idx if symbols[i] == "O"]
    ads_o_idx = [i for i in adsorbate_idx if symbols[i] == "O"]

    # ============ H-bond Analysis ============

    # H-bonds donated by adsorbate to surface
    hbonds_donated = analyze_hbonds(
        symbols, coords, donor_indices=adsorbate_idx, acceptor_indices=surface_idx
    )
    features.n_hbonds_donated = len(hbonds_donated)

    # H-bonds accepted by adsorbate from surface
    hbonds_accepted = analyze_hbonds(
        symbols, coords, donor_indices=surface_idx, acceptor_indices=adsorbate_idx
    )
    features.n_hbonds_accepted = len(hbonds_accepted)

    features.n_hbonds_total = features.n_hbonds_donated + features.n_hbonds_accepted

    # H-bond statistics
    all_hbonds = hbonds_donated + hbonds_accepted
    if all_hbonds:
        distances = [hb["d_a_distance"] for hb in all_hbonds]
        angles = [hb["angle"] for hb in all_hbonds]
        features.avg_hbond_distance = np.mean(distances)
        features.min_hbond_distance = np.min(distances)
        features.avg_hbond_angle = np.mean(angles)

    # ============ Dangling OH Analysis ============

    dangling_oh = find_dangling_oh(symbols, coords, surface_idx, all_o_idx)

    # Calculate adsorbate COM
    ads_com = get_center_of_mass(ads_symbols, ads_coords)
    features.ads_com_x = ads_com[0]
    features.ads_com_y = ads_com[1]
    features.ads_com_z = ads_com[2]

    # Find dangling OH near adsorbate (within 5 Å)
    dangling_near = []
    dangling_distances = []
    for o_idx, h_idx in dangling_oh:
        # Distance from dangling H to adsorbate COM
        h_dist = get_distance(coords[h_idx], ads_com)
        dangling_distances.append(h_dist)
        if h_dist < 5.0:
            dangling_near.append((o_idx, h_idx, h_dist))

    features.n_dangling_oh_near = len(dangling_near)

    if dangling_distances:
        features.nearest_dangling_oh_dist = np.min(dangling_distances)
        features.avg_dangling_oh_dist = np.mean(dangling_distances)

    # ============ Adsorbate-Surface Distance ============

    # Minimum distance between any adsorbate atom and surface atom
    min_dist = float("inf")
    all_dists = []

    for ads_i in range(len(ads_coords)):
        for surf_j in range(len(surf_coords)):
            dist = get_distance(ads_coords[ads_i], surf_coords[surf_j])
            all_dists.append(dist)
            min_dist = min(min_dist, dist)

    features.min_ads_surf_distance = min_dist if min_dist != float("inf") else np.nan
    features.avg_ads_surf_distance = np.mean(all_dists) if all_dists else np.nan

    # ============ Adsorption Depth ============

    # Estimate surface plane
    normal, z_plane = estimate_surface_plane(coords, surface_idx)
    features.surface_com_z = np.mean(surf_coords[:, 2])

    # Adsorption depth: distance from adsorbate COM to surface plane
    # Positive = above surface, negative = embedded
    features.ads_com_to_surface = ads_com[2] - z_plane

    # ============ Local Water Density ============

    # Count O atoms (water molecules) at various radii from adsorbate COM
    n_3, dens_3 = compute_local_density(coords, ads_com, surf_o_idx, 3.0)
    n_5, dens_5 = compute_local_density(coords, ads_com, surf_o_idx, 5.0)
    n_7, dens_7 = compute_local_density(coords, ads_com, surf_o_idx, 7.0)

    features.n_water_neighbors_3A = n_3
    features.n_water_neighbors_5A = n_5
    features.water_density_3A = dens_3
    features.water_density_5A = dens_5
    features.water_density_7A = dens_7

    # ============ Coordination Features ============

    # Average coordination of adsorbate heavy atoms (non-H)
    # Count surface atoms within 4 Å
    coord_numbers = []
    for ads_i, ads_coord in enumerate(ads_coords):
        if ads_symbols[ads_i] == "H":
            continue

        n_neighbors = 0
        for surf_coord in surf_coords:
            if get_distance(ads_coord, surf_coord) < 4.0:
                n_neighbors += 1
        coord_numbers.append(n_neighbors)

    if coord_numbers:
        features.ads_coordination_number = np.mean(coord_numbers)

    # Surface contact area estimate (count surface atoms within 3.5 Å of any ads atom)
    contact_atoms = set()
    for ads_coord in ads_coords:
        for surf_j, surf_coord in enumerate(surf_coords):
            if get_distance(ads_coord, surf_coord) < 3.5:
                contact_atoms.add(surf_j)

    features.surface_contact_area = len(contact_atoms)

    # ============ H-bond Network Near Adsorbate ============

    # Find surface-surface H-bonds near the adsorbate
    surf_hbonds = analyze_hbonds(
        symbols, coords, donor_indices=surface_idx, acceptor_indices=surface_idx
    )

    # Count those within 5 Å of adsorbate
    near_ads_hbonds = 0
    for hb in surf_hbonds:
        donor_coord = coords[hb["donor"]]
        acceptor_coord = coords[hb["acceptor"]]

        # Check if either end is near adsorbate
        if (
            get_distance(donor_coord, ads_com) < 5.0
            or get_distance(acceptor_coord, ads_com) < 5.0
        ):
            near_ads_hbonds += 1

    features.n_surface_hbonds_near_ads = near_ads_hbonds

    # H-bond network density (H-bonds per water near adsorbate)
    if features.n_water_neighbors_5A > 0:
        features.hbond_network_density = near_ads_hbonds / features.n_water_neighbors_5A

    return features


def descriptors_for_structure(path, n_cluster_atoms=N_CLUSTER_ATOMS):
    """Descriptors for one structure file."""
    symbols, coords = read_xyz(path)
    features = analyze_geometry(
        symbols=list(symbols),
        coords=coords,
        n_surface_atoms=n_cluster_atoms,
        name=Path(path).stem,
    )
    return asdict(features)


def build_descriptor_table(structure_dir, n_cluster_atoms=N_CLUSTER_ATOMS):
    """Descriptors for every structure in a directory tree of XYZ files."""
    rows = [
        descriptors_for_structure(p, n_cluster_atoms)
        for p in sorted(Path(structure_dir).glob("*/*.xyz"))
    ]
    return pd.DataFrame(rows)
