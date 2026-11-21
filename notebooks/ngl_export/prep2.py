"""Build a jobs file for arbitrary (structure, spin, oxygen colour) combinations.

Reads a JSON list of [structure_id, spin_in_degrees, oxygen_colour, output_name]
and writes jobs.json beside this file, which render.js then renders through NGL.
The geometry helpers are those of notebooks/structure_gallery.ipynb, so the two
routes produce the same orientation and the same hydrogen-bond lists.

    python3 prep2.py specs.json [jobs.json]
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "src"))

from astrobind.geometry import N_CLUSTER_ATOMS

STRUCTURES = ROOT / "data" / "structures"
COVALENT = {"H": 0.31, "C": 0.76, "O": 0.66, "N": 0.71}


def read_xyz(path):
    lines = Path(path).read_text().splitlines()
    count = int(lines[0].split()[0])
    elements, positions = [], []
    for line in lines[2 : 2 + count]:
        parts = line.split()
        elements.append(parts[0])
        positions.append([float(value) for value in parts[1:4]])
    return np.array(elements), np.array(positions)


def covalent_bonds(elements, positions):
    pairs = []
    for i in range(len(elements)):
        for j in range(i + 1, len(elements)):
            cutoff = (COVALENT.get(elements[i], 0.7) + COVALENT.get(elements[j], 0.7)) * 1.2
            if np.linalg.norm(positions[i] - positions[j]) <= cutoff:
                pairs.append((i, j))
    return pairs


def hydrogen_bonds(elements, positions, adsorbate, cutoff=2.45, angle=120):
    """O-H...O contacts, flagged by whether they hold the adsorbate."""
    index = np.arange(len(elements))
    in_adsorbate = set(index[adsorbate].tolist())
    attached = {i: [] for i in range(len(elements))}
    for i, j in covalent_bonds(elements, positions):
        attached[i].append(j)
        attached[j].append(i)
    found = []
    for h in index[elements == "H"]:
        donors = [a for a in attached[h] if elements[a] in ("O", "N")]
        if not donors:
            continue
        donor = donors[0]
        for acceptor in index[(elements == "O") | (elements == "N")]:
            if acceptor == donor:
                continue
            separation = np.linalg.norm(positions[h] - positions[acceptor])
            if separation > cutoff:
                continue
            first = positions[donor] - positions[h]
            second = positions[acceptor] - positions[h]
            cosine = np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second))
            if np.degrees(np.arccos(np.clip(cosine, -1, 1))) > angle:
                holds = (int(acceptor) in in_adsorbate) != (int(h) in in_adsorbate)
                found.append((int(h), int(acceptor), float(separation), holds))
    return found


def camera(positions, adsorbate, spin=0.0):
    """Adsorbate at the top, viewed across the thinnest axis of the cluster."""
    cage = positions[:N_CLUSTER_ATOMS].mean(0)
    vertical = positions[adsorbate].mean(0) - cage
    vertical /= np.linalg.norm(vertical)
    helper = np.array([0.0, 0.0, 1.0])
    if abs(np.dot(helper, vertical)) > 0.9:
        helper = np.array([1.0, 0.0, 0.0])
    first = np.cross(helper, vertical)
    first /= np.linalg.norm(first)
    second = np.cross(vertical, first)
    centred = positions - positions.mean(0)
    flat = np.stack([centred @ first, centred @ second], axis=1)
    _, _, components = np.linalg.svd(flat - flat.mean(0), full_matrices=False)
    wide, thin = components[0], components[1]
    horizontal = wide[0] * first + wide[1] * second
    view = thin[0] * first + thin[1] * second
    if spin:
        radians = np.radians(spin)
        cosine, sine = np.cos(radians), np.sin(radians)
        horizontal, view = cosine * horizontal - sine * view, sine * horizontal + cosine * view
    return horizontal, vertical, view


def molfile(name, elements, coordinates):
    """A V2000 molfile, so NGL is handed the bonds rather than guessing them."""
    pairs = covalent_bonds(elements, coordinates)
    lines = [name, "  AstroBind", "",
             f"{len(elements):3d}{len(pairs):3d}  0  0  0  0  0  0  0  0999 V2000"]
    for element, (x, y, z) in zip(elements, coordinates):
        lines.append(f"{x:10.4f}{y:10.4f}{z:10.4f} {element:<3}0  0  0  0  0  0  0  0  0  0  0  0")
    for i, j in pairs:
        lines.append(f"{i + 1:3d}{j + 1:3d}  1  0  0  0  0")
    lines.append("M  END")
    return "\n".join(lines) + "\n"


def build(spec):
    structure_id, spin, oxygen, out = spec
    elements, positions = read_xyz(STRUCTURES / "ch3oh" / f"{structure_id}.xyz")
    adsorbate = slice(N_CLUSTER_ATOMS, len(elements))
    horizontal, vertical, view = camera(positions, adsorbate, spin)
    rotated = np.stack(
        [positions @ horizontal, positions @ vertical, positions @ view], axis=1
    )
    rotated = rotated - rotated.mean(0)
    cage_pairs, site_pairs = [], []
    for h, acceptor, _, holds in hydrogen_bonds(elements, positions, adsorbate):
        (site_pairs if holds else cage_pairs).append([int(h), int(acceptor)])
    return {"id": out, "mol": molfile(structure_id, elements, rotated),
            "cage_pairs": cage_pairs, "site_pairs": site_pairs, "oxygen": oxygen}


if __name__ == "__main__":
    specs = json.loads(Path(sys.argv[1]).read_text())
    jobs = [build(spec) for spec in specs]
    destination = Path(sys.argv[2]) if len(sys.argv) > 2 else HERE / "jobs.json"
    destination.write_text(json.dumps(jobs))
    try:
        shown = destination.resolve().relative_to(ROOT)
    except ValueError:
        shown = destination.name
    print(f"{len(jobs)} jobs written to {shown}")
