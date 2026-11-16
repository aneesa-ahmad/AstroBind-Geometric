"""Reproduce every result, figure and table in one command.

python3 scripts/run_all.py
"""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STEPS = [
    ("00_regenerate_descriptors.py", "regenerate the descriptors from the structures"),
    ("01_assign_groups.py", "assign each structure to a cross-validation group"),
    ("02_build_target.py", "build the binding-energy target"),
    ("03_evaluate.py", "cross-validation, model comparison and ablations"),
    ("04_figures_and_tables.py", "figures 1 to 6 and tables 1 to 7"),
    ("05_build_deposit.py", "assemble the files for the data record"),
    ("06_manuscript_numbers.py", "the numbers quoted in the text"),
    ("07_tpd.py", "the simulated desorption spectra of Appendix B"),
]


def main():
    for script, description in STEPS:
        print(f"\n--- {script}: {description} ---", flush=True)
        sys.argv = [script]
        runpy.run_path(str(ROOT / "scripts" / script), run_name="__main__")


if __name__ == "__main__":
    main()
