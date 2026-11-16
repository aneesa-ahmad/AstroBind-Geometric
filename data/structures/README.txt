W12 + Adsorbate XYZ Structures
===============================

This folder contains 1,429 optimised geometries of small molecules
(adsorbates) bound to a W12 ice cluster (12 water molecules, H24O12).
Each .xyz file contains Cartesian coordinates in Angstroms.


Folder structure
----------------

Each subfolder corresponds to one adsorbate species:

  Folder    Adsorbate    Files
  ------    ---------    -----
  oh        OH           102
  h2o       H2O          118
  co        CO            99
  co2       CO2          106
  ch3       CH3          105
  ch4       CH4          117
  ch3o      CH3O         107
  ch3oh     CH3OH        153
  ch2o      H2CO         102
  ch2oh     CH2OH         99
  hco       HCO          102
  hcooh     HCOOH        118
  c2h2      C2H2         101


How to view
-----------

These are standard XYZ files (atom count, comment line, then rows of
element x y z). Open them with any molecular visualisation software:

  - VMD:      File > New Molecule > select the .xyz file
  - Avogadro: File > Open > select the .xyz file
  - PyMOL, OVITO, Jmol, and ASE GUI (ase gui file.xyz) all work too


Data origin
-----------

These are the optimised geometries of Ahmad et al. (2026), ApJ, 1006, 225.
Each structure is named like oh_w12_2_0002, where the prefix identifies the
adsorbate and the trailing numbers identify the binding configuration.

The dataset record, doi:10.5281/zenodo.20764134, holds 894 of these geometries and 895
binding energies; the two are not the same set. The 535 geometries released with this
work are the ones it does not hold, including two that have a binding energy there but
no geometry file.
