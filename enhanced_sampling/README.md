# Enhanced Sampling with LAMMPS + PLUMED + KOKKOS + Allegro

This repository contains scripts and input files to perform GPU-accelerated enhanced sampling molecular dynamics simulations using LAMMPS, PLUMED, and the Allegro machine learning force field. KOKKOS is used to enable GPU acceleration, and PLUMED provides enhanced sampling capabilities.

---

## Components

- LAMMPS (Version 27th June 2024) - molecular dynamics engine
- PLUMED (Version 2.8) - enhanced sampling plugin
- KOKKOS - GPU acceleration library for LAMMPS
- Allegro — machine learning interatomic potential

---

## Installation 

Follow the **pair_allegro** subfolder to install allegro plugin with LAMMPS. This library was obtained from the Materials Intelligence Group @ Harvard University. This is added here as this version is not currently available.

---

## Running the simulation

- LAMMPS input file (**in.nvt**) is provided here.
- LAMMPS deployable allergo model can be obtained by training allgro model. Follow the instruction on **allegro_delta_learning** folder.
- PLUMED input file (**plumed_parameterized.dat**) with trained PINES CV can be obtained by training the PINES. Follow the instruction on **pines_training** folder. 

Once the Allegro model is deployed and all required files are in place, run the simulation as:

```bash
lmp -k on g 1 -sf kk -pk kokkos newton on neigh full -in in.nvt
```

