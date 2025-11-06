# PINES Network Training and PLUMED Input Generation

This directory contains scripts to **train the PINES neural network** on enhanced sampling data and generate a **PLUMED input file** for use in LAMMPS simulations.

---

## Overview

The **PINES (Permutationally Invariant Networks for Enhanced Sampling)** framework leverages machine learning to accelerate enhanced sampling simulations by learning latent collective variables (CVs) from previous rounds.

The workflow involves:
1. Training a autoencoder (AE) on PIV data (`COLVAR1`).
2. Exporting the trained model weights.
3. Creating a parameterized PLUMED input file for use in LAMMPS.

---

## Requirements

Make sure the following dependencies are installed:

- Python ≥ 3.8  
- PyTorch ≥ 1.12  
- Pytorch Lightning ≥ 2.0.0
- NumPy ≥ 1.24

### Step 1. Train the PINES Network

Run the training script on your COLVAR1 dataset:

```bash
python earlyStop_train_vae.py --path ./COLVAR1 --latent_dim 3
```
Arguments:
- **--path** : Path to the **COLVAR1** file containing PIV data.
- **--latent_dim** : Dimension of the latent space (default = 3).

After successful training, this will generate a model.pth file containing the trained neural network weights.

### Step 2. Generate PLUMED Input File

Use the trained model to parameterize your PLUMED input:

```bash
python BN_3H_to_dat.py model.pth
```
This script reads the **plumed_template.dat** file and produces a new file: **plumed_parameterized.dat**.

This new file contains model-specific parameters and can be directly used in your LAMMPS simulations.



