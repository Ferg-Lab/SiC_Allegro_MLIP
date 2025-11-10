#  Allegro Training with LJ Prior

This directory provides step-by-step instructions to train the **Allegro** model with a **Lennard-Jones (LJ) prior**.  

The subdirectories `train_dataset` and `validation_dataset` contain molecular conformations with **DFT-calculated forces and energies** in `.extxyz` format.

---

## Step 1: Fit the LJ Prior

Run the following command:

```bash
python Lj_prior_fit.py
```

This script will:
- Train a linear regression model using the dataset under **train_dataset** to compute the coefficients for the Lennard-Jones (LJ) potential terms.
- Generate the output file **LJ_parameters.pth**, which contains the fitted parameters.
- Calculate the $`V_0`$ term, defined as:
```math
V_0 = E[DFT Energy] − E[LJ Energy]
```
This $`V_0`$ term represents the energy offset between the DFT and LJ energy surfaces.

## Step 2: Scale the Data

Next, subtract the constant V₀ energy term by running:

```bash
python scaled_data_creation.py
```

This script adjusts the energies of all conformations by subtracting $`V_0`$. Running this script will create files with scaled energies which will used in subsequent Allergo training.
Note: Removing a constant energy term does not affect the model’s accuracy or Allegro’s molecular dynamics capabilities.


## Step 3: Train the Allegro Model

Train the Allegro model using NequIP:

```bash
nequip-train --warn-unused train_q_0_s_1.yaml
```

The configuration file **train_q_0_s_1.yaml** contains references to the LJ parameter file:

```bash
LJ_scaled: true
LJ_coef_file: 'LJ_parameters.pth'
```
Running this command will create a trained Allegro model under the **results/** directory.

## Step 4: Deploy the Model

Once training is complete, build the deployable model:

```bash
nequip-deploy build --train-dir results/q_0_s_1/model/ deployed_model_q_0_s_1.pth
```

This command produces a deployable model file **deployed_model_q_0_s_1.pth** which can be used for molecular dynamics (MD) simulations.
