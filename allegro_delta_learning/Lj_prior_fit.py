"""
Lennard-Jones (LJ)-prior linear fit to forces and energies
----------------------------------------------------------
This script builds simple inverse-power descriptors from atomic pairwise
 distances (akin to terms in an LJ-like prior) and fits a linear model to
 reproduce:
  • atomic forces (flattened 3N vector), and
  • total energies per configuration.

It reads training/validation structures from extended XYZ trajectories,
 produces parity plots, prints RMSE/MAE/max errors, and saves the learned
 parameters (6 coefficients + 1 energy intercept) to a PyTorch .pth file.

Key notes & assumptions
- Two species/groups are assumed: first `num_C` atoms (e.g., C), then `num_Si`
  atoms (e.g., Si). Descriptors are built for AA, AB, and BB blocks.
- A hard cutoff of 6 Å is applied; contributions for r > 6 Å are zeroed.
- Self-distances (diagonal = 0) are replaced by a large number to avoid 1/r^n
  singularities.
- Files expected:
    ./train_dataset/md_{state}.extxyz
    ./validation_dataset/md_{state}.extxyz
- Figures are written to ./figures/ (create the folder before running).

Quick start
    conda activate <env>
    python lj_prior_fit.py
"""

# ----------------------------
# Imports
# ----------------------------
import numpy as np
from ase.io import extxyz              # read extxyz trajectories
from ase.io import qbox                # imported but unused; can be removed if not needed
import matplotlib.pyplot as plt
import glob                            # imported but unused; can be removed if not needed
import sys                             # imported but unused; can be removed if not needed
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error  # not used directly below
import torch


# ----------------------------
# Descriptor construction
# ----------------------------

def force_energy_calculation(distances, distance_vec):
    """Build force and energy design matrices from pairwise distances.

    Parameters
    ----------
    distances : (N, N) ndarray
        Pairwise scalar distances (Å). Diagonal may be zero.
    distance_vec : (N, N, 3) ndarray
        Pairwise vector distances (Å) i->j, consistent with `distances`.

    Returns
    -------
    Force_des : (3*num_C + 3*num_Si, 6) ndarray
        Force design matrix with six columns (AA/AB/BB for r^-14 and r^-8 blocks),
        stacked for the two atom groups.
    Eng_des : list[float] of length 6
        Energy descriptors (AA/AB/BB for r^-12 and r^-6 with signs to mimic LJ).

    Notes
    -----
    - Self-distances are set to a large value (50 Å) to avoid division by zero.
    - Hard cutoff at 6 Å: contributions beyond are zeroed (for both force- and
      energy-like terms).
    - Slicing uses global `num_C` and `num_Si` to split the two groups.
    """

    # Avoid singularities: replace diagonal zeros by a large value
    distances[distances == 0] = 50

    # -------- Force-like descriptor fields (proportional to gradients) --------
    # r^-14 part (scaled by -12), tiled to vector form to pair with distance_vec
    temp = (12) / (distances ** 14)
    temp[distances > 6] = 0
    temp = -np.tile(temp[:, :, np.newaxis], (1, 1, 3))  # shape (N, N, 3)

    # r^-8 part (scaled by +6), also tiled to vector form
    flag = (6) / (distances ** 8)
    flag[distances > 6] = 0
    flag = np.tile(flag[:, :, np.newaxis], (1, 1, 3))   # shape (N, N, 3)

    # --- Group A (first num_C atoms) rows ---
    # Sum over neighbors for AA and AB blocks; flatten 3D force components
    x1 = np.sum((temp * distance_vec)[:num_C, :num_C, :], axis=1).flatten()   # AA, r^-14
    x2 = np.sum((temp * distance_vec)[:num_C, num_C:, :], axis=1).flatten()   # AB, r^-14
    x3 = np.zeros(num_C * 3)                                                  # placeholder
    x4 = np.sum((flag * distance_vec)[:num_C, :num_C, :], axis=1).flatten()   # AA, r^-8
    x5 = np.sum((flag * distance_vec)[:num_C, num_C:, :], axis=1).flatten()   # AB, r^-8
    x6 = np.zeros(num_C * 3)                                                  # placeholder

    # Column-wise concatenate to form A-block force design rows
    X1 = np.concatenate((
        x1.reshape(-1, 1), x2.reshape(-1, 1), x3.reshape(-1, 1),
        x4.reshape(-1, 1), x5.reshape(-1, 1), x6.reshape(-1, 1)
    ), axis=1)

    # --- Group B (last num_Si atoms) rows ---
    x1 = np.sum((temp * distance_vec)[num_C:, :num_C, :], axis=1).flatten()   # BA, r^-14
    x2 = np.sum((temp * distance_vec)[num_C:, num_C:, :], axis=1).flatten()   # BB, r^-14
    x3 = np.zeros(num_Si * 3)
    x4 = np.sum((flag * distance_vec)[num_C:, :num_C, :], axis=1).flatten()   # BA, r^-8
    x5 = np.sum((flag * distance_vec)[num_C:, num_C:, :], axis=1).flatten()   # BB, r^-8
    x6 = np.zeros(num_Si * 3)

    X2 = np.concatenate((
        x3.reshape(-1, 1), x1.reshape(-1, 1), x2.reshape(-1, 1),
        x6.reshape(-1, 1), x4.reshape(-1, 1), x5.reshape(-1, 1)
    ), axis=1)

    # Stack A then B to form the full force design matrix
    Force_des = np.concatenate((X1, X2))

    # -------- Energy-like descriptor fields --------
    temp = 1 / (distances ** 12)   # r^-12 contributions
    flag = 1 / (distances ** 6)    # r^-6  contributions (attractive sign applied below)

    # Energy descriptor vector (6 terms): AA/AB/BB for r^-12 and -r^-6
    # Intra-group terms are halved to correct for double counting symmetric pairs.
    Eng_des = [
        np.sum(temp[:num_C, :num_C]) / 2,
        np.sum(temp[:num_C, num_C:]),
        np.sum(temp[num_C:, num_C:]) / 2,
        -np.sum(flag[:num_C, :num_C]) / 2,
        -np.sum(flag[:num_C, num_C:]),
        -np.sum(flag[num_C:, num_C:]) / 2,
    ]

    return Force_des, Eng_des


# ----------------------------
# Plotting utilities
# ----------------------------

def parity_plot(y, y_pred, quantity, dataset):
    """Create a parity plot comparing predictions to references.

    Parameters
    ----------
    y : ndarray
        Reference values (forces or energies).
    y_pred : ndarray
        Predicted values.
    quantity : str
        'force' for force plot labeling; anything else is treated as energy.
    dataset : str
        Label such as 'training' or 'validation'.
    """

    fig, axs = plt.subplots(1, 1, figsize=(10, 7))
    plt.scatter(y_pred, y, s=20)

    # Center axes roughly around the mean with a ±20 window (simple heuristic)
    min_y = int(np.mean(y)) - 20
    max_y = int(np.mean(y)) + 20

    plt.plot(np.linspace(min_y, max_y, 10), np.linspace(min_y, max_y, 10), linestyle='--', color='black')
    axs.set_xlim([min_y, max_y])
    axs.set_ylim([min_y, max_y])

    if quantity == 'force':
        plt.xlabel(r'L-J Prior Predicted Forces (eV/$\AA$)', fontsize=18)
        plt.ylabel(r'DFT Calculated Forces (eV/$\AA$)', fontsize=18)
        plt.xticks(fontsize=16)
        plt.yticks(fontsize=16)
        plt.savefig('./' + dataset + '_L-J_force_comparison', dpi=300)
    else:
        plt.xlabel('L-J (eV)', fontsize=18)
        plt.ylabel('Energy (eV)', fontsize=18)
        plt.savefig('./' + dataset + '_L-J_Eng_comparison', dpi=300)


def metric_calculation(y, y_pred, quantity, dataset):
    """Compute and print RMSE/MAE/MAX errors using PyTorch.

    Parameters
    ----------
    y : ndarray
        Reference values.
    y_pred : ndarray
        Predicted values.
    quantity : str
        A label included in prints (e.g., 'force' or 'Eng').
    dataset : str
        Dataset label for prints (e.g., 'training', 'validation').
    """

    # Max absolute error in original units
    max_error = np.max(np.abs(y_pred - y))

    # Convert to tensors for MSE/MAE via PyTorch
    y_t = torch.from_numpy(y)
    y_pred_t = torch.from_numpy(y_pred)

    # RMSE
    mse = torch.nn.MSELoss(reduction='mean')(y_t, y_pred_t)
    rmse = torch.sqrt(mse).numpy()

    # MAE
    mae = torch.nn.L1Loss(reduction='mean')(y_t, y_pred_t).numpy()

    print('rmse ' + quantity + ' error for ' + dataset + ' data : ' + str(rmse))
    print('mae ' + quantity + ' error for ' + dataset + ' data : ' + str(mae))
    print('max_error ' + quantity + ' error for ' + dataset + ' data : ' + str(max_error))


# ----------------------------
# Main execution
# ----------------------------
if __name__ == '__main__':
    # Number of configurations to read
    train_datasize = 600
    val_datasize = 200

    # Group sizes (first num_C atoms, then num_Si atoms)
    num_C = 107
    num_Si = 107

    # Tag used to build filenames
    state = 'q_0_s_1'

    # Unit conversion factors (set to 1.0 here; adjust for your data units)
    len_conv = 1.0   # e.g., Bohr -> Å : 0.5291772
    ener_conv = 1.0  # e.g., Ha  -> eV : 27.211386245
    force_conv = 1.0 # e.g., Ha/Bohr -> eV/Å : ~51.421

    # Containers for regression data
    X, y = [], []                 # forces
    X_eng, y_eng = [], []         # energies

    # ---------------- Training data loop ----------------
    for i in range(train_datasize):
        # Read i-th configuration from the training trajectory
        atoms_obj = next(extxyz.read_extxyz(open('./train_dataset/md_' + state + '.extxyz', 'r'), index=i))

        # Pairwise distances (scalar and vector) with minimum image convention
        distances = atoms_obj.get_all_distances(mic=True) * len_conv
        distance_vec = atoms_obj.get_all_distances(mic=True, vector=True) * len_conv

        # Build descriptors for this configuration
        Force_des, Eng_des = force_energy_calculation(distances, distance_vec)

        # Accumulate force targets (flattened 3N) and design rows
        X.append(Force_des)
        y.append(atoms_obj.get_forces().flatten() * force_conv)

        # Accumulate energy target and design row
        X_eng.append(Eng_des)
        y_eng.append(atoms_obj.get_total_energy() * ener_conv)

    # Stack force training arrays into 2D (n_rows, 6) and 1D target
    X = np.concatenate(X)
    y = np.concatenate(y)

    # Fit non-negative linear regression (six coefficients)
    reg = LinearRegression(positive=True).fit(X, y)
    coef = reg.coef_  # shape (6,)

    # In-sample force predictions and diagnostics
    y_pred = np.dot(X, reg.coef_)
    parity_plot(y, y_pred, 'force', 'training')
    _ = metric_calculation(y, y_pred, 'force', 'training')

    # Prepare energy arrays
    X_eng = np.array(X_eng)
    y_eng = np.array(y_eng)

    # Predict energies using the same coefficients; compute an intercept so that
    # the mean predicted energy matches the mean reference energy
    y_pred_eng = np.dot(X_eng, reg.coef_)
    intercept = np.mean(y_eng) - np.mean(y_pred_eng)

    # Save parameters (6 coeffs + intercept) as a PyTorch tensor
    temp = coef.tolist()
    temp.append(intercept)
    LJ_parameters = torch.tensor(temp, dtype=torch.float64)
    torch.save(LJ_parameters, 'LJ_parameters.pth')

    # Plot/report training energy metrics
    parity_plot(y_eng, y_pred_eng + intercept, 'Eng', 'training')
    metric_calculation(y_eng, y_pred_eng + intercept, 'Eng', 'training')

    # ---------------- Validation data loop ----------------
    X_val, y_val = [], []
    X_eng_val, y_eng_val = [], []

    for i in range(val_datasize):
        atoms_obj = next(extxyz.read_extxyz(open('./validation_dataset/md_' + state + '.extxyz', 'r'), index=i))

        distances = atoms_obj.get_all_distances(mic=True) * len_conv
        distance_vec = atoms_obj.get_all_distances(mic=True, vector=True) * len_conv

        Force_des, Eng_des = force_energy_calculation(distances, distance_vec)

        X_val.append(Force_des)
        y_val.append(atoms_obj.get_forces().flatten() * force_conv)

        X_eng_val.append(Eng_des)
        y_eng_val.append(atoms_obj.get_total_energy() * ener_conv)

    # Stack validation force arrays
    X_val = np.concatenate(X_val)
    y_val = np.concatenate(y_val)

    # Force predictions and metrics on validation set
    y_pred_val = np.dot(X_val, reg.coef_)
    parity_plot(y_val, y_pred_val, 'force', 'validation')
    _ = metric_calculation(y_val, y_pred_val, 'force', 'validation')

    # Validation energies
    X_eng_val = np.array(X_eng_val)
    y_eng_val = np.array(y_eng_val)

    y_pred_val = np.dot(X_eng_val, reg.coef_)
    parity_plot(y_eng_val, y_pred_val + intercept, 'Eng', 'validation')

