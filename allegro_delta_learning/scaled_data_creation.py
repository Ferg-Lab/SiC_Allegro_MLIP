"""
Scaled energy writer for ASE extxyz trajectories
------------------------------------------------
This script reads atomic configurations from ASE .extxyz trajectory files,
subtracts a given energy offset (from a saved PyTorch tensor), and writes
new .extxyz files with updated total energies.

Each configuration’s total energy is reduced by a scalar `scale` value,
typically representing an energy offset (e.g., a model intercept).

The output files are saved alongside the input files, with `_scaled.extxyz`
suffixes for both the training and validation datasets.

Usage:
    python scaled_energy_writer.py
"""

from ase.io import qbox, extxyz  # qbox import included for compatibility
import sys
import glob
import os
import numpy as np
import torch


class scaled_energy_writer:
    """
    Converts an ASE Atoms object to a properly formatted extxyz entry
    with a scaled (offset-adjusted) total energy.

    Parameters
    ----------
    atom : ase.Atoms
        Atomic structure read from an extxyz trajectory.
    scale : float
        Energy offset to subtract from the configuration’s total energy.
    """

    def __init__(self, atom, scale):
        self.atom = atom
        self.scale = scale

    def converter(self):
        """
        Converts one ASE Atoms object into an extended XYZ text block.

        Returns
        -------
        line : str
            Complete extxyz entry (atom count, header, and atomic data).
        """
        num_atoms = int(len(self.atom.numbers))

        # Start the extxyz block with number of atoms
        line = str(num_atoms) + '\n'

        # Extract cell, energy, and subtract offset
        cell_arr = self.atom.get_cell()
        energy = self.atom.get_total_energy() - self.scale

        # Build the cell string assuming a diagonal lattice (orthorhombic)
        cell_str = (
            '"' + str(cell_arr[0, 0]) + ' 0.0 0.0 0.0 '
            + str(cell_arr[1, 1]) + ' 0.0 0.0 0.0 '
            + str(cell_arr[2, 2]) + '"'
        )

        # Define header attributes for the extxyz format
        prop_str = 'Properties=species:S:1:pos:R:3:masses:R:1:forces:R:3'
        ener_str = 'energy=' + str(np.round(energy, 10))
        header = 'Lattice=' + cell_str + ' ' + prop_str + ' ' + ener_str + ' pbc="T T T"\n'
        line += header

        # Collect atomic data: symbols, positions, masses, and forces
        sym = self.atom.get_chemical_symbols()
        mass = self.atom.get_masses()
        pos = self.atom.get_positions()
        forces = self.atom.get_forces()

        # Write one line per atom
        for i in range(num_atoms):
            atom_line = (
                '{:s} {:.10f} {:.10f} {:.10f} {:.10f} {:.10f} {:.10f} {:.10f}\n'
                .format(
                    sym[i],
                    pos[i, 0], pos[i, 1], pos[i, 2],
                    mass[i],
                    forces[i, 0], forces[i, 1], forces[i, 2]
                )
            )
            line += atom_line

        return line


if __name__ == '__main__':
    # Number of configurations to process for each dataset
    train_confs = 600
    val_confs = 200
    state = 'q_0_s_1'

    # Load the learned energy offset (intercept) from the PyTorch parameter file
    scale = torch.load('LJ_parameters.pth').numpy()[-1]

    # ------------------- Process training dataset -------------------
    combined_train_text = ''
    for i in range(train_confs):
        atom = next(extxyz.read_extxyz(open('./train_dataset/md_' + state + '.extxyz', 'r'), index=i))
        obj = scaled_energy_writer(atom, scale)
        combined_train_text += obj.converter()

    # Save the updated (scaled) training trajectory
    train_outfile = './train_dataset/md_' + state + '_scaled.extxyz'
    with open(train_outfile, 'w') as f:
        f.write(combined_train_text)

    # ------------------- Process validation dataset -------------------
    combined_val_text = ''
    for i in range(val_confs):
        atom = next(extxyz.read_extxyz(open('./validation_dataset/md_' + state + '.extxyz', 'r'), index=i))
        obj = scaled_energy_writer(atom, scale)
        combined_val_text += obj.converter()

    # Save the updated (scaled) validation trajectory
    val_outfile = './validation_dataset/md_' + state + '_scaled.extxyz'
    with open(val_outfile, 'w') as f:
        f.write(combined_val_text)

