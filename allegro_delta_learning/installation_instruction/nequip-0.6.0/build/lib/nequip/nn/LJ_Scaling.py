from typing import Sequence, List, Union, Optional

import torch

from e3nn.util.jit import compile_mode

from nequip.data import AtomicDataDict
from nequip.nn import GraphModuleMixin
from nequip.utils import dtype_from_name

@compile_mode("script")
class LJshift(torch.nn.Module):
    default_dtype: torch.dtype

    def __init__(
        self,
        model: GraphModuleMixin,
        coef_file : str = '',
        default_dtype: Optional[str] = None,
        ):
        
        super().__init__()
        self.model = model
        self.default_dtype = dtype_from_name(
            torch.get_default_dtype() if default_dtype is None else default_dtype
        )
        coef = torch.load(coef_file).to(dtype=self.default_dtype)
        self.register_buffer("coef", coef)

    def forward(self, data: AtomicDataDict.Type) -> AtomicDataDict.Type:
        data = self.model(data)

        if not self.training:
            data = self.LJ_unscaling(data)

        return data
    
    @torch.jit.export
    def LJ_scaling(self,data: AtomicDataDict.Type) -> AtomicDataDict.Type:
        data = data.copy()
        data = AtomicDataDict.with_edge_vectors(data, with_lengths=True)
        edge_lengths = data["edge_lengths"]
        coef = self.coef.to(edge_lengths.device)

        energy_repulsion = 1/(edge_lengths**12)
        force_repulsion = -12/(edge_lengths**14)[:,None]* data["edge_vectors"]
        energy_attraction = -1/(edge_lengths**6)
        force_attraction = 6/(edge_lengths**8)[:,None]* data["edge_vectors"]

        index = data["atom_types"][data['edge_index'][0,:]] + data["atom_types"][data['edge_index'][1,:]]
        indices =  data['edge_index'][0,:]
        forces = coef[index]*force_repulsion + coef[index+3]*force_attraction
        output_size = [int(indices.max().item() + 1), forces.size(1)]
        output = torch.zeros(output_size, dtype=forces.dtype).to(edge_lengths.device)
        LJ_force = output.scatter_add(0, indices.unsqueeze(-1).expand_as(forces), forces)

        energies = coef[index]*energy_repulsion[:,None] + coef[index+3]*energy_attraction[:,None]
        output_size = [int(indices.max().item() + 1), energies.size(1)]
        output = torch.zeros(output_size, dtype=energies.dtype).to(edge_lengths.device)
        LJ_energy_per_atom = output.scatter_add(0, indices.unsqueeze(-1).expand_as(energies), energies/2)

        indices =  data["batch"]
        output_size = [int(indices.max().item() + 1), LJ_energy_per_atom.size(1)]
        output = torch.zeros(output_size, dtype=LJ_energy_per_atom.dtype).to(edge_lengths.device)
        LJ_energy = output.scatter_add(0, indices.unsqueeze(-1).expand_as(LJ_energy_per_atom), LJ_energy_per_atom)

        data["forces"] = data["forces"] - LJ_force
        data["total_energy"] = data["total_energy"] - LJ_energy

        return data

    @torch.jit.export
    def LJ_unscaling(self,data: AtomicDataDict.Type) -> AtomicDataDict.Type:
        #data = data.copy()
        edge_lengths = data["edge_lengths"]
        coef = self.coef.to(edge_lengths.device)

        energy_repulsion = 1/(edge_lengths**12)
        force_repulsion = -12/(edge_lengths**14)[:,None]* data["edge_vectors"]
        energy_attraction = -1/(edge_lengths**6)
        force_attraction = 6/(edge_lengths**8)[:,None]* data["edge_vectors"]

        index = data["atom_types"][data['edge_index'][0,:]] + data["atom_types"][data['edge_index'][1,:]]
        indices =  data['edge_index'][0,:]
        new_index = index+torch.tensor(3).expand(index.shape).to(index.device)
        if "batch" in data:
            forces = coef[index]*force_repulsion + coef[index+3]*force_attraction
        else:
            forces = coef[index][:,None]*force_repulsion + coef[new_index][:,None]*force_attraction
        
        output_size = [int(data['edge_index'].max().item() + 1), forces.size(1)]
        output = torch.zeros(output_size, dtype=forces.dtype).to(edge_lengths.device)
        LJ_force = output.scatter_add(0, indices.unsqueeze(-1).expand_as(forces), forces)

        if "batch" in data:
            energies = coef[index]*energy_repulsion[:,None] + coef[index+3]*energy_attraction[:,None]
            energies = energies/2
        else:
            energies = coef[index][:,None]*energy_repulsion[:,None] + coef[new_index][:,None]*energy_attraction[:,None]
            energies = energies/torch.tensor(2).expand(energies.shape).to(energies.device)
        
        output_size = [int(data['edge_index'].max().item() + 1), energies.size(1)]
        output = torch.zeros(output_size, dtype=energies.dtype).to(edge_lengths.device)
        LJ_energy_per_atom = output.scatter_add(0, indices.unsqueeze(-1).expand_as(energies), energies)

        if "batch" in data:
            indices =  data["batch"]
            output_size = [int(indices.max().item() + 1), LJ_energy_per_atom.size(1)]
            output = torch.zeros(output_size, dtype=LJ_energy_per_atom.dtype).to(edge_lengths.device)
            LJ_energy = output.scatter_add(0, indices.unsqueeze(-1).expand_as(LJ_energy_per_atom), LJ_energy_per_atom)
        else:
            LJ_energy = torch.sum(LJ_energy_per_atom,dim=0)

        data["forces"] = data["forces"] + LJ_force
        data["total_energy"] = data["total_energy"] + LJ_energy
        data["atomic_energy"] = data["atomic_energy"] + LJ_energy_per_atom 


        return data



