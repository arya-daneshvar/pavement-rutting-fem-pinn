from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import qmc


def sobol(n: int, dimensions: int, seed: int) -> np.ndarray:
    if n <= 0:
        return np.empty((0, dimensions))
    sampler = qmc.Sobol(dimensions, scramble=True, seed=seed)
    return sampler.random_base2(int(math.ceil(math.log2(n))))[:n]


def focused_x(n: int, seed: int, width: float, half_contact: float) -> np.ndarray:
    values = sobol(n, 1, seed)[:, 0]
    portions = np.arange(n) % 4
    output = np.empty(n)
    output[portions == 0] = -width/2 + width*values[portions == 0]
    output[portions == 1] = -3*half_contact + 6*half_contact*values[portions == 1]
    edge = np.where((np.arange(n) // 4) % 2 == 0, -half_contact, half_contact)
    output[portions == 2] = edge[portions == 2] + half_contact*0.3*(2*values[portions == 2]-1)
    output[portions == 3] = -width/2 + width*values[portions == 3]
    return np.clip(output, -width/2, width/2)


@dataclass
class Points:
    interior: tuple[np.ndarray, np.ndarray]
    loaded: np.ndarray
    unloaded: np.ndarray
    bottom: np.ndarray
    sides: tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]]
    interface: np.ndarray
    force_bottom: np.ndarray
    force_left: np.ndarray
    force_right: np.ndarray

    def save(self, path: Path, seed: int):
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path, seed=seed, interior_upper=self.interior[0], interior_lower=self.interior[1],
            loaded=self.loaded, unloaded=self.unloaded, bottom=self.bottom,
            left_upper=self.sides[0][0], left_lower=self.sides[0][1],
            right_upper=self.sides[1][0], right_lower=self.sides[1][1],
            interface=self.interface, force_bottom=self.force_bottom,
            force_left=self.force_left, force_right=self.force_right,
        )


def generate(config: dict, seed: int, *, validation: bool = False) -> Points:
    group = config["collocation"]["validation" if validation else "train"]
    geometry = config["geometry"]
    L = float(config["scales"]["length_m"])
    width = float(geometry["width_m"]); depth = float(geometry["depth_m"]); interface = float(geometry["interface_depth_m"])
    half = float(config["loading"]["contact_half_width_m"]); margin = float(config["interface"]["pde_margin_m"])
    interiors=[]
    for layer,(top,bottom) in enumerate(((0.0,interface),(interface,depth))):
        n=int(group["interior_per_layer"]); uv=sobol(n,2,seed+10*layer)
        x=focused_x(n,seed+10*layer+1,width,half)
        usable_top=top+margin; usable_bottom=bottom-margin
        z=usable_top+(usable_bottom-usable_top)*uv[:,1]
        # A quadratic half-sample clusters near the material interface/load.
        if layer == 0:
            z[::2]=usable_top+(usable_bottom-usable_top)*np.square(uv[::2,1])
        else:
            z[::2]=usable_top+(usable_bottom-usable_top)*(1-np.square(1-uv[::2,1]))
        interiors.append(np.column_stack([x,z])/L)
    n_surface=int(group["surface"]); xl=-half+2*half*sobol(n_surface,1,seed+30)[:,0]
    loaded=np.column_stack([xl,np.zeros(n_surface)])/L
    n_left=n_surface//2; xu=np.concatenate([-width/2+(width/2-half)*sobol(n_left,1,seed+31)[:,0], half+(width/2-half)*sobol(n_surface-n_left,1,seed+32)[:,0]])
    unloaded=np.column_stack([xu,np.zeros(n_surface)])/L
    n_boundary=int(group["boundary"]); xb=-width/2+width*sobol(n_boundary,1,seed+33)[:,0]
    bottom=np.column_stack([xb,np.full(n_boundary,depth)])/L
    side_sets=[]
    for side_index,xside in enumerate((-width/2,width/2)):
        layer_sets=[]
        for layer,(top,zbottom) in enumerate(((0.0,interface),(interface,depth))):
            z=top+(zbottom-top)*sobol(n_boundary,1,seed+40+side_index*4+layer)[:,0]
            layer_sets.append(np.column_stack([np.full(n_boundary,xside),z])/L)
        side_sets.append(tuple(layer_sets))
    ni=int(group["interface"]); xi=focused_x(ni,seed+60,width,half); interface_points=np.column_stack([xi,np.full(ni,interface)])/L
    nf=int(group["force"]); xf=np.linspace(-width/2,width/2,nf); zf=np.linspace(0,depth,nf)
    return Points(tuple(interiors),loaded,unloaded,bottom,tuple(side_sets),interface_points,
                  np.column_stack([xf,np.full(nf,depth)])/L,
                  np.column_stack([np.full(nf,-width/2),zf])/L,
                  np.column_stack([np.full(nf,width/2),zf])/L)
