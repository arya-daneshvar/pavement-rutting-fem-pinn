import ast
import unittest
from pathlib import Path

import torch
import yaml

from pde_pinn_elastic.interface_research.src.mechanics import equilibrium, fields
from pde_pinn_elastic.interface_research.src.models import TwoLayerPINN
from pde_pinn_elastic.interface_research.src.train import AugmentedLagrangian


CONFIG_PATH=Path("pde_pinn_elastic/interface_research/configs/dd_displacement_fixed.yaml")


class DomainDecompositionTests(unittest.TestCase):
    def config(self): return yaml.safe_load(CONFIG_PATH.read_text(encoding="utf-8"))

    def test_local_coordinates_share_physical_interface(self):
        config=self.config(); model=TwoLayerPINN(config).to(dtype=torch.float64)
        zi=config["geometry"]["interface_depth_m"]/config["scales"]["length_m"]
        points=torch.tensor([[-0.5,zi],[0.5,zi]],dtype=torch.float64)
        upper=model._input(points,0); lower=model._input(points,1)
        self.assertTrue(torch.allclose(upper[:,1],torch.ones(2,dtype=torch.float64)))
        self.assertTrue(torch.allclose(lower[:,1],-torch.ones(2,dtype=torch.float64)))

    def test_hard_bottom_and_lateral_rollers(self):
        config=self.config(); model=TwoLayerPINN(config).to(dtype=torch.float64)
        L=config["scales"]["length_m"]; W=config["geometry"]["width_m"]; H=config["geometry"]["depth_m"]
        bottom=torch.tensor([[0.2,H/L],[-0.6,H/L]],dtype=torch.float64)
        self.assertLess(float(torch.max(torch.abs(model.forward_layer(bottom,1)[:,:2])).detach()),1e-13)
        sides=torch.tensor([[-W/(2*L),0.1],[W/(2*L),0.8]],dtype=torch.float64)
        self.assertLess(float(torch.max(torch.abs(model.forward_layer(sides,0)[:,0])).detach()),1e-13)

    def test_shared_trace_exactly_enforces_displacement_continuity(self):
        config=self.config(); config["model"]["shared_trace"]=True
        model=TwoLayerPINN(config).to(dtype=torch.float64)
        zi=config["geometry"]["interface_depth_m"]/config["scales"]["length_m"]
        points=torch.tensor([[-0.7,zi],[0.0,zi],[0.8,zi]],dtype=torch.float64)
        jump=model.forward_layer(points,0)[:,:2]-model.forward_layer(points,1)[:,:2]
        self.assertLess(float(torch.max(torch.abs(jump)).detach()),1e-13)

    def test_mixed_form_has_explicit_stress_and_first_order_equilibrium(self):
        config=self.config(); config["model"]["formulation"]="mixed"
        model=TwoLayerPINN(config).to(dtype=torch.float64)
        points=torch.tensor([[0.1,0.05],[-0.2,0.1]],dtype=torch.float64,requires_grad=True)
        current=fields(model,points,0,config); residual=equilibrium(current)
        self.assertEqual(current.stress_star.shape,(2,3)); self.assertEqual(current.constitutive_residual.shape,(2,3)); self.assertEqual(residual.shape,(2,2))

    def test_augmented_lagrangian_penalty_is_bounded(self):
        config=self.config(); al=AugmentedLagrangian.create(config)
        residuals={key:torch.ones(10,dtype=torch.float64) for key in al.rho}
        for _ in range(50): al.update(residuals,0.9)
        self.assertTrue(all(value<=al.maximum_rho for value in al.rho.values()))
        self.assertTrue(all(abs(value)<=al.maximum_rho for value in al.multipliers.values()))

    def test_training_has_no_fem_import(self):
        tree=ast.parse(Path("pde_pinn_elastic/interface_research/src/train.py").read_text(encoding="utf-8")); modules=[]
        for node in ast.walk(tree):
            if isinstance(node,ast.Import): modules.extend(alias.name for alias in node.names)
            elif isinstance(node,ast.ImportFrom): modules.append(node.module or "")
        self.assertFalse(any("fem" in module.lower() for module in modules),modules)


if __name__=="__main__": unittest.main()
