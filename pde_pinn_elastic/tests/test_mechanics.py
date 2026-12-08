import unittest

import numpy as np
import torch

from pde_pinn_elastic.src.autodiff_mechanics import dimensional_fields, displacement_strain_stress
from pde_pinn_elastic.src.manufactured_solution import mechanics_identity_check
from pde_pinn_elastic.src.materials import ElasticLayer
from pde_pinn_elastic.src.nondimensional import Scales
from pde_pinn_elastic.src.config import load_config
from pde_pinn_elastic.src.network import build_network


class AffineModel(torch.nn.Module):
    def forward_layer(self, coordinates, layer_index=0):
        x, z = coordinates[:, 0:1], coordinates[:, 1:2]
        return torch.cat([0.2*x - 0.1*z, 0.03*x + 0.4*z], dim=1)


class MechanicsTests(unittest.TestCase):
    def test_manufactured_autodiff_identities(self):
        errors = mechanics_identity_check()
        self.assertLess(errors["strain_max_abs_error"], 1e-13)
        self.assertLess(errors["equilibrium_max_abs_error"], 1e-12)

    def test_dimensional_and_nondimensional_stress_match(self):
        scales = Scales.create(1.5, 700e3, 500e6)
        layer = ElasticLayer("test", 0.0, 1.5, 200e6, 0.3)
        points = torch.tensor([[0.1, 0.2], [-0.4, 0.7]], dtype=torch.float64, requires_grad=True)
        fields = displacement_strain_stress(AffineModel(), points, layer, scales)
        dimensional = dimensional_fields(fields, scales)
        factor = scales.displacement_m / scales.length_m
        exx, ezz, gamma = 0.2*factor, 0.4*factor, (-0.1+0.03)*factor
        lam, mu = layer.lame_pa
        expected = np.asarray([2*mu*exx+lam*(exx+ezz), 2*mu*ezz+lam*(exx+ezz), mu*gamma])
        np.testing.assert_allclose(dimensional["stress_pa"].detach().numpy(), np.tile(expected, (2, 1)), rtol=1e-13)

    def test_engineering_shear_convention(self):
        scales = Scales.create(1.0, 1e6, 200e6)
        layer = ElasticLayer("test", 0.0, 1.0, 200e6, 0.25)
        points = torch.tensor([[0.2, 0.4]], dtype=torch.float64, requires_grad=True)
        fields = displacement_strain_stress(AffineModel(), points, layer, scales)
        self.assertAlmostEqual(float(fields.gamma_xz.detach()), -0.07)
        E_hat = layer.E_pa/scales.modulus_pa
        mu_hat = E_hat/(2*(1+layer.nu))
        self.assertAlmostEqual(float(fields.txz.detach()), mu_hat*(-0.07))

    def test_hard_transform_enforces_symmetry_and_essential_boundaries(self):
        config = load_config("pde_pinn_elastic/configs/two_layer_smoke.yaml")
        model = build_network(config, 2).to(dtype=torch.float64)
        L = config["nondimensionalization"]["length_m"]
        W = config["geometry"]["width_m"]
        H = config["geometry"]["depth_m"]
        bottom = torch.tensor([[-0.4, H/L], [0.7, H/L]], dtype=torch.float64)
        self.assertLess(float(torch.max(torch.abs(model.forward_layer(bottom, 1))).detach()), 1e-14)
        sides = torch.tensor([[-W/(2*L), 0.4], [W/(2*L), 0.6]], dtype=torch.float64)
        self.assertLess(float(torch.max(torch.abs(model.forward_layer(sides, 0)[:, 0])).detach()), 1e-14)
        plus = torch.tensor([[0.3, 0.2]], dtype=torch.float64)
        minus = torch.tensor([[-0.3, 0.2]], dtype=torch.float64)
        up, um = model.forward_layer(plus, 0), model.forward_layer(minus, 0)
        self.assertAlmostEqual(float(up[0, 0].detach()), -float(um[0, 0].detach()), places=14)
        self.assertAlmostEqual(float(up[0, 1].detach()), float(um[0, 1].detach()), places=14)


if __name__ == "__main__":
    unittest.main()
