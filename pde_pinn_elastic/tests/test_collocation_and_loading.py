import unittest

import numpy as np

from pde_pinn_elastic.src.boundary_conditions import exact_cosine_load_n_per_m, numerical_applied_load_n_per_m
from pde_pinn_elastic.src.collocation import generate_collocation
from pde_pinn_elastic.src.config import load_config
from pde_pinn_elastic.src.materials import stack_from_config
from pde_pinn_elastic.src.nondimensional import Scales


class CollocationLoadingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_config("pde_pinn_elastic/configs/three_layer_idealized_09_1803.yaml")
        cls.stack = stack_from_config(cls.config)
        cls.scales = Scales.from_config(cls.config)

    def test_cosine_pressure_integral(self):
        exact = exact_cosine_load_n_per_m(self.config["loading"])
        numerical = numerical_applied_load_n_per_m(self.config["loading"])
        self.assertAlmostEqual(numerical/exact, 1.0, places=8)

    def test_interior_points_exclude_interfaces(self):
        points = generate_collocation(self.config, self.stack, self.scales, seed=1)
        epsilon = self.config["interfaces"]["epsilon_m"]
        for layer_points in points.interior:
            z = layer_points[:, 1] * self.scales.length_m
            for interface in self.stack.interfaces_m:
                self.assertTrue(np.all(np.abs(z-interface) >= epsilon*0.999))

    def test_interface_points_are_one_sided_pairs(self):
        points = generate_collocation(self.config, self.stack, self.scales, seed=2)
        epsilon = self.config["interfaces"]["epsilon_m"]
        for interface, minus, plus in zip(self.stack.interfaces_m, points.interfaces_minus, points.interfaces_plus):
            self.assertTrue(np.allclose(minus[:, 1]*self.scales.length_m, interface-epsilon))
            self.assertTrue(np.allclose(plus[:, 1]*self.scales.length_m, interface+epsilon))
            np.testing.assert_allclose(minus[:, 0], plus[:, 0])


if __name__ == "__main__":
    unittest.main()
