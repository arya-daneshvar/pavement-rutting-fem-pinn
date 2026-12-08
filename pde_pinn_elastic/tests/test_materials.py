import unittest

import numpy as np
import torch

from pde_pinn_elastic.src.config import load_config
from pde_pinn_elastic.src.materials import stack_from_config


class MaterialAssignmentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stack = stack_from_config(load_config("pde_pinn_elastic/configs/three_layer_idealized_09_1803.yaml"))

    def test_every_representative_depth_has_correct_layer(self):
        depths = np.asarray([0.0, 0.1, 0.182999, 0.183, 0.30, 0.482999, 0.483, 1.0, 1.5])
        expected = np.asarray([0, 0, 0, 1, 1, 1, 2, 2, 2])
        np.testing.assert_array_equal(self.stack.layer_index(depths), expected)

    def test_exact_interfaces_are_deterministically_lower_sided(self):
        np.testing.assert_array_equal(self.stack.layer_index(self.stack.interfaces_m), [1, 2])

    def test_numpy_and_torch_property_functions_match(self):
        depths = np.linspace(0, 1.5, 101)
        E_np, nu_np = self.stack.properties_numpy(depths)
        E_t, nu_t = self.stack.properties_torch(torch.tensor(depths, dtype=torch.float64))
        np.testing.assert_allclose(E_t.numpy(), E_np)
        np.testing.assert_allclose(nu_t.numpy(), nu_np)

    def test_out_of_domain_depth_is_rejected(self):
        with self.assertRaises(ValueError):
            self.stack.layer_index(np.asarray([-1e-3, 0.2]))


if __name__ == "__main__":
    unittest.main()
