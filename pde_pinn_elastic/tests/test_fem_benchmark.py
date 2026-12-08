import unittest

from pde_pinn_elastic.src.config import load_config
from pde_pinn_elastic.src.fem_benchmark import solve
from pde_pinn_elastic.src.materials import stack_from_config


class FEMBenchmarkTests(unittest.TestCase):
    def test_independent_fem_force_balance(self):
        config = load_config("pde_pinn_elastic/configs/homogeneous_smoke.yaml")
        config["fem"] = {"nx": 30, "elements_per_layer": [12]}
        stack = stack_from_config(config)
        solution = solve(config, stack)
        self.assertLess(solution.free_residual_relative, 1e-9)
        self.assertLess(abs(solution.applied_load_n_per_m + solution.reaction_n_per_m)/solution.applied_load_n_per_m, 1e-9)


if __name__ == "__main__":
    unittest.main()
