import ast
import unittest
from pathlib import Path


class TrainingIndependenceTests(unittest.TestCase):
    def test_training_module_never_imports_fem(self):
        tree = ast.parse(Path("pde_pinn_elastic/src/train.py").read_text(encoding="utf-8"))
        imported = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported.extend(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                imported.append(node.module or "")
        self.assertFalse(any("fem" in name.lower() for name in imported), imported)


if __name__ == "__main__":
    unittest.main()
