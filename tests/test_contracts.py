import ast
import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def _parse(rel_path: str) -> ast.Module:
    return ast.parse((ROOT / rel_path).read_text(encoding="utf-8"))


def _find_method(tree: ast.Module, class_name: str, method_name: str) -> ast.FunctionDef:
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == method_name:
                    return item
    raise AssertionError(f"Method {class_name}.{method_name} not found")


class ContractTests(unittest.TestCase):
    def test_tick_uses_stim_tick_instruction(self):
        """Default.tick should emit STIM's canonical TICK instruction."""
        tree = _parse("default.py")
        tick_method = _find_method(tree, "Default", "tick")

        gate_call = None
        for stmt in ast.walk(tick_method):
            if (
                isinstance(stmt, ast.Call)
                and isinstance(stmt.func, ast.Name)
                and stmt.func.id == "Gate"
            ):
                gate_call = stmt
                break

        self.assertIsNotNone(gate_call, "Default.tick should instantiate a Gate")
        self.assertIsInstance(gate_call.args[0], ast.Constant)
        self.assertEqual(gate_call.args[0].value, "TICK")

    def test_random_loss_circuit_default_matches_interface(self):
        """Abstract interface and implementation should agree on known_location default."""
        abstract_src = (ROOT / "abstract.py").read_text(encoding="utf-8")
        default_src = (ROOT / "default.py").read_text(encoding="utf-8")

        abstract_match = re.search(
            r"def random_loss_circuit\(self, known_location=(True|False)\)",
            abstract_src,
        )
        default_match = re.search(
            r"def random_loss_circuit\(\s*self, known_location=(True|False)",
            default_src,
        )

        self.assertIsNotNone(abstract_match)
        self.assertIsNotNone(default_match)
        self.assertEqual(abstract_match.group(1), default_match.group(1))


if __name__ == "__main__":
    unittest.main()
