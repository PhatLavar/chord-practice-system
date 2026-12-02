"""Notebook setup must expose a late editable install to its already running kernel."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]

# Pip/network/Git and ML libraries are isolated here. A separate real-pip reproducer
# records the same failure; these fast tests exercise each actual setup cell.
KERNEL = r"""
import ast
import importlib.util
import json
import os
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace

notebook, project, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
site_packages = project.parent / 'site-packages'
site_packages.mkdir(exist_ok=True)
sys.path.append(str(site_packages))
assert importlib.util.find_spec('acr') is None

fake_subprocess = ModuleType('subprocess')
def run(command, check):
    if 'pip' in command and '-e' in command:
        (site_packages / 'late-editable.pth').write_text(str(project / 'src') + '\n')
    return SimpleNamespace(returncode=0)
fake_subprocess.run = run
fake_subprocess.check_output = lambda *args, **kwargs: 'test-revision\n'
sys.modules['subprocess'] = fake_subprocess
for name in ('torch', 'numpy'):
    module = ModuleType(name)
    module.__version__ = 'test-version'
    if name == 'torch':
        module.cuda = SimpleNamespace(is_available=lambda: False)
    sys.modules[name] = module

document = json.loads(notebook.read_text(encoding='utf-8'))
source = next(''.join(cell['source']) for cell in document['cells']
              if cell['cell_type'] == 'code' and '"--no-deps"' in ''.join(cell['source']))
tree = ast.parse(source)
class LocalProject(ast.NodeTransformer):
    def visit_Assign(self, node):
        if any(isinstance(target, ast.Name) and target.id == 'project' for target in node.targets):
            node.value = ast.Call(func=ast.Name(id='Path', ctx=ast.Load()),
                                  args=[ast.Constant(str(project))], keywords=[])
        return self.generic_visit(node)
tree = LocalProject().visit(tree)
if mode == 'without-activation':
    tree.body = [node for node in tree.body if not (
        isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == 'addsitedir')]
tree = ast.fix_missing_locations(tree)
try:
    exec(compile(tree, str(notebook), 'exec'), {})
    from acr.training.btc import identity, validate_complete
except ModuleNotFoundError as error:
    if mode == 'without-activation' and error.name == 'acr':
        print('MISSING_AS_EXPECTED')
    else:
        raise
else:
    assert mode != 'without-activation', 'Control unexpectedly found acr'
    import acr
    assert Path(acr.__file__).resolve().is_relative_to((project / 'src').resolve())
    assert identity == 'fixture-identity' and validate_complete == 'fixture-validator'
    print('KERNEL_IMPORT_OK')
"""


class NotebookSetup(unittest.TestCase):
    def run_kernel(self, notebook, mode):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory) / "project"
            package = project / "src/acr/training"
            package.mkdir(parents=True)
            (package.parent / "__init__.py").write_text("", encoding="utf-8")
            (package / "__init__.py").write_text("", encoding="utf-8")
            (package / "btc.py").write_text(
                "identity = 'fixture-identity'\nvalidate_complete = 'fixture-validator'\n",
                encoding="utf-8",
            )
            return subprocess.run(
                [sys.executable, "-I", "-S", "-c", KERNEL, str(notebook), str(project), mode],
                capture_output=True,
                text=True,
                timeout=30,
            )

    def test_without_activation_reproduces_missing_package(self):
        result = self.run_kernel(
            ROOT / "notebooks/baselines/b01_btc_guitarset.ipynb", "without-activation"
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("MISSING_AS_EXPECTED", result.stdout)

    def test_all_editable_setup_cells_activate_the_running_kernel(self):
        notebooks = []
        for path in sorted((ROOT / "notebooks").rglob("*.ipynb")):
            document = json.loads(path.read_text(encoding="utf-8"))
            if any(
                cell["cell_type"] == "code" and '"--no-deps"' in "".join(cell["source"])
                for cell in document["cells"]
            ):
                notebooks.append(path)
        self.assertIn(ROOT / "notebooks/baselines/b01_btc_guitarset.ipynb", notebooks)

        for notebook in notebooks:
            with self.subTest(notebook=notebook.relative_to(ROOT)):
                result = self.run_kernel(notebook, "with-activation")
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertIn("KERNEL_IMPORT_OK", result.stdout)


if __name__ == "__main__":
    unittest.main()
