"""Notebook setup must expose a late editable install to its already running kernel."""

import importlib.util
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
LEGACY = "legacy/pre-refactor-2026-12-11"
S2A = "exp/s2a-pseudo-labels-v1"
AUX = "exp/aux-audit-v1"
AUX11 = "exp/aux-audit-v1.1"
AUX2 = "exp/aux-audit-v2"
FAUX = "exp/f-aux-v1"
FAUX2 = "exp/f-aux-v2"
FLEN = "exp/f-len-v1"
FLEN2 = "exp/f-len-v2"
FAAM = "exp/f-aam-v1"
FRWC = "exp/f-rwc-v1"
FMIX = "exp/f-mix-v1"
FPOP = "exp/f-pop-v1"
# Experiment tags are cut by the main session on the commit that pins their notebook.
PENDING_TAGS = {S2A, AUX, AUX11, AUX2, FAUX, FAUX2, FLEN, FLEN2, FAAM, FRWC, FMIX, FPOP}
EXPECTED_REVISIONS = {
    "notebooks/student/s02a_pseudo_labels.ipynb": S2A,
    "notebooks/auxaudit/a01_aux_nnls_probe.ipynb": AUX,
    "notebooks/auxaudit/a02_aux_nnls_probe_v1_1.ipynb": AUX11,
    "notebooks/auxaudit/a03_aux_nnls_probe_v2.ipynb": AUX2,
    "notebooks/teachers/t02_f_aux.ipynb": FAUX,
    "notebooks/teachers/t03_f_aux_confirm.ipynb": FAUX2,
    "notebooks/teachers/t04_f_len.ipynb": FLEN,
    "notebooks/teachers/t05_f_len_16k.ipynb": FLEN2,
    "notebooks/teachers/t06_f_aam.ipynb": FAAM,
    "notebooks/teachers/t07_f_rwc.ipynb": FRWC,
    "notebooks/teachers/t08_f_mix.ipynb": FMIX,
    "notebooks/teachers/t09_f_pop.ipynb": FPOP,
}

# tests/ has no __init__.py, so a regular `tests` package elsewhere on sys.path (as on
# Kaggle) shadows it and dotted names fail to import. Notebooks must use discovery.
DOTTED_UNITTEST = re.compile(r"\bunittest\b[^\]]*?\btests\.\w")
# a01 has this defect, but PhatLavar decided to keep it unchanged as the superseded v1 record.
DOTTED_UNITTEST_EXEMPT = {"notebooks/auxaudit/a01_aux_nnls_probe.ipynb"}


def load_verify_structure():
    spec = importlib.util.spec_from_file_location(
        "verify_structure", ROOT / "tools/verify_structure.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def tag_exists(tag):
    result = subprocess.run(
        ["git", "rev-parse", "--verify", "--quiet", tag + "^{commit}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    return result.returncode == 0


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
commands = []
def run(command, check):
    commands.append([str(part) for part in command])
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
    assert not any('pull' in command for command in commands), commands
    git = [command for command in commands if command[0] == 'git']
    fetch = git.index(['git', 'fetch', '--tags', 'origin'])
    checkout = [i for i, command in enumerate(git) if command[:3] == ['git', 'checkout', '--detach']]
    assert len(checkout) == 1 and checkout[0] > fetch, git
    print('PINNED', git[checkout[0]][3])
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
                expected = EXPECTED_REVISIONS.get(notebook.relative_to(ROOT).as_posix(), LEGACY)
                self.assertIn("PINNED " + expected, result.stdout)


class NotebookPinning(unittest.TestCase):
    """Every notebook runs code from a fixed Git tag, never from moving main."""

    @classmethod
    def setUpClass(cls):
        cls.verify = load_verify_structure()
        cls.notebooks = sorted((ROOT / "notebooks").rglob("*.ipynb"))

    def test_every_notebook_defines_the_expected_revision(self):
        self.assertEqual(len(self.notebooks), 51)
        for notebook in self.notebooks:
            relative = notebook.relative_to(ROOT).as_posix()
            with self.subTest(notebook=relative):
                revisions, _, _ = self.verify.notebook_references(notebook)
                self.assertEqual(revisions, [EXPECTED_REVISIONS.get(relative, LEGACY)])
                text = notebook.read_text(encoding="utf-8")
                self.assertNotIn('\\"pull\\"', text)

    def test_notebooks_run_unittest_by_discovery(self):
        dotted = 'run([sys.executable, "-m", "unittest", "tests.test_x"], check=True)'
        discover = 'run([sys.executable, "-m", "unittest", "discover", "-s", "tests"])'
        self.assertRegex(dotted, DOTTED_UNITTEST)
        self.assertNotRegex(discover, DOTTED_UNITTEST)
        for notebook in self.notebooks:
            relative = notebook.relative_to(ROOT).as_posix()
            if relative in DOTTED_UNITTEST_EXEMPT:
                continue
            document = json.loads(notebook.read_text(encoding="utf-8"))
            for index, cell in enumerate(document["cells"]):
                if cell["cell_type"] == "code":
                    with self.subTest(notebook=relative, cell=index):
                        self.assertNotRegex("".join(cell["source"]), DOTTED_UNITTEST)

    def test_pinned_tags_exist_locally(self):
        tags = {self.verify.notebook_references(n)[0][0] for n in self.notebooks}
        self.assertEqual(tags, {LEGACY, *PENDING_TAGS})
        for tag in sorted(tags):
            with self.subTest(tag=tag):
                if tag in PENDING_TAGS and not tag_exists(tag):
                    self.skipTest(f"{tag} not created yet; main session tags the pinning commit")
                self.assertTrue(tag_exists(tag), tag)

    def test_referenced_modules_and_tools_exist_at_pinned_tag(self):
        trees = {}
        for notebook in self.notebooks:
            relative = notebook.relative_to(ROOT).as_posix()
            revisions, modules, tools = self.verify.notebook_references(notebook)
            revision = revisions[0]
            with self.subTest(notebook=relative, revision=revision):
                if revision not in trees:
                    trees[revision] = self.verify.revision_files(revision)
                files = trees[revision]
                if files is None and revision in PENDING_TAGS:
                    self.skipTest(f"{revision} not created yet; cannot list its tree")
                self.assertIsNotNone(files, revision)
                if relative.startswith("notebooks/p0/"):
                    self.assertIn("acr.data.billboard.audit", modules)
                else:
                    self.assertIn("acr", modules)
                for module in sorted(modules):
                    self.assertTrue(self.verify.module_present(module, files), module)
                for tool in sorted(tools):
                    self.assertIn(tool, files)

    def test_reference_extraction_and_tree_lookup_known_answer(self):
        with tempfile.TemporaryDirectory() as directory:
            notebook = Path(directory) / "n.ipynb"
            source = (
                'REVISION = "tag/x"\n'
                "import acr.training.btc\n"
                "from acr.data import chroma\n"
                'run([sys.executable, "-m", "acr.experiments.s2a", "--stage", "train"])\n'
                'run([sys.executable, "tools/probe.py"])\n'
                'name = f"acr.training.{kind}"\n'
            )
            notebook.write_text(
                json.dumps(dict(cells=[dict(cell_type="code", source=[source])])),
                encoding="utf-8",
            )
            revisions, modules, tools = self.verify.notebook_references(notebook)
        self.assertEqual(revisions, ["tag/x"])
        self.assertEqual(modules, {"acr.training.btc", "acr.data", "acr.experiments.s2a"})
        self.assertEqual(tools, {"tools/probe.py"})
        files = {"src/acr/data/__init__.py", "src/acr/experiments/s2a.py"}
        self.assertTrue(self.verify.module_present("acr.data", files))
        self.assertTrue(self.verify.module_present("acr.experiments.s2a", files))
        self.assertFalse(self.verify.module_present("acr.training.btc", files))
        self.assertIsNone(self.verify.revision_files("no-such-tag/never-created"))
        legacy = self.verify.revision_files(LEGACY)
        self.assertIn("src/acr/training/btc.py", legacy)
        self.assertIn("tools/verify_structure.py", legacy)


if __name__ == "__main__":
    unittest.main()
