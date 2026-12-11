"""Check package/notebook/docs paths; optionally execute real offline notebook smoke cells."""

import argparse
import ast
import json
from pathlib import Path
import re
import subprocess

ROOT = Path(__file__).resolve().parents[1]
MODULE = re.compile(r"acr(\.[A-Za-z_]\w*)+")


def notebook_references(path):
    """Pinned REVISION plus acr modules and tools/ scripts referenced by a notebook."""
    revisions, modules, tools = [], set(), set()
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    for cell in doc["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.walk(ast.parse("".join(cell["source"]))):
            if (
                isinstance(node, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == "REVISION" for t in node.targets)
                and isinstance(node.value, ast.Constant)
            ):
                revisions.append(node.value.value)
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if MODULE.fullmatch(node.value):
                    modules.add(node.value)
                elif node.value.startswith("tools/") and node.value.endswith(".py"):
                    tools.add(node.value)
            elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
                if node.module.split(".")[0] == "acr":
                    modules.add(node.module)
            elif isinstance(node, ast.Import):
                modules.update(a.name for a in node.names if a.name.split(".")[0] == "acr")
    return revisions, modules, tools


def revision_files(revision):
    """Tracked paths at a local tag/commit, or None when it is not available locally."""
    result = subprocess.run(
        ["git", "ls-tree", "-r", "--name-only", revision + "^{commit}"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        return None
    return set(result.stdout.splitlines())


def module_present(module, files):
    base = "src/" + module.replace(".", "/")
    return base + ".py" in files or base + "/__init__.py" in files


def check_static():
    notebooks = []
    commands = set()
    links = 0
    pinned = {}
    unavailable = set()
    trees = {}
    for path in sorted((ROOT / "notebooks").rglob("*.ipynb")):
        revisions, modules, tools = notebook_references(path)
        if len(revisions) != 1:
            raise ValueError(f"Notebook must define exactly one REVISION: {path}")
        revision = revisions[0]
        if revision not in trees:
            trees[revision] = revision_files(revision)
        files = trees[revision]
        if files is None:
            # Tag not created/fetched yet: check the working tree it will be cut from.
            unavailable.add(revision)
            files = {
                p.relative_to(ROOT).as_posix()
                for folder in ("src", "tools")
                for p in (ROOT / folder).rglob("*")
                if p.is_file()
            }
        for module in sorted(modules):
            if not module_present(module, files):
                raise ValueError(f"Missing module {module} at {revision} for {path}")
        for tool in sorted(tools):
            if tool not in files:
                raise ValueError(f"Missing tool {tool} at {revision} for {path}")
        pinned[path.relative_to(ROOT).as_posix()] = revision
        doc = json.loads(path.read_text(encoding="utf-8"))
        for i, cell in enumerate(doc["cells"]):
            if cell["cell_type"] != "code":
                continue
            text = "".join(cell["source"])
            tree = ast.parse(text, filename=f"{path}:{i}")
            compile(tree, str(path), "exec")
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.List)
                    and node.elts
                    and ast.unparse(node.elts[0]) == "sys.executable"
                ):
                    for item in node.elts[1:]:
                        if isinstance(item, ast.Constant) and isinstance(item.value, str):
                            if item.value.startswith("src/acr/"):
                                raise ValueError(f"Legacy script CLI in {path}")
                            if item.value.startswith("acr."):
                                # Existence is checked above against the pinned revision.
                                commands.add(item.value)
        notebooks.append(path.relative_to(ROOT).as_posix())
    for path in [
        ROOT / "README.md",
        *(ROOT / "docs").rglob("*.md"),
        *(ROOT / "notebooks").rglob("*.md"),
    ]:
        for target in re.findall(r"\[[^\]]*\]\(([^)]+)\)", path.read_text(encoding="utf-8")):
            if target.startswith(("https:", "http:", "mailto:", "#")):
                continue
            if not (path.parent / target.split("#")[0]).exists():
                raise ValueError(f"Broken documentation link: {path}: {target}")
            links += 1

    def config_refs(value):
        if isinstance(value, dict):
            for key, item in value.items():
                if key.endswith("_config") and isinstance(item, str) and item.endswith(".json"):
                    if not (ROOT / item).is_file():
                        raise ValueError("Missing config " + item)
                config_refs(item)
        elif isinstance(value, list):
            for item in value:
                config_refs(item)

    configs = list((ROOT / "configs").rglob("*.json"))
    for path in configs:
        config_refs(json.loads(path.read_text(encoding="utf-8")))
    return dict(
        notebooks=notebooks,
        notebook_revisions=pinned,
        revisions_checked_in_working_tree=sorted(unavailable),
        code_cells_compile=True,
        notebook_cli_modules=sorted(commands),
        local_documentation_links=links,
        configs_checked=len(configs),
    )


def legacy_notebooks(paths):
    """Notebook -> REVISION for notebooks whose pinned commit is not the working tree's HEAD."""
    head = subprocess.run(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.strip()
    result = {}
    for path in paths:
        revisions, _, _ = notebook_references(path)
        if len(revisions) != 1:
            raise ValueError(f"Notebook must define exactly one REVISION: {path}")
        resolved = subprocess.run(
            ["git", "rev-parse", revisions[0] + "^{commit}"],
            cwd=ROOT,
            capture_output=True,
            text=True,
        )
        if resolved.returncode != 0 or resolved.stdout.strip() != head:
            result[path] = revisions[0]
    return result


def run_smoke(output):
    import hashlib
    import os
    import subprocess
    import sys
    import torch

    if output.exists():
        raise FileExistsError("Use a fresh smoke output directory")
    targets = [ROOT / "notebooks/p0/00_data_audit.ipynb"] + [
        next((ROOT / "notebooks/p2/guitarset").glob(prefix + "*.ipynb"))
        for prefix in ("02h", "02i", "02j", "02k")
    ]
    legacy = legacy_notebooks(targets)
    results = [
        dict(
            notebook=path.relative_to(ROOT).as_posix(),
            skipped=True,
            revision=revision,
            reason=(
                "Pinned to " + revision + ", not the working tree: its modules exist only at "
                "that tag. Not executed against main. Reproduce in a git worktree at the tag "
                "(docs/architecture/PROJECT_STRUCTURE.md, 'Reproducing a retired experiment')."
            ),
        )
        for path, revision in legacy.items()
    ]
    for item in results:
        print("SKIP legacy notebook:", item["notebook"], "pinned to", item["revision"], flush=True)
    if all(path in legacy for path in targets):
        return dict(
            checks=results,
            scope="Every smoke notebook is pinned to a legacy tag; nothing was executed.",
        )
    for name in ("annotation.zip", "audio_mono-mic.zip"):
        if not (ROOT / "data/raw/guitarset" / name).is_file():
            raise FileNotFoundError("Smoke checks require previously downloaded GuitarSet archives")
    output.mkdir(parents=True)
    original_cwd = Path.cwd()
    try:
        os.chdir(ROOT)
        # Execute the actual P0 code without IPython rendering, into a fresh output.
        path = targets[0]
        cell = next(c for c in json.loads(path.read_text())["cells"] if c["cell_type"] == "code")

        class P0Local(ast.NodeTransformer):
            def visit_ImportFrom(self, node):
                return None if node.module == "IPython.display" else node

            def visit_Expr(self, node):
                if (
                    isinstance(node.value, ast.Call)
                    and isinstance(node.value.func, ast.Name)
                    and node.value.func.id == "display"
                ):
                    return None
                return self.generic_visit(node)

            def visit_If(self, node):
                # The pinned-HEAD guard targets interactive use; smoke checks this checkout.
                if ast.unparse(node.test) == "head != pinned":
                    return None
                return self.generic_visit(node)

            def visit_Assign(self, node):
                if any(isinstance(t, ast.Name) and t.id == "output" for t in node.targets):
                    node.value = ast.Call(
                        func=ast.Name(id="Path", ctx=ast.Load()),
                        args=[ast.Constant(str(output / "p0"))],
                        keywords=[],
                    )
                return node

        if path not in legacy:
            tree = ast.fix_missing_locations(P0Local().visit(ast.parse("".join(cell["source"]))))
            os.chdir(path.parent)
            exec(compile(tree, str(path), "exec"), {})
            os.chdir(ROOT)
            results.append(
                dict(
                    notebook=path.relative_to(ROOT).as_posix(),
                    cells="audit, without IPython rendering",
                    passed=True,
                )
            )

        class LocalOutputs(ast.NodeTransformer):
            def __init__(self, folder):
                self.folder = folder

            def visit_Constant(self, node):
                if isinstance(node.value, str) and node.value.startswith("runs/"):
                    return ast.copy_location(
                        ast.Constant(str(self.folder / Path(node.value).name)), node
                    )
                return node

        for path in targets[1:]:
            if path in legacy:
                continue
            doc = json.loads(path.read_text(encoding="utf-8"))
            scope = dict(
                Path=Path,
                subprocess=subprocess,
                sys=sys,
                os=os,
                json=json,
                hashlib=hashlib,
                torch=torch,
                project=ROOT,
            )
            # Cells 2/3 are unchanged input/cache checks and real CPU smoke launches.
            # Clone, pip install, GPU training, plots and ZIP export are intentionally excluded.
            for index in (2, 3):
                source = "".join(doc["cells"][index]["source"])
                tree = ast.fix_missing_locations(
                    LocalOutputs(output / path.stem).visit(ast.parse(source))
                )
                exec(compile(tree, f"{path}:cell{index}", "exec"), scope)
            results.append(
                dict(notebook=path.relative_to(ROOT).as_posix(), cells=[2, 3], passed=True)
            )
    finally:
        os.chdir(original_cwd)
    return dict(
        checks=results,
        scope="Real local code-cell execution with installed dependencies and existing archives; fresh output paths. No remote clone/install, GUI rendering or full Kaggle GPU replay.",
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--output", type=Path, default=ROOT / "runs/refactor-validation/notebook-smoke")
    args = p.parse_args()
    report = check_static()
    if args.smoke:
        report["execution"] = run_smoke(args.output.resolve())
    target = ROOT / "runs/refactor-validation/notebook-checks.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
