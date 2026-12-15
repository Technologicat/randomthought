"""The package as a whole."""

import subprocess
import sys

import randomthought

def test_version():
    assert isinstance(randomthought.__version__, str) and randomthought.__version__

def test_imports_without_tensorflow():
    # In a fresh interpreter, since this one's test session may have imported anything by now.
    code = "import sys, randomthought; print('tensorflow' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert result.stdout.strip() == "False"

def reexported_modules():
    """The modules `randomthought/__init__.py` star-imports, read from its source."""
    import ast
    import pathlib
    tree = ast.parse(pathlib.Path(randomthought.__file__).read_text())
    return [node.module for node in tree.body
            if isinstance(node, ast.ImportFrom) and node.level == 1 and any(a.name == "*" for a in node.names)]

def collisions(modules):
    """Public names exported by more than one of `modules`, or equal to the name of any submodule."""
    import importlib
    import pkgutil
    submodules = {m.name for m in pkgutil.iter_modules(randomthought.__path__)}
    owners = {}
    for module in modules:
        for name in importlib.import_module(f"randomthought.{module}").__all__:
            owners.setdefault(name, []).append(module)
    return {name: ms for name, ms in owners.items() if len(ms) > 1 or name in submodules}

def test_reexported_names_do_not_collide():
    # A star import silently lets a later module's name replace an earlier one's, and a function named like a
    # submodule replaces the submodule as an attribute of the package, so that `import randomthought.x as m`
    # binds the function.
    modules = reexported_modules()
    assert "differentiate" in modules, "reading the re-exports from __init__.py found nothing to check"
    # Negative control: the legacy module, which is not re-exported, does collide.
    assert collisions(modules + ["differentiate_legacy"]), "the collision check cannot see a known collision"
    assert collisions(modules) == {}
