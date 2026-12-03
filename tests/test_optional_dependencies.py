import importlib
import sys

import pytest


@pytest.fixture
def without_patch_denoise(monkeypatch):
    """Simulate an install without the optional [patch] extra."""

    for name in list(sys.modules):
        if name == "patch_denoise" or name.startswith("patch_denoise."):
            monkeypatch.delitem(sys.modules, name)
    # A None entry makes any `import patch_denoise...` raise ImportError.
    monkeypatch.setitem(sys.modules, "patch_denoise", None)
    for name in ("fixrabies.nodes.denoise_node", "fixrabies.workflows.prepare_wf"):
        monkeypatch.delitem(sys.modules, name, raising=False)


def test_prepare_workflow_imports_without_patch_denoise(without_patch_denoise):
    importlib.import_module("fixrabies.workflows.prepare_wf")


def test_denoise_node_explains_missing_patch_extra(without_patch_denoise):
    denoise_node = importlib.import_module("fixrabies.nodes.denoise_node")

    with pytest.raises(ImportError, match=r"fixrabies\[patch\]"):
        denoise_node.denoise_input_node({"method": "optimal-fro"})
