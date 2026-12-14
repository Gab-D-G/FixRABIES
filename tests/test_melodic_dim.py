import pytest

from fixrabies.cli import build_parser
from fixrabies.nodes.melodic import melodic_node

PREPARE = ["prepare", "-fix_dir", "/tmp/fix", "-preprocess_dir", "/tmp/rabies", "-tr", "1"]


def test_melodic_dim_defaults_to_automatic():
    assert build_parser().parse_args(PREPARE).melodic_dim == 0


def test_melodic_dim_is_parsed():
    assert build_parser().parse_args(PREPARE + ["-melodic_dim", "30"]).melodic_dim == 30


def test_melodic_dim_rejects_negative_values():
    with pytest.raises(SystemExit):
        build_parser().parse_args(PREPARE + ["-melodic_dim", "-1"])


def test_melodic_node_dimensionality(tmp_path):
    func = tmp_path / "func.nii.gz"
    func.touch()

    node = melodic_node()
    node.inputs.in_files = [str(func)]
    assert " -d " not in node.interface.cmdline

    node = melodic_node(dim=30)
    node.inputs.in_files = [str(func)]
    assert " -d 30 " in node.interface.cmdline


def test_prepare_workflow_passes_melodic_dim(tmp_path):
    from fixrabies.workflows.prepare_wf import create_prepare_fix_workflow

    scans = {"sub-001": {"bold_file": str(tmp_path / "bold.nii.gz")}}
    workflow = create_prepare_fix_workflow(
        scans=scans,
        fix_dir=tmp_path,
        patch_denoise={"apply": False},
        species="mouseDSURQE",
        melodic_dim=30,
    )
    assert workflow.get_node("melodic").inputs.dim == 30
