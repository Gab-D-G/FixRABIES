from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from fixrabies.nodes.prepare_node import (
    SAG_MASKS,
    prepare_fix_scan,
    pyfix_mask_set,
    resample_templates,
)

IDENTITY = np.eye(4)


def _reference(path, shape=(62, 95, 48), voxel_size=0.2, origin=(-6.27, -8.19, -4.2)):
    # Same geometry as a RABIES commonspace template at 0.2 mm.
    affine = np.diag([voxel_size] * 3 + [1.0])
    affine[:3, 3] = origin
    nib.Nifti1Image(np.ones(shape, "float32"), affine).to_filename(path)
    return path


@pytest.mark.parametrize("species", ["mouseDSURQE", "mouseEPICOMMON"])
def test_resample_templates_puts_every_file_on_the_bold_grid(tmp_path, species):
    from pyfix import util

    reference = nib.load(_reference(tmp_path / "bg.nii.gz"))
    out_dir = Path(resample_templates(species, tmp_path / "bg.nii.gz", tmp_path / "t"))

    names = ["highres_pveseg", "ica"] + SAG_MASKS
    for name in names:
        image = nib.load(out_dir / f"{name}.nii.gz")
        assert image.shape[:3] == reference.shape
        assert np.allclose(image.affine, reference.affine)

    labels = nib.load(out_dir / "highres_pveseg.nii.gz").get_fdata()
    assert np.allclose(labels, np.round(labels))
    assert nib.load(out_dir / "ica.nii.gz").shape[3] == 18

    # pyfix reads its vessel masks from this folder (fix -s out_dir).
    for name in SAG_MASKS:
        assert Path(util.get_mask(name, str(out_dir))).parent == out_dir


def test_prepare_fix_scan_copies_templates_and_writes_identities(tmp_path):
    bg = _reference(tmp_path / "bg.nii.gz", shape=(4, 4, 4))
    bold = tmp_path / "bold.nii.gz"
    nib.Nifti1Image(np.zeros((4, 4, 4, 5), "float32"), np.eye(4)).to_filename(bold)
    pd.DataFrame({"Timepoint": range(5), "MeanFD": 0.0}).to_csv(tmp_path / "fd.csv", index=False)
    motion = pd.DataFrame(np.zeros((5, 6)), columns=[f"m{i}" for i in range(6)])
    motion.to_csv(tmp_path / "motion.csv")
    template_dir = tmp_path / "templates"
    template_dir.mkdir()
    for name in ("highres_pveseg.nii.gz", "ica.nii.gz"):
        (template_dir / name).write_bytes(name.encode())
    scan_info = {
        "bold_file": str(bold),
        "fd": str(tmp_path / "fd.csv"),
        "motion": str(tmp_path / "motion.csv"),
        "bg": str(bg),
        "highres": str(bg),
        "mask": str(bg),
        "tr": 1.0,
    }

    outdir, _ = prepare_fix_scan("sub-001", scan_info, tmp_path / "fix", {}, template_dir)

    reg = Path(outdir) / "reg"
    assert (reg / "standard.nii.gz").read_bytes() == Path(bg).read_bytes()
    assert (reg / "highres_pveseg.nii.gz").read_bytes() == b"highres_pveseg.nii.gz"
    assert (Path(outdir) / "ica.nii.gz").read_bytes() == b"ica.nii.gz"
    for mat in ("highres2example_func.mat", "standard2example_func.mat"):
        assert np.allclose(np.loadtxt(reg / mat), IDENTITY)


def test_epicommon_vessel_masks_come_from_fixrabies():
    assert Path(pyfix_mask_set("mouseEPICOMMON")).is_dir()


@pytest.mark.parametrize("species", ["mouseDSURQE", "mouseAIBS", "ratSIGMA"])
def test_other_species_use_pyfix_builtin_masks(species):
    assert pyfix_mask_set(species) == species
