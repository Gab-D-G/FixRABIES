def prepare_fix_scan(
    scan_id,
    scan_info,
    fix_dir,
    patch_denoise,
    template_dir,
):
    """
    Build the FSL/FIX-style folder of one scan. All template-space files
    were already resampled onto the BOLD grid by resample_templates() into
    template_dir, so they are only copied here and every FSL matrix is an
    identity.
    """
    import shutil
    from pathlib import Path

    import nibabel as nib
    import pandas as pd

    outdir = Path(fix_dir) / "data" / scan_id

    mcdir = outdir / "mc"
    regdir = outdir / "reg"

    outdir.mkdir(parents=True, exist_ok=True)
    mcdir.mkdir(exist_ok=True)
    regdir.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # Copy files
    # ------------------------------------------------------------------
    filtered_func_data = outdir / "filtered_func_data.nii.gz"

    shutil.copyfile(
        scan_info["bold_file"],
        filtered_func_data,
    )

    shutil.copyfile(
        scan_info["fd"],
        outdir / "fd.csv",
    )

    shutil.copyfile(
        scan_info["bg"],
        outdir / "bg.nii.gz",
    )

    shutil.copyfile(
        scan_info["mask"],
        outdir / "mask.nii.gz",
    )

    shutil.copyfile(
        scan_info["highres"],
        regdir / "highres.nii.gz",
    )

    template_dir = Path(template_dir)

    shutil.copyfile(
        template_dir / "highres_pveseg.nii.gz",
        regdir / "highres_pveseg.nii.gz",
    )

    shutil.copyfile(
        template_dir / "ica.nii.gz",
        outdir / "ica.nii.gz",
    )

    # ------------------------------------------------------------------
    # Convert motion file
    # ------------------------------------------------------------------

    df = pd.read_csv(scan_info["motion"])

    motion = df.iloc[:, 1:7].astype("float64")

    motion.to_csv(
        mcdir / "prefiltered_func_data_mcf.par",
        sep="\t",
        header=False,
        index=False,
        float_format="%.10f",
    )

    # ----------------------------------------------------------
    # reg/standard.nii.gz + identity matrices
    # ----------------------------------------------------------

    # reg/standard is the template itself: pyfix then places its vessel
    # masks (already on the BOLD grid, in template_dir) with an identity,
    # instead of registering to FSL's human MNI152 brain.
    shutil.copyfile(
        scan_info["bg"],
        regdir / "standard.nii.gz",
    )

    for mat in ("highres2example_func.mat", "standard2example_func.mat"):
        with open(regdir / mat, "w", newline="\n") as f:
            f.write(
                "1  0  0  0  \n" "0  1  0  0  \n" "0  0  1  0  \n" "0  0  0  1  \n"
            )

    # ----------------------------------------------------------
    # design.fsf
    # ----------------------------------------------------------

    img = nib.load(scan_info["bold_file"])

    npts = img.shape[3]

    tr = scan_info["tr"]

    with open(outdir / "design.fsf", "w") as f:
        f.write(
            f"set fmri(tr) {tr}\n" f"set fmri(npts) {npts}\n" "set fmri(temphp_yn) 0\n"
        )

    return str(outdir), str(filtered_func_data)


def pyfix_mask_set(species):
    """
    Where to read a species' pyfix vessel masks (sag_mask*) from, in the form
    pyfix's util.get_mask accepts: the FixRABIES template folder when it
    ships them (e.g. mouseEPICOMMON), otherwise the name of pyfix's built-in
    mask set. Used by resample_templates().
    """

    from importlib.resources import files

    folder = files("fixrabies").joinpath("templates", species)
    if folder.joinpath("sag_mask0.nii.gz").is_file():
        return str(folder)
    return species


SAG_MASKS = ["sag_mask"] + [
    f"sag_mask{r}{suffix}" for r in range(4) for suffix in ("", "dil", "dil2")
]


def resample_templates(species, reference_file, out_dir):
    """
    Resample, once, every template-space file used downstream onto the BOLD
    grid (reference_file: the RABIES commonspace template at BOLD
    resolution), as RABIES does for its masks:

    - highres_pveseg.nii.gz (FixRABIES templates/<species>/, labels: nearest)
    - ica.nii.gz (FixRABIES templates/<species>/, nearest as before)
    - sag_mask*.nii.gz, pyfix's vessel masks (linear, matching the trilinear
      interpolation pyfix applies itself; pyfix uses their values as weights)

    out_dir is then also passed to pyfix as its mask set (fix -s out_dir).
    """

    from importlib.resources import as_file, files
    from pathlib import Path

    from nilearn.image import resample_to_img
    from pyfix import util as pyfix_util

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    source = files("fixrabies").joinpath("templates", species)
    for name in ("highres_pveseg.nii.gz", "ica.nii.gz"):
        with as_file(source.joinpath(name)) as template_file:
            resample_to_img(
                str(template_file),
                str(reference_file),
                interpolation="nearest",
            ).to_filename(out_dir / name)

    mask_set = pyfix_mask_set(species)
    for name in SAG_MASKS:
        resample_to_img(
            pyfix_util.get_mask(name, mask_set),
            str(reference_file),
            interpolation="linear",
        ).to_filename(out_dir / f"{name}.nii.gz")

    return str(out_dir)


def censor_frames_by_fd(filtered_func_data, scan_dir, fd_threshold):
    from pathlib import Path

    import nibabel as nib
    import numpy as np
    import pandas as pd

    scan_dir = Path(scan_dir)
    fd_file = scan_dir / "fd.csv"
    motion_file = scan_dir / "mc" / "prefiltered_func_data_mcf.par"
    fd_data = pd.read_csv(fd_file)
    if "MeanFD" not in fd_data:
        raise ValueError(f"Missing MeanFD column in: {fd_file}")
    if fd_threshold < 0:
        raise ValueError(
            f"FD_threshold must be greater than or equal to 0, got {fd_threshold}"
        )

    image = nib.load(filtered_func_data)
    image_data = image.get_fdata(dtype="float32")
    if image_data.ndim != 4:
        raise ValueError(f"Prepared functional image is not 4D: {filtered_func_data}")
    if len(fd_data) != image_data.shape[3]:
        raise ValueError(
            "FD rows and functional-image volumes must match, got "
            f"{len(fd_data)} and {image_data.shape[3]}"
        )
    motion_data = pd.read_csv(motion_file, sep="\t", header=None)
    if len(motion_data) != image_data.shape[3]:
        raise ValueError(
            "Motion rows and functional-image volumes must match, got "
            f"{len(motion_data)} and {image_data.shape[3]}"
        )

    fd_selection = (
        fd_data["MeanFD"].to_numpy() > fd_threshold
        if fd_threshold > 0
        else np.zeros(len(fd_data), dtype=bool)
    )
    kept_volumes = np.flatnonzero(~fd_selection)
    if not len(kept_volumes):
        raise ValueError(
            f"FD_threshold {fd_threshold} excludes every volume in {scan_dir}"
        )

    prepare_exclude = fd_data.copy()
    prepare_exclude.insert(0, "Frame", np.arange(len(fd_data)))
    prepare_exclude["FD_selection"] = fd_selection.astype(int)
    prepare_exclude.to_csv(scan_dir / "prepare_exclude.csv", index=False)
    fd_data.loc[~fd_selection].to_csv(fd_file, index=False)
    motion_data.loc[~fd_selection].to_csv(
        motion_file,
        sep="\t",
        header=False,
        index=False,
        float_format="%.10f",
    )

    output_file = Path(filtered_func_data)
    nib.Nifti1Image(
        image_data[..., kept_volumes],
        image.affine,
        image.header,
    ).to_filename(output_file)
    design_file = scan_dir / "design.fsf"
    if design_file.is_file():
        design_file.write_text(
            "\n".join(
                (
                    f"set fmri(npts) {len(kept_volumes)}"
                    if line.startswith("set fmri(npts)")
                    else line
                )
                for line in design_file.read_text(encoding="utf-8").splitlines()
            )
            + "\n",
            encoding="utf-8",
        )

    return str(output_file)


def get_scan_info(scan_id, scans):
    return scans[scan_id]


def get_bold_file(scan_info):
    return scan_info["bold_file"]
