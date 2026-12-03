import re
from pathlib import Path


def prepare_rabies(preprocess_dir, tr):
    """
    Returns

    {
        "sub-001_ses-01_run-1": {
            "bold_file": "...",
            "fd": "...",
            "motion": "...",
            "bg": "...",
            "highres": "...",
            "mask": "..."
        }
    }
    """

    preprocess_dir = Path(preprocess_dir).expanduser().resolve()

    assert (
        preprocess_dir.exists()
    ), f"Preprocessing directory does not exist: {preprocess_dir}"

    commonspace_bold_dir = preprocess_dir / "bold_datasink" / "commonspace_bold"

    # RABIES nests outputs as _scan_info*/_run_*/ when an anatomical scan is
    # used, but writes them directly under _scan_info*/ with --bold_only.
    bold_files = sorted(
        commonspace_bold_dir.glob("_scan_info*/_run_*/*_resampled.nii*")
    ) + sorted(commonspace_bold_dir.glob("_scan_info*/*_resampled.nii*"))

    assert len(bold_files) > 0, f"No bold_resampled files found in {preprocess_dir}"

    scans = {}

    for bold_file in bold_files:
        text = str(bold_file)

        entities = []

        for pattern in (
            r"sub-[^_/]+",
            r"ses-[^_/]+",
            r"task-[^_/]+",
            r"run-[^_/]+",
        ):
            match = re.search(pattern, text)
            if match:
                entities.append(match.group(0))

        scan_id = "_".join(entities)

        # _scan_info*/_run_* or _scan_info* (--bold_only); motion_datasink
        # mirrors the same nesting.
        scan_subdir = bold_file.parent.relative_to(commonspace_bold_dir).as_posix()

        fd_matches = list(
            preprocess_dir.glob(f"motion_datasink/FD_csv/{scan_subdir}/*.csv")
        )

        motion_matches = list(
            preprocess_dir.glob(
                f"motion_datasink/motion_params_csv/{scan_subdir}/*.csv"
            )
        )

        scans[scan_id] = {
            "bold_file": str(bold_file),
            "fd": str(fd_matches[0]) if fd_matches else None,
            "motion": str(motion_matches[0]) if motion_matches else None,
            "bg": str(
                preprocess_dir
                / "bold_datasink"
                / "commonspace_resampled_template"
                / "commonspace_template.nii.gz"
            ),
            "highres": str(
                preprocess_dir
                / "bold_datasink"
                / "commonspace_resampled_template"
                / "commonspace_template.nii.gz"
            ),
            "mask": str(
                preprocess_dir
                / "bold_datasink"
                / "commonspace_mask"
                / "commonspace_template_brain_mask_resampled.nii.gz"
            ),
            "tr": tr,
        }

    return scans


def validate_scans(scans):
    """
    Validate that all files referenced in the scans dict exist.

    Raises
    ------
    AssertionError
        If a required file is missing.
    """

    required_keys = [
        "bold_file",
        "fd",
        "motion",
        "bg",
        "highres",
        "mask",
    ]

    for scan_id, scan in scans.items():

        for key in required_keys:
            assert key in scan, f"{scan_id}: missing key '{key}'"

            assert scan[key] is not None, f"{scan_id}: '{key}' is None"

            path = Path(scan[key])

            assert path.exists(), f"{scan_id}: '{key}' does not exist\n" f"  {path}"

    return True
