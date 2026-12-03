from nipype import Node
from nipype.interfaces.utility import Function


def _import_patch_denoise():
    """
    Import the optional patch-denoise bindings only when denoising is
    requested, so the rest of the workflow runs without the [patch] extra.
    """

    try:
        from patch_denoise.bindings.nipype import (
            NoiseStdMap,
            PatchDenoise,
        )
    except ImportError as error:
        raise ImportError(
            "Patch denoising requires the optional patch-denoise dependency. "
            'Install it with: pip install "fixrabies[patch]"'
        ) from error

    return PatchDenoise, NoiseStdMap


def save_filtered_func_data(
    input_file,
    scan_dir,
):
    """
    Save the denoised output into the
    FIX-compatible location.
    """

    import shutil
    from pathlib import Path

    output_file = (
        Path(scan_dir)
        / "filtered_func_data.nii.gz"
    )

    shutil.copyfile(
        input_file,
        output_file,
    )

    return str(output_file)


def denoise_input_node(
    patch_denoise,
):
    PatchDenoise, _ = _import_patch_denoise()

    node = Node(
        PatchDenoise(),
        name="patch_denoise",
    )

    node.inputs.method = (
        patch_denoise["method"]
    )

    node.inputs.patch_shape = (
        patch_denoise.get("patch_shape", [11, 11, 11, -1])
    )

    node.inputs.patch_overlap = (
        patch_denoise.get("patch_overlap", [5, 5, 5, -1])
    )

    node.inputs.mask_threshold = 1

    node.inputs.recombination = (
        "weighted"
    )

    return node


def noise_std_map_node():
    _, NoiseStdMap = _import_patch_denoise()

    node = Node(
        NoiseStdMap(),
        name="estimate_noise_std_map",
    )

    node.inputs.fft_scale = 100
    node.inputs.block_size = 3

    return node


def denoise_tofile_node():

    return Node(
        Function(
            input_names=[
                "input_file",
                "scan_dir",
            ],
            output_names=[
                "filtered_func_data",
            ],
            function=save_filtered_func_data,
        ),
        name="save_filtered_func",
    )
