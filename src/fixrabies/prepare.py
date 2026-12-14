import logging

logger = logging.getLogger("fixrabies.prepare")


def run_prepare(args):
    from fixrabies.interfaces.prepare_rabies import (
        prepare_rabies,
        validate_scans,
    )
    from fixrabies.nodes.prepare_node import resample_templates
    from fixrabies.workflows.prepare_wf import create_prepare_fix_workflow

    logger.info("Starting prepare")

    logger.debug(
        "Preprocess directory: %s",
        args.preprocess_dir,
    )
    logger.debug(
        "Fix directory: %s",
        args.fix_dir,
    )

    if args.preprocess_software != "rabies":
        raise ValueError(
            f"Unsupported preprocessing software: {args.preprocess_software}"
        )

    scans = prepare_rabies(args.preprocess_dir, args.tr)
    validate_scans(scans)

    # All scans of a RABIES commonspace run share one BOLD grid: resample the
    # species templates and pyfix vessel masks onto it once, up front.
    references = {scan["bg"] for scan in scans.values()}
    if len(references) != 1:
        raise ValueError(
            f"Expected one commonspace template for all scans, got: {sorted(references)}"
        )
    template_dir = resample_templates(
        species=args.species,
        reference_file=references.pop(),
        out_dir=args.fix_dir / "templates",
    )
    logger.info("Templates resampled onto the BOLD grid: %s", template_dir)

    workflow = create_prepare_fix_workflow(
        scans=scans,
        fix_dir=args.fix_dir,
        patch_denoise=args.patch_denoise,
        template_dir=template_dir,
        fd_threshold=args.FD_threshold,
        melodic_dim=args.melodic_dim,
    )
    nipype_args = args.nipype.copy()
    plugin = nipype_args.pop("plugin")
    workflow.run(plugin=plugin, plugin_args=nipype_args)

    logger.info("Finished prepare")
