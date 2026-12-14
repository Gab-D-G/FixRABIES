#!/usr/bin/env bash
# Build the mouseEPICOMMON templates by warping the mouseDSURQE ones onto the
# EPICOMMON template (0.15 mm), the RABIES --bold_only default common space.
#
# Usage:
#   scripts/make_epicommon_templates.sh EPICOMMON2DSURQE_DIR EPICOMMON_TEMPLATE
#
#   EPICOMMON2DSURQE_DIR  ANTs registration of EPICOMMON (moving) onto
#                         DSURQE (fixed); its inverse is applied here:
#                         atlas_reg0GenericAffine.mat and
#                         atlas_reg1InverseWarp.nii.gz
#   EPICOMMON_TEMPLATE    EPICOMMON_template.nii.gz (reference grid), e.g.
#                         ~/.local/share/rabies/EPICOMMON/EPICOMMON_atlas/
#
# Requires antsApplyTransforms on PATH and pyfix installed in the active
# Python. Writes to src/fixrabies/templates/mouseEPICOMMON/:
#   highres_pveseg.nii.gz           FixRABIES tissue labels (GenericLabel)
#   ica.nii.gz                      FixRABIES ICA networks, 4D (Linear)
#   sag_mask*.nii.gz                pyfix mouseDSURQE vessel masks (GenericLabel)
#
# The transform order below maps DSURQE onto EPICOMMON; it was checked by
# reproducing the RABIES EPICOMMON brain and WM masks from the DSURQE ones
# (Dice 1.000; the other order gives 0.75 and 0.17).
set -euo pipefail

if [ $# -ne 2 ]; then
  sed -n '2,14p' "$0" | sed 's/^# \{0,1\}//'
  exit 1
fi

XFM_DIR=$1
REF=$2
REPO=$(cd "$(dirname "$0")/.." && pwd)
SRC=$REPO/src/fixrabies/templates/mouseDSURQE
OUT=$REPO/src/fixrabies/templates/mouseEPICOMMON
PYFIX_MASKS=$(python -c "from pyfix import util; import os; print(os.path.dirname(util.get_mask('sag_mask0', 'mouseDSURQE')))")

warp() { # input output interpolation [extra args]
  antsApplyTransforms -d 3 -i "$1" -r "$REF" -n "$3" -u float "${@:4}" \
    -t "[$XFM_DIR/atlas_reg0GenericAffine.mat,1]" \
    -t "$XFM_DIR/atlas_reg1InverseWarp.nii.gz" \
    -o "$2"
}

mkdir -p "$OUT"
warp "$SRC/highres_pveseg.nii.gz" "$OUT/highres_pveseg.nii.gz" GenericLabel
warp "$SRC/ica.nii.gz" "$OUT/ica.nii.gz" Linear -e 3
for f in "$PYFIX_MASKS"/sag_mask*.nii.gz; do
  warp "$f" "$OUT/$(basename "$f")" GenericLabel
done
