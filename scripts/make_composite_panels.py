#!/usr/bin/python3
# /// script
# requires-python = ">=3.14"
# dependencies = ["matplotlib", "numpy", "scipy"]
# ///
"""Render the four flow panels at the sizes they occupy in the composed
figures, with an exact canvas (no tight cropping) so that 7 pt text stays
7 pt when placed in the composite.

  Results/composed/fig2/Fig2b.png, Fig2c.png   1.30 x 1.00 in
  Results/composed/fig3/Fig3c.png, Fig3d.png   1.70 x 1.42 in
"""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import rcParams

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_flow_panels as mfp  # noqa: E402


# The panel functions now save their exact canvas, so no monkeypatching is needed.

# Fig 2: (b) and (c) stacked in the right-hand column
mfp.PANEL_W, mfp.PANEL_H = 1.30, 1.00
mfp.OUTDIR = Path("Results/composed/fig2")
mfp.bec_panel(8.0, "Fig2b_BEC_normal_T0.1250", legend=True)
mfp.bec_panel(9.0, "Fig2c_BEC_superfluid_T0.1111", legend=False)

# Fig 3: (c) and (d)
mfp.PANEL_W, mfp.PANEL_H = 1.70, 1.42
mfp.OUTDIR = Path("Results/composed/fig3")
mfp.bcs_panel(60.0, "Fig3c_BCS_superfluid_T0.0333", legend=False)
mfp.bcs_panel(55.0, "Fig3d_BCS_normal_T0.0364", legend=True)
