#!/usr/bin/env python3
"""Final single-panel edge-hit temperature diagram.
Style follows Fig1.pdf in 2D_BEC_BCS_transition-Final (Fig1 script):
Times New Roman 7 pt, linewidth 0.5, tick length 2.0, width 3.40 in.
Background shading (zorder 0, transparent, lines/data on top):
  above green Maxwell T_M                  -> light red
  between blue T_Al (square data) and green -> gray
  between blue T_Al and dotted original Tc -> light red
  between original Tc and black phase boundary -> light blue
  between black phase boundary and T=0     -> dark blue
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)

import os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.patches import Polygon

HERE = _bootstrap.DATA_EDGE
PREP = os.path.normpath(os.path.join(HERE, '..', 'out', 'fig-for-prep'))

FONT_PT = 7.0
LW = 0.5
TICK_LEN = 2.0
rcParams.update({
    "font.family": "Times New Roman", "font.size": FONT_PT,
    "mathtext.fontset": "cm", "axes.linewidth": LW,
    "xtick.major.width": LW, "ytick.major.width": LW,
    "xtick.major.size": TICK_LEN, "ytick.major.size": TICK_LEN,
    "xtick.labelsize": FONT_PT, "ytick.labelsize": FONT_PT,
    "axes.labelsize": FONT_PT, "figure.dpi": 600,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "hatch.linewidth": 0.6,
})

d = np.load(os.path.join(HERE, 'edge_hit_temperatures_dense.npz'))
x = d['x']; Ta = d['T_Al']; Tb = d['T_bec']; Tm = d['T_maxwell']; Tmu = d['T_mu0']
ma = np.isfinite(Ta); mb = np.isfinite(Tb); mg = np.isfinite(Tm); mm = np.isfinite(Tmu)
old = np.load(os.path.join(HERE, '..', 'out', 'figs_q2', 'Tc_localmin_x35.npz'))
ox, oT = old['x'], old['Tc']
om = np.isfinite(oT)
bd = np.load(os.path.join(HERE, '..', 'out', 'fig-for-prep', 'PanelC_phase_boundary.npz'))
bx = bd['x']; Tlow = bd['T_low']; Tre = bd['T_reenter']; Tup = bd['T_top']

# common fine x grid for fills
XLO, XHI = -1.5, 3.0          # frame limits = data range
xf = np.unique(np.concatenate([np.linspace(XLO, XHI, 1600),
                              [-0.25, float(ox[om][-1])]]))
# boundary curves are continued as constants beyond the data range so that
# the fills run to the frame edges instead of stopping at the last data point
Ta_f = np.interp(xf, x[ma], Ta[ma])              # np.interp clamps at both ends
Tm_f = np.interp(xf, x[mg], Tm[mg], left=np.nan, right=np.nan)
Tb_f = np.interp(xf, x[mb], Tb[mb], left=np.nan, right=np.nan)
To_f = np.interp(xf, ox[om], oT[om], left=np.nan, right=np.nan)
To_bx = np.interp(bx, ox[om], oT[om], left=np.nan, right=np.nan)

# --- background shading (zorder 0) ---
light_red = '#f2a6a6'
gray = '#9e9e9e'
light_blue = '#9fc5e8'
dark_blue = '#1f3a6e'
light_green = '#b7e1b0'
top = 0.62

# Axes box sized for a 3.40 x 2.55 in figure (Fig. 1 size).  Left margin
# leaves room for the y tick labels and the y-axis title; the top margin
# leaves room for a legend stacked inside the upper-right corner.
fig = plt.figure(figsize=(3.40, 2.55))
ax = fig.add_axes([0.150, 0.150, 0.830, 0.815])
ax.tick_params(pad=1.5, width=LW)
for sp in ax.spines.values():
    sp.set_linewidth(LW)

# The Fig.7(c) phase boundary is multivalued.  Fill the light-blue normal
# region below old Tc first, then overlay the exact dark-blue superfluid
# pieces from the Fig.7(c) mask (main region + upper reentrant lobe).
m_blue = np.isfinite(To_f)
To_ext = np.interp(xf, ox[om], oT[om], left=oT[om][0], right=oT[om][-1])
m_blue = np.ones_like(xf, dtype=bool)
ax.fill_between(xf, 0.0, To_ext, where=m_blue, color=light_blue, alpha=0.55,
                lw=0, zorder=0, interpolate=True)
tt = bd['t']; pos = bd['superfluid'].astype(float)
# The grid ends at x=3.0 (cell centre); carry the last column to the frame edge
# so the dark-blue region is not cut short of the axis.
dx = float(bx[1] - bx[0])
# pad the mask to the frame edges with the edge columns (many cells wide so
# that contourf has room; the constant columns reproduce the edge value)
npad_l = int(np.ceil((bx[0] - XLO) / dx)) + 1
npad_r = int(np.ceil((XHI - bx[-1]) / dx)) + 1
bx_ext = np.concatenate([bx[0] - dx * np.arange(npad_l, 0, -1), bx,
                         bx[-1] + dx * np.arange(1, npad_r + 1)])
pos_ext = np.concatenate([np.repeat(pos[:, :1], npad_l, axis=1), pos,
                          np.repeat(pos[:, -1:], npad_r, axis=1)], axis=1)
cs_fill = ax.contourf(bx_ext, tt, pos_ext, levels=[0.5, 1.5], colors=[dark_blue],
                      alpha=1.0, zorder=1, antialiased=False)
# seam guard: a hairline of the same dark blue along the contour so that
# antialiasing between adjacent filled cells cannot expose the light blue
ax.plot(bd['contour_0'][:, 0], bd['contour_0'][:, 1], '-', color=dark_blue,
        lw=0.9, zorder=1, solid_capstyle='round', solid_joinstyle='round')
# Disjoint translucent bands above the QC (original Tc) top, top->bottom:
#   above red T_bec            -> light red  (Thermal gas)
#   red T_bec <-> green T_M    -> gray       (Precondensate (PC))
#   green T_M <-> blue T_Al    -> hatched    (new band)
#   blue T_Al <-> QC top       -> light red  (Thermal gas)
# Where red/green are absent (x < -0.25) everything above the blue T_Al line
# is light red as well.
# blue T_Al <-> QC top : Thermal gas
ax.fill_between(xf, To_ext, Ta_f, color=light_red, alpha=0.40,
                lw=0, zorder=0, interpolate=True)
# above red T_bec : Thermal gas (only where the red curve exists)
ax.fill_between(xf, Tb_f, top, where=np.isfinite(Tb_f), color=light_red,
                alpha=0.40, lw=0, zorder=0, interpolate=True)
# red <-> green : Quantum depletion, solid gray
m_B = np.isfinite(Tm_f) & np.isfinite(Tb_f) & (Tb_f > Tm_f)
ax.fill_between(xf, Tm_f, Tb_f, where=m_B, color=gray, alpha=0.40,
                lw=0, zorder=0, interpolate=True)
# green <-> red Depletion boundary : hatched band over a light-red (Thermal
# gas) background.  Built as an explicit closed polygon so the hatch covers
# the entire band.  Where the green curve is absent (x < -0.25) the band
# continues from the red Depletion boundary up to the frame top, so no
# un-hatched wedge is left above the red curve at the left end.
hatch_hi = np.where(np.isfinite(Tm_f), Tm_f, top)
m_C = np.isfinite(Ta_f) & (hatch_hi > Ta_f)
xs = xf[m_C]; lo = Ta_f[m_C]; hi = hatch_hi[m_C]
verts = np.column_stack([np.concatenate([xs, xs[::-1]]),
                         np.concatenate([lo, hi[::-1]])])
ax.add_patch(Polygon(verts, closed=True, facecolor=light_red, alpha=0.40,
                     edgecolor='none', lw=0, zorder=0))
ax.add_patch(Polygon(verts, closed=True, facecolor='none',
                     hatch='////', edgecolor='#b05a50', lw=0, zorder=0))

# --- curves and data on top ---
ax.plot(bd['contour_0'][:, 0], bd['contour_0'][:, 1], '-', color='k', lw=1.05,
        zorder=5, label=r'BKT boundary')
ax.plot(ox[om], oT[om], ':', color='#2f6fb0', lw=1.0, marker='o', ms=1.8,
        mfc='#2f6fb0', mec='none', zorder=4, label=r'QC jump')
ax.plot(x[ma], Ta[ma], '-s', color='#c23b22', lw=1.0, ms=2.4, mfc='#c23b22',
        mec='white', mew=0.25, zorder=6, label=r'PC emergence')
# second red curve shares the legend entry: drawn unlabeled, same style
ax.plot(x[mb], Tb[mb], '-s', color='#c23b22', lw=1.0, ms=2.4, mfc='#c23b22',
        mec='white', mew=0.25, zorder=6, label='_nolegend_')
ax.plot(x[mg], Tm[mg], '-D', color='#2c8c3c', lw=1.0, ms=2.2, mfc='#2c8c3c', mec='white',
        mew=0.25, zorder=6, label=r'Thermal-PC boundary')

from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D
from matplotlib.legend_handler import HandlerBase


class NullHandler(HandlerBase):
    """empty legend cell (spacer that pushes the region column down)"""
    def create_artists(self, legend, orig_handle, xdescent, ydescent,
                       width, height, fontsize, trans):
        r = Rectangle(xy=(0, 0), width=0, height=0, facecolor='none',
                      edgecolor='none', transform=trans)
        r.set_visible(False)
        return [r]


class CenteredPatchHandler(HandlerBase):
    """draw the colour square as a square centred on the Line2D sample:
    same height as the line-sample box, centred horizontally in the handle box"""
    def create_artists(self, legend, orig_handle, xdescent, ydescent,
                       width, height, fontsize, trans):
        size = height
        x = xdescent + 0.5 * (width - size)
        y = ydescent
        return [Rectangle(xy=(x, y), width=size, height=size,
                          facecolor=orig_handle.get_facecolor(),
                          edgecolor=orig_handle.get_edgecolor(),
                          hatch=orig_handle.get_hatch(), transform=trans)]


region_handles = [
    Patch(facecolor=light_red, edgecolor='none', label=r'Thermal gas'),
    Patch(facecolor=gray, edgecolor='none', label=r'Precondensate'),
    Patch(facecolor=light_red, hatch='////', edgecolor='#b05a50',
          label=r'PC metastable'),
    Patch(facecolor=light_blue, edgecolor='none', label=r'Vortices phase'),
    Patch(facecolor=dark_blue, edgecolor='none', label=r'Superfluid'),
]

ax.set_xlim(XLO, XHI)
ax.set_ylim(0.0, 0.6)
ax.set_xlabel(r'$\log(k_{F,n}a_F)$')
ax.set_ylabel(r'$T/E_F$')

# ---- one legend, single column, INSIDE the axes at the upper right.  The
#      block is 9 rows (5 lines + gap + 4 patches).  With a white
#      background it covers the curves that pass under it, so it is placed
#      above the plotted data instead: the axes are 72 % of the figure
#      height and the legend occupies the strip above the frame.
h, lab = ax.get_legend_handles_labels()   # BKT, QC jump, PC emergence, Thermal-PC boundary
order = [0, 1, 2, 3]
line_handles = [h[i] for i in order]
line_labels = [lab[i] for i in order]
blank = Line2D([], [], linestyle='none', marker='None')
# regions on top of the line entries, single column
handles = region_handles + [blank] + line_handles
labels = [p.get_label() for p in region_handles] + [None] + line_labels

# single column, right-aligned, inside the axes.  The x-range is widened so
# that the whole nine-row block sits in the blank strip right of the data.
leg = ax.legend(handles, labels, fontsize=6.2, frameon=False,
                 loc='upper right', ncol=1, handlelength=1.6,
                 handletextpad=0.32, labelspacing=0.04,
                 borderaxespad=0.10,
                 handler_map={blank: NullHandler(), Patch: CenteredPatchHandler()})
for txt, lb in zip(leg.get_texts(), labels):
    if lb is None:
        txt.set_visible(False)

for ext in ('pdf', 'png'):
    out = os.path.join(HERE, 'edge_hit_temperatures.' + ext)
    fig.savefig(out, dpi=600 if ext == 'png' else None)
    print('wrote', out)
# copy to fig-for-prep (same name used there)
for ext in ('pdf', 'png'):
    out = os.path.join(PREP, 'edge_hit_temperatures.' + ext)
    fig.savefig(out, dpi=600 if ext == 'png' else None)
    print('wrote', out)
