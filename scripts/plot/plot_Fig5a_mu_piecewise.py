#!/usr/bin/env python3
"""Fig. 5(a) rebuilt from the Fig. 7_q2_withTc grid (final100_bcs_x30):
chemical potential map in the (x=log(k_F,n a_F), T/E_F) plane.

Piecewise units:
  mu_F < 0 : mu_F / epsilon_B   (red half of the colour bar, scale -0.5 .. 0)
  mu_F > 0 : mu_F / E_F         (blue half of the colour bar, scale 0 .. 1.0)
RdBu colour map is centred at mu_F = 0 (white).  Non-superfluid cells (val_c=0)
are white, as in Fig. 5(a).  Units are carried by two labels placed in the
middle of the negative and positive halves of the colour bar.
"""
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)

import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
from matplotlib.colors import Normalize
from matplotlib.lines import Line2D

HERE = _bootstrap.DATA
sys.path.insert(0, HERE)
import extract_panel_c_boundary as E

GRID = os.path.join(HERE, 'out', 'final100_bcs_x30', 'grid.npz')
OUT = os.path.join(HERE, 'out', 'fig-for-prep')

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
})

x, t, val_c, normal, st, bec, al = E.compute_val_c(GRID)
g = np.load(GRID)
mu = g['mu'][1].copy()                # mu_code = mu_F/2 in units of E_F
# refined roots for the two normal-phase points whose 100k-step root solve
# failed in the original grid (computed with max_ode_steps=300000, xtol=1e-9)
import json
_rp = os.path.join(HERE, 'edge_search', 'bad_points_refined.json')
if os.path.exists(_rp):
    for rec in json.load(open(_rp)):
        if rec.get('budget') == 300000:
            mu[rec['j'], rec['i']] = rec['mu']
C = 2.0 * (np.log(2.0) - np.euler_gamma)
epsB_over_EF = 2.0 * np.exp(C - 2.0 * x)[None, :]   # epsilon_B / E_F
muF_over_EF = 2.0 * mu
muF_over_epsB = muF_over_EF / epsB_over_EF

ALL_CELLS = '--all-cells' in sys.argv
finite_mu = np.isfinite(mu)
pos = val_c > 0                       # superfluid region of Fig.7(c)
# BKT boundary (highest superfluid temperature) per x column from the Fig.7(c) mask
t_bkt_top = np.array([t[pos[:, i]].max() if pos[:, i].any() else np.nan
                      for i in range(len(x))])
X_TC_END = 2.8434343434343434         # last x where the condensate density criterion is defined
above_bkt_tail = ((x[None, :] > X_TC_END) &
                  (t[:, None] > t_bkt_top[None, :]))
if ALL_CELLS:
    # include the normal phase where mu is finite, except the non-superfluid
    # pillar beyond x=2.843 above the BKT boundary (no condensate information there)
    mask = finite_mu & ~above_bkt_tail
else:
    mask = pos
# piecewise-normalised colour coordinate c in [-1, 1], zero at mu_F=0
c = np.where(muF_over_EF >= 0,
             np.clip(muF_over_EF / 1.0, 0.0, 1.0),
             np.clip(muF_over_epsB / 0.5, -1.0, 0.0))
cmap = plt.get_cmap('RdBu').copy()
cmap.set_bad('white')
Cmap = np.ma.masked_where(~mask, c)

data_tag = '_allphase' if ALL_CELLS else ''
np.savez(os.path.join(HERE, 'out', 'fig-for-prep', 'mu_piecewise_map' + data_tag + '.npz'),
         x=x, t=t, muF_over_EF=muF_over_EF, muF_over_epsB=muF_over_epsB,
         c=np.where(mask, c, np.nan), superfluid=pos, finite_mu=finite_mu,
         above_bkt_tail=above_bkt_tail)

FIGW, FIGH = 3.75, 2.55
fig = plt.figure(figsize=(FIGW, FIGH))
# Color bar moved 0.05 in closer to the unit labels; the main plot frame is
# widened rightwards so that the frame-to-colour-bar gap stays 0.075 in as before.
AX_LEFT_IN, AX_RIGHT_IN = 0.58125, 2.95625
CB_LEFT_IN, CB_W_IN = 3.03125, 0.1125
AX_BOT_IN, AX_H_IN = 0.39525, 2.04
ax = fig.add_axes([AX_LEFT_IN / FIGW, AX_BOT_IN / FIGH,
                   (AX_RIGHT_IN - AX_LEFT_IN) / FIGW, AX_H_IN / FIGH])
cax = fig.add_axes([CB_LEFT_IN / FIGW, AX_BOT_IN / FIGH,
                    CB_W_IN / FIGW, AX_H_IN / FIGH])

pcm = ax.pcolormesh(x, t, Cmap, shading='nearest', cmap=cmap,
                    norm=Normalize(vmin=-1.0, vmax=1.0), rasterized=True)
ax.set_xlim(x[0], x[-1])
ax.set_ylim(t[0] - 0.5 * (t[1] - t[0]), t[-1] + 0.5 * (t[1] - t[0]))
ax.set_xlabel(r'$\log(k_{F,n}a_F)$')
ax.set_ylabel(r'$T/E_F$')
ax.tick_params(direction='out')
ax.set_yticks([0.0, 0.05, 0.10, 0.15, 0.20])
ax.set_xticks([-1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0])

cb = fig.colorbar(pcm, cax=cax)
# colour coordinate ticks: negative half in mu_F/eps_B, positive half in mu_F/E_F
cb.set_ticks([-1.0, -0.5, 0.0, 0.5, 1.0])
cb.set_ticklabels([r'-0.5', r'-0.25', r'0', r'0.5', r'1.0'])
cb.ax.tick_params(direction='out', width=LW, length=TICK_LEN,
                  labelsize=FONT_PT, pad=1.5)
cb.outline.set_linewidth(LW)
# Unit labels centred on the negative (red) and positive (blue) halves,
# placed closer to the tick numbers.
LABEL_X_IN = 3.50
ys = [AX_BOT_IN + AX_H_IN * 0.25, AX_BOT_IN + AX_H_IN * 0.75]
lab_neg = fig.text(LABEL_X_IN / FIGW, ys[0] / FIGH, r'$\mu_F/\epsilon_B$',
                   rotation=90, ha='center', va='center', fontsize=FONT_PT)
lab_pos = fig.text(LABEL_X_IN / FIGW, ys[1] / FIGH, r'$\mu_F/E_F$',
                   rotation=90, ha='center', va='center', fontsize=FONT_PT)

# ---- bracket lines around the two unit labels -------------------------------
# horizontal separators at mu_F/eps_B = -0.5 (bar bottom), mu_F = 0 (bar mid)
# and mu_F/E_F = 1.0 (bar top), all centred on the shared label x position;
# vertical lines join each separator to the adjacent label, leaving a small
# white gap around the text so it stays readable.
fig.canvas.draw()
ren = fig.canvas.get_renderer()
dpi = fig.dpi
bb_neg = lab_neg.get_window_extent(ren)
bb_pos = lab_pos.get_window_extent(ren)
y0_in, y1_in = bb_neg.y0 / dpi, bb_pos.y1 / dpi
pad_in = 0.025                      # white space above/below each label
half_len_in = 0.075                 # horizontal cap half-length
x_line_in = 0.5 * (bb_neg.x0 + bb_neg.x1) / dpi
y_bottom = AX_BOT_IN
y_mid = AX_BOT_IN + 0.5 * AX_H_IN
y_top = AX_BOT_IN + AX_H_IN

def seg(x1, x2, y1, y2):
    ln = Line2D([x1 / FIGW, x2 / FIGW], [y1 / FIGH, y2 / FIGH],
                transform=fig.transFigure, color='black', lw=LW,
                solid_capstyle='butt', clip_on=False, zorder=20)
    fig.add_artist(ln)

# horizontal caps centered on the label x-centre
for yc in (y_bottom, y_mid, y_top):
    seg(x_line_in - half_len_in, x_line_in + half_len_in, yc, yc)
# vertical connectors for the negative label (between -0.5 and 0)
seg(x_line_in, x_line_in, y_bottom, bb_neg.y0 / dpi - pad_in)
seg(x_line_in, x_line_in, bb_neg.y1 / dpi + pad_in, y_mid)
# vertical connectors for the positive label (between 0 and 1.0)
seg(x_line_in, x_line_in, y_mid, bb_pos.y0 / dpi - pad_in)
seg(x_line_in, x_line_in, bb_pos.y1 / dpi + pad_in, y_top)

# BKT phase boundary (black contour of the Fig.7(c) superfluid mask)
if ALL_CELLS:
    bd = np.load(os.path.join(HERE, 'out', 'fig-for-prep', 'PanelC_phase_boundary.npz'))
    ct = bd['contour_0']
    ax.plot(ct[:, 0], ct[:, 1], '-', color='black', lw=1.05, zorder=10)

for ext in ('pdf', 'png'):
    p = os.path.join(OUT, 'Fig5a_mu_piecewise' + ('_allphase' if ALL_CELLS else '') + '.' + ext)
    fig.savefig(p, dpi=600 if ext == 'png' else None)
    print('wrote', p)
