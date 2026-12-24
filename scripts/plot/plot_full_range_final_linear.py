#!/usr/bin/python3

import os as _os, sys as _sys
_sys.path.insert(0, _os.path.abspath(_os.path.join(_os.path.dirname(__file__), '..')))
import _bootstrap  # noqa: E402,F401  (resolves ROOT/DATA, sys.path, MPLCONFIGDIR, cwd)
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import rcParams
OUT='out/figs_q2'
FONT=13.0
LW=1.15
rcParams.update({
    'font.family':'Times New Roman','mathtext.fontset':'cm','font.size':FONT,
    'axes.labelsize':FONT,'xtick.labelsize':FONT,'ytick.labelsize':FONT,
    'legend.fontsize':FONT,'axes.linewidth':LW,
    'xtick.major.width':LW,'ytick.major.width':LW,
    'xtick.major.size':4.0,'ytick.major.size':4.0,
    'xtick.minor.width':LW,'ytick.minor.width':LW,
    'xtick.minor.size':2.0,'ytick.minor.size':2.0,
    'pdf.fonttype':42,'ps.fonttype':42,
})
z=np.load(f'{OUT}/full_range_final.npz')
fig,axall=plt.subplots(4,1,figsize=(7.2,6.1),sharex=True,layout='constrained',
                       gridspec_kw={'height_ratios':[1,1,0.05,1]})
axall[2].axis('off')
axs=[axall[0],axall[1],axall[3]]
cols={0.1:'#1f6fbf',0.05:'#d62728'}
ls={0.1:'-',0.05:'--'}

def add_marks(ax):
    for T in (0.1,0.05):
        mu=z[f'mu_{T}']; bec=z[f'bec_{T}']; alF=z[f'alFrozen_{T}']; valid=z[f'valid_{T}']
        on=bec & valid
        if on.any():
            ax.axvline(mu[on][0], color=cols[T], ls='-', lw=1.1, alpha=0.35, zorder=1)
        mask=alF & valid
        if mask.any():
            ax.axvspan(mu[mask].min(), mu[mask].max(), color=cols[T],
                       alpha=0.14, lw=0, zorder=0)

def add_zero_line(ax):
    ax.axvline(0.0, color='black', ls='-', lw=1.0, zorder=2.5)

def style(ax):
    for sp in ax.spines.values():
        sp.set_linewidth(LW)
    ax.tick_params(direction='out', pad=4.0, length=4.0, width=LW)
    ax.tick_params(which='minor', direction='out', length=2.0, width=LW)

ax=axs[0]
for T in (0.1,0.05):
    mu=z[f'mu_{T}']; y=z[f'rho0norm_{T}']
    ax.plot(mu,y,ls=ls[T],color=cols[T],lw=1.35,label=rf'$T/E_F={T}$')
add_marks(ax)
add_zero_line(ax)
ax.set_ylim(-0.005,0.33)
ax.set_yticks([0.0,0.1,0.2,0.3])
ax.set_ylabel(r'$2\pi\rho_0/k_{F,n}^2$')
ax.legend(loc='upper left',frameon=True,fancybox=False,facecolor='white',
          edgecolor='0.35',framealpha=0.95,handlelength=1.2,handletextpad=0.4,
          labelspacing=0.2,borderpad=0.25)
style(ax)

ax=axs[1]
for T in (0.1,0.05):
    mu=z[f'mu_{T}']; y=z[f'N_{T}']
    ax.plot(mu,y,ls=ls[T],color=cols[T],lw=1.35)
add_marks(ax)
add_zero_line(ax)
ax.set_ylim(0,1.32)
ax.set_yticks([0.0,0.4,0.8,1.0,1.2])
ax.set_ylabel(r'$2\pi N_{\rm tot}(\mu_F)/k_{F,n}^2$')
ax.axhline(1.0,ls='--',color='0.35',lw=0.9)
for T in (0.1,0.05):
    mu=z[f'mu_{T}']; N=z[f'N_{T}']
    for i in range(len(mu)-1):
        if (np.isfinite(N[i]) and np.isfinite(N[i+1])
                and N[i] < 1.0 < N[i+1] and abs(N[i+1]-N[i]) < 0.05):
            mc=mu[i]+(1.0-N[i])*(mu[i+1]-mu[i])/(N[i+1]-N[i])
            ax.plot(mc,1.0,'o',color=cols[T],ms=9.0,mec='white',mew=0.6,zorder=5)
            break
style(ax)

ax=axs[2]
for T in (0.1,0.05):
    mu=z[f'mu_{T}']; y=z[f'ratio_{T}']
    ax.plot(mu,y,ls=ls[T],color=cols[T],lw=1.35)
add_marks(ax)
add_zero_line(ax)
ax.set_ylim(0,1.75)
ax.set_yticks([0.0,0.5,1.0,1.5])
ax.set_ylabel(r'$A_l\rho_0/(2Z_m m_F T)$')
ax.set_xlabel(r'$\mu_F/E_F$')
ax.set_xlim(-0.25,1.1)
ax.set_xticks([-0.25,0.0,0.25,0.5,0.75,1.0,1.1])
style(ax)

# region annotations ABOVE the upper edge of (c)
muB=z['mu_0.1']; becB=z['bec_0.1']; alB=z['alFrozen_0.1']; valB=z['valid_0.1']
x_bec=muB[becB & valB][0]
idx=np.where(alB & valB)[0]
e0=idx[0]
while e0+1 < len(muB) and (alB & valB)[e0+1]:
    e0 += 1
x_al0=muB[idx[0]]; x_al1=muB[e0]
xL=-0.25; xR=1.1
trans=ax.get_xaxis_transform()
y_arrow=1.025; y_text=1.055
blue=cols[0.1]
regions=[(xL,x_bec,r'Thermal'),
         (x_bec,x_al0,r'Precondensate'),
         (x_al0,x_al1,r'Vortices'),
         (x_al1,xR,r'Superfluidity')]
for x0,x1,lab in regions:
    ax.annotate('', xy=(x1,y_arrow), xytext=(x0,y_arrow),
                xycoords=trans, textcoords=trans, annotation_clip=False,
                arrowprops=dict(arrowstyle='<->', color=blue, lw=1.0,
                                shrinkA=0.0, shrinkB=0.0, mutation_scale=7))
    ax.text((x0+x1)/2.0, y_text, lab, transform=trans, color=blue,
            ha='center', va='bottom', fontsize=FONT, clip_on=False)
for xs in (xL, x_bec, x_al0, x_al1, xR):
    ax.plot([xs,xs], [y_arrow-0.025, y_arrow+0.025], transform=trans,
            color='#003399', lw=1.1, solid_capstyle='butt', zorder=6, clip_on=False)

fig.canvas.draw()
renderer=fig.canvas.get_renderer()
for ax,l in zip(axs,['(a)','(b)','(c)']):
    bb=ax.yaxis.label.get_window_extent(renderer)
    xc=(bb.x0+bb.x1)/2.0
    xa=ax.transAxes.inverted().transform((xc,bb.y0))[0]
    ax.text(xa,1.0,l,transform=ax.transAxes,ha='center',va='bottom',
            fontweight='bold',fontsize=FONT,clip_on=False)
fig.set_layout_engine('none')
pos=axs[2].get_position()
axs[2].set_position([pos.x0, pos.y0+0.035, pos.width, pos.height])
fig.savefig(f'{OUT}/N_vs_mu_x1.2_T010_T013_final_quantities_linear.pdf',bbox_inches='tight',pad_inches=0.02)
fig.savefig(f'{OUT}/N_vs_mu_x1.2_T010_T013_final_quantities_linear.png',dpi=300,bbox_inches='tight',pad_inches=0.02)
print('saved')
