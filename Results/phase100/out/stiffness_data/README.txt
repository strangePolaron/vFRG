Fig. 7 panel (c) inputs: real stiffness
====================================
grid        : /Users/chenx825/Documents/vFRG/Results/phase100/out/final100_bcs_q2_warm/grid.npz
physics     : git 9dc2fc5
sweep       : sweep_grid_warm_q2.py, warm two-stage, no Gorkov, Zm on
grid extent : x in [-1.5000, 2.0000] (nx=100), T/E_F in [0.000100, 0.225000] (ny=100)
rho_0 source: grid;  Z_m source: grid.zmv
units       : m_F = 1, k_F = 1, E_F = 1/2, n_tot = k_F^2/(2 pi) = 1/(2 pi)
columns     : al = A_l = FinalRhoSF(); rho0 = Key.RHO at the end of the
              BEC flow; zm = Zm (frozen in the condensed phase);
              value = A_l rho0 / (Zm m_F n_tot);
              value2 = 2 A_l rho0 / (Zm n_tot) = 2 rho_s/(Zm n_tot)
              (the quantity plotted in panel (c); m_F = 1 in these units)
cell classes: st 0 ok | 2 no density root (al, rho0 not usable)
              st -1 column absent; bec 1 = BEC branch reached
mask rule   : st = 2 above the column's highest T with st==0, bec==1 and
              al > 0 is the normal phase -> 0 in value_plot/value2_plot
              (measured al == 0 must not raise that ceiling)

cells with stiffness data: 3566
value range [0.0057, 4.5925], median 0.6311, p90 2.468
status counts: [0, 5521, 0, 4479, 0, 0, 0, 0] (-1 offset)

provenance note
---------------
The 100x100 sweep ran 17:56-19:31 local; its worker pool was forked at 18:01, i.e.
on commit f654440.  Commit 9dc2fc5 ("tiny correction", 19:04) changed only the
OuterBCSFermion default efSwitch True->False (bcs/fermion.py:96), which BCSAction
immediately overrides (bcs/bcs_action.py:33 sets self.efSwitch = False and :54
assigns it to self.bcsFer), so it has no effect on these cells.  The grid is
therefore valid for the current HEAD.

flow_state_keys.npz  (map_state_keys.py, 66 s for 5340 cells)
------------------------------------------------------------
Endpoint of every RG state key, re-run at the stored mu for cells with
st == 0 and bec == 1 (5340 cells; shape (ny, nx) like grid.npz):
  eb ef g h dfac rhoF Zm nthrm rho avv all iota g1  + t_end, status
g_k is the bosonic coupling at the end of the BEC flow (log(Lambda/k) = t_end);
g1 = y_k the vortex fugacity; rho = rho_{0,k}, all = A_l, Zm = Z_m.
Self-check: rho0 and Zm match the grid exactly; A_l matches on the 3566 cells
with status == 0.  The other 1774 cells (status == 1, event-terminated) have
A_l == 0 in the grid because FinalRhoSF() returns 0 for them; their raw last
state value (a few 1e-3) is what "all" stores - apply the same rule
(A_l = 0 if status != 0) when using this file.
g spans 0.045 .. 1638.5 over the converged cells.

healing_length.npz  (save_healing_length.py)
--------------------------------------------
xi = (2 m_eff g rho_0 A_v)^(-1/2), m_eff = m_b Z_m = 2 m_F Z_m, the endpoint
healLength() of bcs/quantum.py.  Units 1/k_F (k_F = 1), so xi is k_F xi.
  xi      superfluid cells only (flow status == 0, A_l > 0), NaN elsewhere
  xi_all  all converged flows (status 0 and 1)
  status  0 converged | 1 event-terminated | -9 no flow
  g, rho0, avv, zm  the four inputs
k_F xi on the 3566 superfluid cells: 0.879 .. 6.232, median 1.454, p90 3.45.
It is what panel (e) of Fig7_q2.pdf plots (grey = not superfluid).

zm_filled.npz  (fill_zm.py, 2104 s for 4660 missing cells)
-----------------------------------------------------------
Fills the grey cells of panel (e): in the normal phase dev(mu) = sqrt(N/n_tot)-1
does not cross zero continuously (N jumps across n_tot at the switch to the
condensate branch), so the sweep marked them st=2.  Fill rule: for each missing
cell take mu* = argmin_mu |dev(mu)| (closest approach, 33-point scan near the
neighbour mu then 33-point refinement), run the flow there and record Zm
(BEC branch value if becShift, else the thermal-flow value); the 181 cells with
st=0 & bec=0 use their stored mu.
  zm_all  (100x100)  sweep zmv where present, filled elsewhere  -> 10000/10000
  zm_new, mu_new, dev_new, bec_new, al_new   the filled part
Quality: |dev| at the chosen mu: median 0.093, p10 0.009, p90 0.384;
only 181 fills are true roots (|dev| < 1e-4), 490 have |dev| < 0.01.
zm_all range 0.0285 .. 2.657; 126 filled cells exceed 1 (x 0.27-0.66,
T 0.17-0.22, thermal branch, |dev| < 0.1).  Panel (e) of Fig7_q2.pdf reads
zm_all (colour range 0-3).

fix_zm_gt1.py  (408 s for the 511 cells with Zm > 1+1e-6)
----------------------------------------------------------
Those 511 filled cells had Zm > 1 because the nearest-approach rule landed on the
thermal branch just below the jump of dev(mu) (e.g. x=0.6212, T=0.1728:
mu=-0.0274, Zm=1.509).  Corrected: scan mu, keep only flows on the condensate
branch (becShift == 1) -- the branch of the neighbouring rows -- take the
smallest |dev| there, record Zm.  Example: x=0.6212 T=0.1728 -> mu=+0.3813,
Zm=0.5118.  After the fix zm_all spans 0.0285 .. 1.00001 (1.000004 and 1.000011
in two cells, round-off); 3828 of the 4660 filled cells are on the condensate
branch, 832 thermal.  zm_all in this file is the corrected field.
