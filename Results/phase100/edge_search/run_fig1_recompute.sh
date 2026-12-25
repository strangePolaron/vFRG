#!/bin/bash
# Recompute the Fig.1 boundary data with the corrected bcs/fermion.py,
# replaying the same spec files (same x points, brackets, definitions).
set -e
cd "$(dirname "$0")"
PY=/Users/chenx825/Documents/vFRG/.venv/bin/python
export MPLCONFIGDIR=/Users/chenx825/Documents/vFRG/.mplconfig

$PY recompute_anchors_after_fix.py > /tmp/fig1_anchors_new.log 2>&1
echo "anchors done"
mv edge_hit_temperatures.npz edge_hit_temperatures_preZmfix.npz
mv edge_hit_temperatures_new.npz edge_hit_temperatures.npz
mv anchors_results.json anchors_results_preZmfix.json
$PY solve_anchors.py "$(cat spec_al_densify.json)" > /tmp/fig1_al_dens_new.log 2>&1
$PY solve_anchors.py "$(cat spec_al_retry.json)" >> /tmp/fig1_al_dens_new.log 2>&1
echo "al densify done"
$PY scan_curves.py --spec spec_densify2.json --out densify_results.json --procs 12 > /tmp/fig1_densify_new.log 2>&1
$PY scan_curves.py --spec spec_densify3.json --out densify3_results.json --procs 12 > /tmp/fig1_densify3_new.log 2>&1
$PY scan_curves.py --spec spec_green_fix.json --out green_fix_results.json --procs 12 > /tmp/fig1_green_new.log 2>&1
$PY scan_curves.py --spec spec_mu0.json --out mu0_results.json --procs 12 > /tmp/fig1_mu0_new.log 2>&1
$PY scan_curves.py --spec spec_mu0_hi2.json --out mu0_hi2_results.json --procs 12 > /tmp/fig1_mu0hi2_new.log 2>&1
echo "scan_curves done"
$PY assemble_dense_curves.py > /tmp/fig1_assemble_new.log 2>&1
$PY build_edge_hit_final.py > /tmp/fig1_build_new.log 2>&1
echo "fig1 rebuilt"
