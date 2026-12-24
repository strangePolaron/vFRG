"""Shared path bootstrap for the tidied scripts/ tree.

Importing this module (from scripts/demo/, scripts/calc/, scripts/plot/ or
scripts/edge_search/) resolves every path against the workspace root, so no
script hardcodes an absolute location:

    ROOT       workspace root (the vFRG project directory)
    DATA       Results/phase100            (grid / scan data root)
    DATA_EDGE  Results/phase100/edge_search (Fig. 1 edge data)

It also puts the root and the sibling script folders on sys.path (so `import
sweep_grid_ext`, `import edge_lib`, `import bcs` ... resolve across folders),
sets a writable MPLCONFIGDIR, and chdir's to DATA so legacy relative "out/..."
paths keep working.
"""
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))          # .../scripts
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))           # workspace root
DATA = os.path.join(ROOT, "Results", "phase100")
DATA_EDGE = os.path.join(DATA, "edge_search")

for _p in (ROOT, SCRIPT_DIR,
           os.path.join(SCRIPT_DIR, "calc"),
           os.path.join(SCRIPT_DIR, "plot"),
           os.path.join(SCRIPT_DIR, "edge_search")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

os.environ.setdefault("MPLCONFIGDIR", os.path.join(ROOT, ".mplcache"))
os.makedirs(os.environ["MPLCONFIGDIR"], exist_ok=True)

if os.path.isdir(DATA):
    os.chdir(DATA)