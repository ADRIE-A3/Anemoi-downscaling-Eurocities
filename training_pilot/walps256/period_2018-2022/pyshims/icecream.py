"""
icecream.py -- minimal stand-in for the `icecream` debug-print package.

Path: /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/pyshims/icecream.py
Why : anemoi-core ds-collab 8e465e5f, graphs/src/anemoi/graphs/edges/builders/cutoff.py:16
      does `from icecream import ic` (5 debug prints of cutoff radius etc.), but icecream is not
      a declared dependency and is not in anemoi-venv-20261125.sqsh -> ImportError.
      Instead of rebuilding the venv (D20: no in-place changes), this shim is put on PYTHONPATH
      for the det_201907 scripts/jobs only. Behaviour: like icecream, ic(x) prints
      "ic| <value>" to stderr and returns its argument(s).
Fix for next venv tag: add `icecream` to the pip install list (or ask upstream to drop the import).
"""
import sys


def ic(*args):
    print("ic|", *args, file=sys.stderr, flush=True)
    if not args:
        return None
    return args[0] if len(args) == 1 else args
