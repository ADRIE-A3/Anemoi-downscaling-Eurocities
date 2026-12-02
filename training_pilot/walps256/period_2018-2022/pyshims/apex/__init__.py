"""
apex/__init__.py -- stub that makes `import apex` fail cleanly with ImportError.

Path: /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/pyshims/apex/__init__.py   (pyshims is first on PYTHONPATH for det_201907 runs)
Why : the venv's timm 1.0.31 (needed by anemoi-training only for timm.scheduler.CosineLRScheduler)
      does `try: from apex.normalization... except ImportError` (timm/layers/fast_norm.py:14-18).
      In lumi-pytorch-rocm-6.2.4-...-v2.7.1.sif, apex 1.9.0a0 imports aiter 0.1.5, which tries to
      JIT-compile `module_aiter_enum` at import time; there is no c++ compiler in the container, so it
      raises subprocess.CalledProcessError (not ImportError) and the whole anemoi import crashes
      (seen in logs/03_dryrun_x_perfect.log, first attempt). With this stub, timm takes its normal
      "no apex" path. Nothing in anemoi-core uses apex.
Fix for next venv tag: put the same stub (or a sitecustomize that blocks apex) inside the venv.
"""
raise ImportError("apex disabled for the det_201907 runs (aiter JIT needs a compiler); see pyshims/apex/__init__.py")
