#!/usr/bin/env python3
"""
anemoi_inference_compat.py -- run the `anemoi-inference` CLI with one import-path alias.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/scripts/anemoi_inference_compat.py
Usage: python anemoi_inference_compat.py run <config.yaml>      (same arguments as `anemoi-inference`)
Why  : anemoi-inference feat/downscaling-core-lam 5b3f9cbb, src/anemoi/inference/runner.py:21 imports
       `anemoi.transform.variables.variables.VariableFromMarsVocabulary`. In the installed
       anemoi-transform 0.5.1 that class lives in `anemoi.transform.variables.from_dict`
       (the branch only requires anemoi-transform>0.1.13). This wrapper registers the old module
       name as an alias of the new one, then calls the normal entry point
       (pyproject: scripts.anemoi-inference = "anemoi.inference.__main__:main"). No library file is changed.
Fix for next venv tag: pin a compatible anemoi-transform, or patch the import upstream.
"""
import sys

import anemoi.transform.variables.from_dict as _from_dict

sys.modules.setdefault("anemoi.transform.variables.variables", _from_dict)

from anemoi.inference.__main__ import main  # noqa: E402

sys.argv[0] = "anemoi-inference"
sys.exit(main())
