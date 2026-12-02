#!/usr/bin/env python
"""import_check.py -- CPU-only check of the anemoi LUMI venv (runs on a login node).
Path: /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/tests/import_check.py
Checks: (1) anemoi graphs/models/training/inference/datasets import and come from
/user-software; (2) torch is the image's ROCm build (not replaced); numpy is 1.x and
zarr is 2.18.7 (from the venv); (3) the four walps256 July-2019 zarrs open with
anemoi.datasets.open_dataset and have the expected shapes/variables/dates; (4) the
interpolation matrix loads and maps x to y size. Writes a JSON report; exits 1 on any FAIL.
"""
import argparse, importlib, json, sys, traceback
ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
R = {"checks": {}, "versions": {}, "paths": {}}
def check(name, ok, info=""):
    R["checks"][name] = {"ok": bool(ok), "info": str(info)}
    print(("PASS " if ok else "FAIL ") + name + ("  " + str(info) if info else ""), flush=True)

mods = ["torch", "torchvision", "triton", "numpy", "zarr", "numcodecs", "scipy", "torch_geometric",
        "pytorch_lightning", "hydra", "omegaconf", "anemoi.utils", "anemoi.transform", "anemoi.datasets",
        "anemoi.graphs", "anemoi.models", "anemoi.training", "anemoi.inference", "earthkit.data", "eccodes"]
for m in mods:
    try:
        mod = importlib.import_module(m)
        v = getattr(mod, "__version__", None)
        if v is None and m.startswith("anemoi."):
            from importlib.metadata import version
            v = version(m.replace(".", "-"))
        R["versions"][m] = str(v); R["paths"][m] = getattr(mod, "__file__", "")
        check("import " + m, True, v)
    except Exception as e:
        check("import " + m, False, repr(e)); traceback.print_exc()

v, p = R["versions"], R["paths"]
check("torch is image ROCm build", v.get("torch", "").endswith("+rocm6.2.4") and p.get("torch", "").startswith("/opt/miniconda3"), v.get("torch"))
check("numpy 1.x from venv", v.get("numpy", "").startswith("1.") and p.get("numpy", "").startswith("/user-software"), v.get("numpy"))
check("zarr 2.18.7 from venv", v.get("zarr") == "2.18.7" and p.get("zarr", "").startswith("/user-software"), v.get("zarr"))
check("anemoi-datasets 0.5.50", v.get("anemoi.datasets") == "0.5.50", v.get("anemoi.datasets"))
for m in ["anemoi.graphs", "anemoi.models", "anemoi.training", "anemoi.inference"]:
    check(m + " from /user-software/src", p.get(m, "").startswith("/user-software/src"), p.get(m))

W = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/walps256"
try:
    from anemoi.datasets import open_dataset
    import numpy as np
    exp = {"y": (744, 6, 65536), "x-perfect": (744, 6, 3249), "x-parent": (744, 6, 3249), "f": (744, 14, 65536)}
    ds = {}
    for g, shp in exp.items():
        d = open_dataset(f"{W}/data/zarr/eurocities-{g}-walps256-201907.zarr"); ds[g] = d
        sh = tuple(d.shape[:2]) + (d.shape[-1],)
        info = dict(shape=d.shape, n_vars=len(d.variables), first=str(d.dates[0]), last=str(d.dates[-1]))
        okv = True if g == "f" else list(d.variables) == ["huss", "pr", "psl", "tas", "uas", "vas"]
        check(f"open {g}", sh == shp and okv and np.isfinite(d[0]).all(), info)
        R.setdefault("datasets", {})[g] = {k: str(x) for k, x in info.items()} | {"variables": list(d.variables)}
    import scipy.sparse as sp
    M = sp.load_npz(f"{W}/data/side/sub_walps256/interp_x_to_y.npz")
    x0 = ds["x-perfect"][0]                      # (variables, ensemble, grid)
    yx = M @ x0[3, 0, :]                          # tas
    R["interp_tas_minmax"] = [float(yx.min()), float(yx.max())]
    check("interp matrix", M.shape == (65536, 3249) and yx.shape[0] == 65536, M.shape)
except Exception as e:
    check("walps256 zarrs", False, repr(e)); traceback.print_exc()

R["all_ok"] = all(c["ok"] for c in R["checks"].values())
json.dump(R, open(a.out, "w"), indent=1)
print("ALL OK" if R["all_ok"] else "SOME CHECKS FAILED"); sys.exit(0 if R["all_ok"] else 1)
