#!/usr/bin/env python3
"""
36_test_pr_transform.py -- CPU unit test of pyshims/pr_transform.py (TopNormalizerSqrtPr) before any GPU use
Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/36_test_pr_transform.py
Run  : login node, container, TEB-fixed image at /walps256_sqsh; PYTHONPATH=<run folder>/pyshims; argument: c (from script 35)
TESTS (any failure -> exit 1)
  T1 forward on real 2022 pr fields (y, output dataset): s = sqrt(pr/c) exactly; other 5 variables identical to the plain TopNormalizer
  T2 inverse(forward(x)) == max(x, 0) for pr (relative 1e-6) and == x for the other variables (output and input_lres)
  T3 dry stays exactly 0; negative s in the inverse gives exactly 0; in_place=False leaves the input unchanged
  T4 inverse_transform with a data_index subset (pr + tas only) works (TopNormalizer.forward takes no data_index)
  T5 the module survives torch.save / torch.load (pickled class reference to pr_transform)
  T6 a config without pr in normalizer.none is refused
v1 2026-12-03; v1.1: T4 calls inverse_transform directly (v1 passed data_index to forward, which anemoi's TopNormalizer does not accept)
"""
import sys, io, copy, types
import numpy as np, torch
from anemoi.datasets import open_dataset
from anemoi.models.preprocessing.multi_dataset_normalizer import TopNormalizer
from pr_transform import TopNormalizerSqrtPr
c = float(sys.argv[1])
Y = open_dataset("/walps256_sqsh/eurocities-y-walps256-2018-2022-tebfix.zarr")
X = open_dataset("/walps256_sqsh/eurocities-x-parent-walps256-2018-2022-tebfix.zarr")
F = open_dataset("/walps256_sqsh/eurocities-f-walps256-2018-2022-tebfix.zarr")
def ix(ds):
    n2i = {v: i for i, v in enumerate(ds.variables)}
    return types.SimpleNamespace(name_to_index=n2i, full=torch.arange(len(n2i)))
di = types.SimpleNamespace(data=types.SimpleNamespace(input=[ix(X), ix(F)], output=ix(Y)))
st = [dict(mean=np.asarray(d.statistics["mean"]), stdev=np.asarray(d.statistics["stdev"]), minimum=np.asarray(d.statistics["minimum"]),
           maximum=np.asarray(d.statistics["maximum"])) for d in (X, F, Y)]
forc = list(F.variables)
cfg = {"default": "mean-std", "std": [], "min-max": None, "max": None, "none": [v for v in forc if v.startswith(("cos_", "sin_")) or v == "insolation"] + ["pr"]}
T = TopNormalizerSqrtPr(config=cfg, data_indices=di, statistics=st, sqrt_variables=["pr"], sqrt_scale=c)
B = TopNormalizer(config=cfg, data_indices=di, statistics=st)
ok = True
def rep(name, cond, info=""):
    global ok; ok &= bool(cond); print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}", flush=True)
t = int(np.where(Y.dates.astype("datetime64[s]") == np.datetime64("2022-07-18T15:00:00"))[0][0])
y = torch.from_numpy(np.asarray(Y[t], dtype=np.float32)[:, 0, :].T.copy())[None, None]      # (1,1,65536,6)
x = torch.from_numpy(np.asarray(X[t], dtype=np.float32)[:, 0, :].T.copy())[None, None]
ip = list(Y.variables).index("pr"); other = [i for i in range(6) if i != ip]
y0 = y.clone(); ys = T(y, dataset="output", in_place=False); yb = B(y, dataset="output", in_place=False)
rep("T3 in_place=False keeps input", torch.equal(y, y0))
ref = torch.sqrt(torch.clamp(y[..., ip], min=0) / c)
rep("T1 s = sqrt(pr/c)", torch.allclose(ys[..., ip], ref, rtol=1e-6, atol=0), f"max s {float(ys[..., ip].max()):.3f}, wet frac {float((y[..., ip] > 0.1/3600).float().mean()):.3f}")
rep("T1 other variables as TopNormalizer", torch.equal(ys[..., other], yb[..., other]))
yi = T(ys, dataset="output", in_place=False, inverse=True)
rep("T2 round trip pr (output)", torch.allclose(yi[..., ip], torch.clamp(y[..., ip], min=0), rtol=1e-5, atol=1e-12),
    f"max abs err {float((yi[..., ip] - torch.clamp(y[..., ip], min=0)).abs().max()):.2e}")
rep("T2 round trip others (output)", torch.allclose(yi[..., other], y[..., other], rtol=1e-5, atol=1e-5))
xs = T(x, dataset="input_lres", in_place=False); xi = T(xs, dataset="input_lres", in_place=False, inverse=True)
rep("T2 round trip input_lres", torch.allclose(xi[..., ip], torch.clamp(x[..., ip], min=0), rtol=1e-5, atol=1e-12) and torch.allclose(xi[..., other], x[..., other], rtol=1e-5, atol=1e-5))
rep("T3 dry stays 0", bool((yi[..., ip][y[..., ip] <= 0] == 0).all()), f"dry frac {float((y[..., ip] <= 0).float().mean()):.3f}")
neg = ys.clone(); neg[..., ip] = -0.7
rep("T3 negative s -> 0", bool((T(neg, dataset="output", in_place=False, inverse=True)[..., ip] == 0).all()))
sub = torch.tensor([ip, list(Y.variables).index("tas")])
zs = ys[..., sub].clone(); zi = T.inverse_transform(zs, "output", in_place=False, data_index=sub)   # forward() has no data_index (as TopNormalizer)
rep("T4 data_index subset", torch.allclose(zi[..., 0], yi[..., ip]) and torch.allclose(zi[..., 1], yi[..., list(Y.variables).index("tas")]))
f = torch.from_numpy(np.asarray(F[t], dtype=np.float32)[:, 0, :].T.copy())[None, None]
rep("T1 input_hres unchanged vs TopNormalizer", torch.equal(T(f, dataset="input_hres", in_place=False), B(f, dataset="input_hres", in_place=False)))
buf = io.BytesIO(); torch.save(T, buf); buf.seek(0); T2 = torch.load(buf, weights_only=False)
rep("T5 torch.save/load", type(T2).__name__ == "TopNormalizerSqrtPr" and torch.equal(T2(y, dataset="output", in_place=False), ys))
bad = copy.deepcopy(cfg); bad["none"] = [v for v in bad["none"] if v != "pr"]
try:
    TopNormalizerSqrtPr(config=bad, data_indices=di, statistics=st, sqrt_scale=c); rep("T6 refuses pr outside normalizer.none", False)
except AssertionError:
    rep("T6 refuses pr outside normalizer.none", True)
print("RESULT", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)
