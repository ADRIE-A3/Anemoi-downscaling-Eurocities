#!/usr/bin/env python3
"""
07_evaluate.py -- evaluate the downscaled held-out hours against the 2.5 km target and the bilinear baseline.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/scripts/07_evaluate.py
Run  : cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/scripts
       PYTHONPATH=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/pyshims bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/run.sh python 07_evaluate.py x_perfect [--crosscheck]
       (login node, CPU; ~1-2 min, +~2 min with --crosscheck)

INPUTS
  inference/<tag>/heldout_201907.nc   written by anemoi-inference (scripts/05_run_inference.sh)
  y zarr (target), x zarr of <tag> (input), interp_x_to_y.npz (M, the same matrix the model uses)
WHAT IT DOES
  CHECK A  grid: NetCDF latitude/longitude == y-zarr latitudes/longitudes (max abs diff printed)
  CHECK B  time: NetCDF time stamps == the 145 held-out zarr dates 2019-07-26T00..08-01T00
  Scores per variable over all held-out hours and points (unweighted mean; all fine cells ~same area):
           RMSE, bias (mean error) of the emulator and of the bilinear interpolation M.x, ratio emu/bilinear,
           and for pr/huss the fraction of negative values (+ RMSE after clipping pr at 0)
  CHECK C  emulator RMSE < bilinear RMSE for every variable  (done-criterion 4 of step 4)
  Consistency: compares with the validation RMSE logged during training (output/<tag>/metrics_summary.json)
  Figures  eval/maps_<tag>_<date>.png  (rows tas, psl, pr, uas; cols M.x | emulator | target | emulator-target)
           eval/spectra_<tag>.png      (radial power spectra of tas, uas, pr: target vs emulator vs M.x)
  --crosscheck: loads the inference checkpoint with torch and calls model.predict_step() directly on the
           zarr inputs (x and ALL 14 f channels from the f zarr) for 2 hours; compares with the NetCDF.
           This tests the anemoi-inference path (it computes the time forcings with earthkit instead of
           reading them from the f zarr).
OUTPUTS  eval/metrics_<tag>.csv, eval/eval_<tag>.json, figures above
"""
import sys, json, csv, os
import numpy as np
import scipy.sparse as sp
import netCDF4
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from anemoi.datasets import open_dataset

TAG = sys.argv[1] if len(sys.argv) > 1 else "x_perfect"
CROSS = "--crosscheck" in sys.argv
RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907"; R = "/scratch/project_465003133/adriaens/ANEMOI_downscaling"
DATA = R + "/datasets/walps256/data"
XZ = {"x_perfect": "x-perfect", "x_parent": "x-parent"}[TAG]
NC = RD + "/inference/" + TAG + "/heldout_201907.nc"
EV = RD + "/eval"; os.makedirs(EV, exist_ok=True)
VARS = ["huss", "pr", "psl", "tas", "uas", "vas"]
UNITS = dict(huss="kg/kg", pr="kg m-2 s-1", psl="Pa", tas="K", uas="m/s", vas="m/s")

yds = open_dataset(DATA + "/zarr/eurocities-y-walps256-201907.zarr")
xds = open_dataset(DATA + "/zarr/eurocities-%s-walps256-201907.zarr" % XZ)
fds = open_dataset(DATA + "/zarr/eurocities-f-walps256-201907.zarr")
A = sp.load_npz(DATA + "/side/sub_walps256/interp_x_to_y.npz").tocsr()
zdates = yds.dates.astype("datetime64[s]")

nc = netCDF4.Dataset(NC)
print("NetCDF variables:", list(nc.variables))
t = nc.variables["time"]
ndates = np.array([np.datetime64(d.strftime("%Y-%m-%dT%H:%M:%S")) for d in netCDF4.num2date(t[:], t.units)], dtype="datetime64[s]")
lat = np.asarray(nc.variables["latitude"][:]).ravel(); lon = np.asarray(nc.variables["longitude"][:]).ravel()
dlat = np.abs(lat - yds.latitudes).max(); dlon = np.abs(lon - yds.longitudes).max()
print("CHECK A grid: max |dlat| %.2e  max |dlon| %.2e  (n=%d)" % (dlat, dlon, lat.size))
assert dlat < 1e-4 and dlon < 1e-4
idx = np.array([np.where(zdates == d)[0][0] for d in ndates])
exp = np.arange(np.where(zdates == np.datetime64("2019-07-26T00:00:00"))[0][0], len(zdates))
print("CHECK B time: %d stamps %s .. %s" % (len(ndates), ndates[0], ndates[-1]))
assert len(idx) == len(exp) and (idx == exp).all()
print("CHECK A, B PASS")

E = np.stack([np.asarray(nc.variables[v][:], dtype=np.float64).reshape(len(ndates), -1) for v in VARS], 1)  # (T,6,N)
Y = yds[idx][:, :, 0, :].astype(np.float64)
X = xds[idx][:, :, 0, :].astype(np.float64)
MX = (A @ X.reshape(-1, X.shape[-1]).T).T.reshape(Y.shape)

rows = []
for k, v in enumerate(VARS):
    e, b, y = E[:, k], MX[:, k], Y[:, k]
    r = dict(var=v, unit=UNITS[v], rmse_emu=float(np.sqrt(((e - y) ** 2).mean())), bias_emu=float((e - y).mean()),
             rmse_bil=float(np.sqrt(((b - y) ** 2).mean())), bias_bil=float((b - y).mean()))
    r["ratio"] = r["rmse_emu"] / r["rmse_bil"]
    r["neg_frac_emu"] = float((e < 0).mean()) if v in ("pr", "huss") else ""
    r["rmse_emu_clip0"] = float(np.sqrt(((np.maximum(e, 0) - y) ** 2).mean())) if v in ("pr", "huss") else ""
    rows.append(r)
ms = RD + "/output/" + TAG + "/metrics_summary.json"
val = json.load(open(ms))["val_rmse"] if os.path.exists(ms) else {}
print("%-5s %-10s %11s %11s %11s %11s %7s %9s %11s" % ("var", "unit", "RMSE emu", "RMSE bilin", "bias emu", "bias bilin", "ratio", "neg.frac", "val(train)"))
for r in rows:
    print("%-5s %-10s %11.4e %11.4e %11.3e %11.3e %7.3f %9s %11.4e" % (r["var"], r["unit"], r["rmse_emu"], r["rmse_bil"], r["bias_emu"],
          r["bias_bil"], r["ratio"], ("%.4f" % r["neg_frac_emu"]) if r["neg_frac_emu"] != "" else "-", val.get(r["var"], {}).get("last", np.nan)))
ok = all(r["ratio"] < 1 for r in rows)
print("CHECK C (emulator RMSE < bilinear for all 6 variables):", "PASS" if ok else "FAIL")
with open(EV + "/metrics_%s.csv" % TAG, "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

# ---------------- maps ----------------
g = np.load(DATA + "/side/sub_walps256/grids.npz")
flip = g["fine_lat"][0, 0] > g["fine_lat"][-1, 0]
def img(a):
    a = a.reshape(256, 256)
    return a[::-1] if flip else a
SHOW = [("tas", "RdYlBu_r", 1.0), ("psl", "viridis", 0.01), ("pr", "Blues", 3600.0), ("uas", "PuOr", 1.0)]
LAB = dict(tas="tas [K]", psl="psl [hPa]", pr="pr [mm/h]", uas="uas [m/s]")
hours = ["2019-07-26T14:00:00", "2019-07-29T03:00:00", "2019-07-31T15:00:00"]
for h in hours:
    i = int(np.where(ndates == np.datetime64(h))[0][0])
    fig, ax = plt.subplots(4, 4, figsize=(15, 14))
    for rI, (v, cmap, sc) in enumerate(SHOW):
        k = VARS.index(v)
        fl = [MX[i, k] * sc, E[i, k] * sc, Y[i, k] * sc]
        if v == "pr":
            vmin, vmax = 0, max(np.percentile(fl[2], 99.5), 0.5)
        else:
            vmin, vmax = np.percentile(fl[2], 1), np.percentile(fl[2], 99)
        for cI, (a, ttl) in enumerate(zip(fl, ["bilinear M.x", "emulator", "target y (ALARO 2.5 km)"])):
            im = ax[rI, cI].imshow(img(a), cmap=cmap, vmin=vmin, vmax=vmax, origin="upper")
            ax[rI, cI].set_title("%s  %s" % (ttl, LAB[v]), fontsize=9)
            plt.colorbar(im, ax=ax[rI, cI], fraction=0.046)
        d = (E[i, k] - Y[i, k]) * sc; m = np.percentile(np.abs(d), 99)
        im = ax[rI, 3].imshow(img(d), cmap="RdBu_r", vmin=-m, vmax=m, origin="upper")
        ax[rI, 3].set_title("emulator - target  (RMSE %.3g, bilin %.3g)" % (np.sqrt((d ** 2).mean()), np.sqrt((((MX[i, k] - Y[i, k]) * sc) ** 2).mean())), fontsize=9)
        plt.colorbar(im, ax=ax[rI, 3], fraction=0.046)
    for a in ax.ravel():
        a.set_xticks([]); a.set_yticks([])
    fig.suptitle("%s  held-out hour %s  (walps256, 256x256 @2.5 km)" % (TAG, h))
    fig.tight_layout(); fig.savefig(EV + "/maps_%s_%s.png" % (TAG, h[:13].replace(":", "")), dpi=90); plt.close(fig)

# ---------------- spectra ----------------
def radial_psd(a2d):
    a2d = a2d - a2d.mean()
    w = np.outer(np.hanning(256), np.hanning(256))
    P = np.abs(np.fft.fftshift(np.fft.fft2(a2d * w))) ** 2
    ky, kx = np.indices(P.shape) - 128
    kr = np.hypot(kx, ky).astype(int)
    return np.bincount(kr.ravel(), P.ravel())[:128] / np.maximum(np.bincount(kr.ravel())[:128], 1)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
wl = 256 * 2.5 / np.arange(1, 128)
for a, v in zip(ax, ["tas", "uas", "pr"]):
    k = VARS.index(v)
    for arr, lab, col in [(Y, "target", "k"), (E, "emulator", "tab:red"), (MX, "bilinear M.x", "tab:blue")]:
        S = np.mean([radial_psd(arr[i, k].reshape(256, 256)) for i in range(0, len(ndates), 4)], 0)
        a.loglog(wl, S[1:], c=col, label=lab)
    a.invert_xaxis(); a.set_xlabel("wavelength [km]"); a.set_ylabel("power"); a.set_title(v + " radial spectrum (held-out mean)"); a.legend(fontsize=8)
fig.tight_layout(); fig.savefig(EV + "/spectra_%s.png" % TAG, dpi=110); plt.close(fig)

out = dict(tag=TAG, netcdf=NC, n_hours=int(len(ndates)), grid_max_dlat=float(dlat), grid_max_dlon=float(dlon),
           check_c_pass=bool(ok), metrics=rows)

# ---------------- crosscheck ----------------
if CROSS:
    import torch, glob
    ck = sorted(glob.glob(RD + "/output/" + TAG + "/checkpoint/*/inference-last.ckpt"), key=os.path.getmtime)[-1]
    model = torch.load(ck, map_location="cpu", weights_only=False).eval()
    fv = list(fds.variables); fidx = idx
    cc = []
    for i in [14, 100]:
        xl = torch.from_numpy(xds[idx[i]][:, 0, :].T.astype(np.float32))[None, None]   # (1,1,3249,6)
        xh = torch.from_numpy(fds[idx[i]][:, 0, :].T.astype(np.float32))[None, None]   # (1,1,65536,14)
        torch.manual_seed(0)
        # float32, NO autocast: under CPU bf16 autocast the raw psl (~1e5 Pa) / tas (~295 K) inputs are rounded
        # to 512 Pa / 2 K steps before normalisation (first attempt, logs/07_eval_x_perfect_bf16crosscheck.log)
        with torch.no_grad():
            o = model.predict_step(xl, xh).float().numpy().reshape(-1, len(VARS)).T
        d = {v: float(np.sqrt(((o[k] - E[i, k]) ** 2).mean()) / max(rows[k]["rmse_emu"], 1e-30)) for k, v in enumerate(VARS)}
        print("CROSSCHECK %s: RMS(direct - anemoi-inference)/RMSE_emu per var:" % ndates[i], {k: round(x, 4) for k, x in d.items()})
        cc.append(dict(date=str(ndates[i]), rel_diff=d))
    out["crosscheck"] = dict(checkpoint=ck, note="direct predict_step with f-zarr forcings vs anemoi-inference (earthkit forcings)", rows=cc)
json.dump(out, open(EV + "/eval_%s.json" % TAG, "w"), indent=1)
print("wrote", EV + "/eval_%s.json" % TAG, "and figures in", EV)
