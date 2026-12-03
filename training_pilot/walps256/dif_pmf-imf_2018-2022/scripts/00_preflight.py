#!/usr/bin/env python3
"""
00_preflight.py -- pre-flight checks before (and at the start of) every step-6b (diffusion) training job. Stops on any FAIL.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/00_preflight.py
v2 2026-11-30: P12 + fine-tune lr in P6 for warm-started runs (D6b-11).
v3 2026-12-01: P1 checks the image(s) named by env DATA_SQSH / EXTRA_SQSH (6c runs on the TEB-fixed and city-free data).
v4 2026-12-02: P8 maps the folder moves of the 2026-12-02 reorganisation (graphs -> common/graphs, data/side/sub_walps256 -> side)
      in the 6a template before the diff, so a relocated path is not counted as a changed setting.
v5 2026-12-03: P2 accepts data.direct_prediction_fields (x/y variables = residual_fields + direct fields; sqrt-rain runs); backup .00_preflight_v4_backup.py
Made from the 6a version (period_2018-2022/scripts/00_preflight.py); changes for 6b: RD, P7 (diffusion approach and sampler
settings instead of deterministic), P8 (diff against the 6a config det6a_x_perfect.yaml, marker "(6b)").
Run  : automatically as step 2 of slurm/train_6b.sbatch (with --quick), or yourself on a login node:
         cd /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022
         bash scripts/preflight.sh diff6b_x_perfect            (wrapper: container + squashfs mount; ~1 min)
         bash scripts/preflight.sh diff6b_x_perfect --full-md5 (adds the full md5 of the 66 GB image, ~3 min)
Exit code 0 = all PASS (WARN lines allowed), 1 = at least one FAIL. The last lines are machine-readable:
  STEPS_PER_EPOCH <n>   TOTAL_STEPS <n>   EFFECTIVE_LR <x>   RESULT PASS|FAIL   (read by slurm/train_6b.sbatch)

CHECKS
  P1  data image: walps256_zarr_2018-2022.sqsh exists, size and .md5 marker as verified on 2026-11-27
      (66,337,046,528 bytes, 47ad3d257927e8b18f4c94e508a2d9c8); --full-md5 recomputes the md5.
  P2  zarrs (through the mount /walps256_sqsh): y, x (of this config), f open; 43,822 hourly dates
      2018-01-01T01..2022-12-31T22, identical in all three; x and y variables == data.residual_fields;
      f variables == data.forcing; zarr statistics period (root attrs) == 2018-01-01T01..2021-12-31T23 (D8).
  P3  composed config (Hydra, with defaults): training/validation/test dates inside the zarr, training ends before
      validation starts, validation ends at or before 2022-12-31T22, statistics period inside the training period.
  P4  residual statistics file of this config: exists, 4 keys, one value per residual field, and its summary JSON
      says it was computed on exactly the training period of this config.
  P5  graph file md5 == the step-4 graph (7df9c7ee3b57deb5b3ff6bb1a4c3a098, D22); interpolation matrix 65536 x 3249.
  P6  learning rate: effective lr = num_nodes x num_gpus_per_node x lr.rate / num_gpus_per_model (anemoi base.py ~234)
      == 1.0e-3 (D6a-1); lr.iterations >= max_steps; warmup < iterations.
  P7  model: paper size (512 channels, 16 processor layers, 8 heads everywhere), processor.num_chunks == num_layers,
      encoder/decoder shard_strategy edges with 4 chunks (D23/D24) -- identical to 6a.
  P7b diffusion: training_approach is probabilistic_low_noise or probabilistic_high_noise; log-normal sigma
      parameters -1.2 / 1.2 and sigma_data 1.0 (ds-collab example); inference_defaults stored in the checkpoint are a
      real sampler (karras schedule, >= 10 Heun steps), not the deterministic one-step schedule of 6a.
  P8  config diff vs the 6a config period_2018-2022/configs/det6a_x_perfect.yaml (flat config only): printed in full;
      FAIL if a changed setting line carries no "(6b)" marker on the line itself or in the comment just above it.
  P9  steps per epoch from the dataset sharding rule (singledataset.py per_worker_init):
      ((n_train // n_ranks) // workers) * workers, capped by dataloader.limit_batches.training.
  P10 shims and dataset patch: md5 equal to the det_201907 copies (the 7 workarounds, O14).
  P11 output folder: at most one run dir with last.ckpt (otherwise resume would be ambiguous).
  P12 (v2, 2026-11-30, D6b-11) warm-started fine-tune runs (hardware.files.warm_start set): the warm-start checkpoint exists,
      load_weights_only and transfer_learning are True, the run fits in one job (lr.iterations <= 4 epochs) and the output
      folder has NO run dir yet (a warm-started run must never be resumed). For such runs P6 expects the fine-tune
      effective lr 2.5e-4 instead of 1e-3.
"""
import argparse, difflib, glob, hashlib, json, os, re, sys
import numpy as np

RD = "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022"
R = "/scratch/project_465003133/adriaens/ANEMOI_downscaling"
SQSH = f"{R}/datasets/walps256/2018-2022_orig/walps256_zarr_2018-2022.sqsh"
SQSH_SIZE, SQSH_MD5 = 66337046528, "47ad3d257927e8b18f4c94e508a2d9c8"
GRAPH_MD5 = "7df9c7ee3b57deb5b3ff6bb1a4c3a098"
TEMPLATE = f"{R}/training_pilot/walps256/det_pmf-imf_2018-2022/configs/det6a_x_perfect.yaml"   # the 6a twin
SHIMS = {"pyshims/det_callbacks.py": "7409a61470660c9d3ed9c8c5b39d58e9", "pyshims/icecream.py": "58202dae767c5931095ee6196a8caa31",
         "pyshims/apex/__init__.py": "18cdfcb3cd807e52a253c6ca36419b09", "patches/anemoi_datasets_xy.py": "5794fe3288e2546ddbd2328408d5fe9f"}
DATES = ("2018-01-01T01:00:00", "2022-12-31T22:00:00", 43822)
STATS = ("2018-01-01T01", "2021-12-31T23")
EFF_LR = 1.0e-3

res = []
def rep(cid, ok, msg, level="FAIL"):
    tag = "PASS" if ok else level
    res.append(tag); print(f"[{tag}] {cid}: {msg}", flush=True)

def md5(p, chunk=1 << 24):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()

ap = argparse.ArgumentParser()
ap.add_argument("cfg"); ap.add_argument("--quick", action="store_true"); ap.add_argument("--full-md5", action="store_true")
a = ap.parse_args()

# ---------------- P3 first: compose the config (everything else needs it)
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
with initialize_config_dir(config_dir=f"{RD}/configs", version_base=None):
    cfg = compose(config_name=a.cfg)
C = OmegaConf.to_container(cfg, resolve=True)
print(f"config {a.cfg}: run_tag {C['run_tag']}")

# ---------------- P1 data image
# v3 (2026-12-01, 6c): DATA_SQSH (env, set by slurm/train_6b.sbatch v3) may name another image, e.g. the TEB-fixed
# walps256_zarr_2018-2022-tebfix.sqsh; EXTRA_SQSH = "image:/mount[,image:/mount]" extra images (city-free x). For those the
# check is: file exists, size > 0 and a .md5 marker is present (its value is printed; --full-md5 recomputes and compares).
DSQ = os.environ.get("DATA_SQSH", SQSH)
imgs = [DSQ] + [e.split(":")[0] for e in filter(None, os.environ.get("EXTRA_SQSH", "").split(","))]
for img in imgs:
    sz = os.path.getsize(img) if os.path.exists(img) else -1
    mk = open(img + ".md5").read().split()[0] if os.path.exists(img + ".md5") else ""
    if img == SQSH:
        rep("P1 image", sz == SQSH_SIZE and mk == SQSH_MD5, f"{img} size {sz} (expect {SQSH_SIZE}), .md5 marker {mk}")
    else:
        rep("P1 image", sz > 0 and len(mk) == 32, f"{img} size {sz}, .md5 marker {mk}")
    if a.full_md5:
        m = md5(img); rep("P1 full md5", m == mk, f"{os.path.basename(img)} md5 {m}")

# ---------------- P2 zarrs
import zarr
from anemoi.datasets import open_dataset
H, F = C["hardware"]["paths"], C["hardware"]["files"]
mount = H["data"]
paths = {k: f"{mount}/{F[k]}" for k in ("dataset_x", "dataset_y", "dataset_y_forcings")}
ok_open = all(os.path.isdir(p) for p in paths.values())
rep("P2 mount", ok_open, f"zarrs under {mount}: " + ", ".join(os.path.basename(p) for p in paths.values()))
if not ok_open:
    print("  (is the squashfs mounted? use scripts/preflight.sh, or the job's ANEMOI_EXTRA_BINDS)")
    print("RESULT FAIL"); sys.exit(1)
ds = {k: open_dataset(p) for k, p in paths.items()}
dt = {k: d.dates.astype("datetime64[s]") for k, d in ds.items()}
d0 = dt["dataset_y"]
ok = (len(d0) == DATES[2] and str(d0[0]) == DATES[0] and str(d0[-1]) == DATES[1] and (np.diff(d0).astype(int) == 3600).all()
      and all((v == d0).all() for v in dt.values()))
rep("P2 dates", ok, f"{len(d0)} hourly dates {d0[0]}..{d0[-1]}, identical in x/y/f")
rf = C["data"]["residual_fields"]
# v5 (2026-12-03, sqrt rain): x/y variables must equal residual_fields + direct_prediction_fields (disjoint), in zarr order.
# For configs without direct fields this is the v4 check unchanged.
dpf = list(C["data"].get("direct_prediction_fields") or [])
rf = [v for v in list(ds["dataset_y"].variables) if v in set(rf) | set(dpf)] if not (set(rf) & set(dpf)) else rf + ["<overlap>"]
rep("P2 variables", list(ds["dataset_x"].variables) == rf and list(ds["dataset_y"].variables) == rf
    and list(ds["dataset_y_forcings"].variables) == C["data"]["forcing"],
    f"x,y = {list(ds['dataset_y'].variables)}; f = {len(ds['dataset_y_forcings'].variables)} forcings == data.forcing")
for k, p in paths.items():
    at = zarr.open(p, mode="r").attrs.asdict()
    s0, s1 = str(at.get("statistics_start_date")), str(at.get("statistics_end_date"))
    rep(f"P2 stats period {k}", s0.startswith(STATS[0]) and s1.startswith(STATS[1]), f"{s0} .. {s1}")

# ---------------- P3 split dates
dl = C["dataloader"]
tr0, tr1 = np.datetime64(dl["training"]["start"]), np.datetime64(dl["training"]["end"])
va0, va1 = np.datetime64(dl["validation"]["start"]), np.datetime64(dl["validation"]["end"])
ok = (d0[0] <= tr0 < tr1 < va0 <= va1 <= np.datetime64("2022-12-31T22:00:00")
      and np.datetime64(STATS[0] + ":00:00") >= tr0 and np.datetime64(STATS[1] + ":00:00") <= tr1)
n_train = int(((d0 >= tr0) & (d0 <= tr1)).sum()); n_val = int(((d0 >= va0) & (d0 <= va1)).sum())
rep("P3 split", ok, f"train {tr0}..{tr1} ({n_train} h), validation {va0}..{va1} ({n_val} h), test {dl['test']['start']}")

# ---------------- P4 residual stats
side = H["residual_statistics"]; rs = f"{side}/{F['residual_statistics']}"
ok = os.path.exists(rs)
if ok:
    st = np.load(rs, allow_pickle=True).item()
    ok = set(st) == {"mean", "stdev", "maximum", "minimum"} and all(set(st[k]) == set(rf) for k in st)
    sj = f"{side}/residual_stats_train2018-2021_summary.json"
    per = json.load(open(sj))["train_period"] if os.path.exists(sj) else None
    ok = ok and per == [str(dl["training"]["start"]), str(dl["training"]["end"])] and "2018-2021" in rs
    rep("P4 residual stats", ok, f"{os.path.basename(rs)}: keys ok, period in summary {per}; stdev " +
        ", ".join(f"{v} {st['stdev'][v]:.3g}" for v in rf))
else:
    rep("P4 residual stats", False, f"missing {rs}")

# ---------------- P5 graph + interpolation matrix
g = f"{H['graph']}/{F['graph']}"
gm = md5(g) if os.path.exists(g) else "missing"
rep("P5 graph", gm == GRAPH_MD5, f"{g} md5 {gm}")
import scipy.sparse as sp
A = sp.load_npz(f"{H['truncation']}/{F['truncation']}")
rep("P5 interp matrix", A.shape == (65536, 3249), f"{F['truncation']} shape {A.shape}, nnz/row {A.nnz / A.shape[0]:.1f}")

# ---------------- P6 learning rate
hw, T = C["hardware"], C["training"]
copies = hw["num_nodes"] * hw["num_gpus_per_node"] / hw["num_gpus_per_model"]
eff = copies * float(T["lr"]["rate"])
WS = C["hardware"]["files"].get("warm_start")
if WS:
    EFF_LR = 2.5e-4          # fine-tune lr of warm-started runs (D6b-11)
rep("P6 effective lr", abs(eff - EFF_LR) < 1e-12, f"{hw['num_nodes']} node x {hw['num_gpus_per_node']} GCDs x lr.rate {T['lr']['rate']} "
    f"/ {hw['num_gpus_per_model']} = {eff:.3g} (expect {EFF_LR:g})")
rep("P6 schedule", int(T["lr"]["iterations"]) >= int(T["max_steps"]) and int(T["lr"]["warmup"]) < int(T["lr"]["iterations"]),
    f"warmup {T['lr']['warmup']}, iterations {T['lr']['iterations']}, max_steps (config default) {T['max_steps']}")

# ---------------- P7 model
M = C["model"]; pr, en, de = M["processor"], M["encoder"], M["decoder"]
ok = (M["num_channels"] == 512 and pr["num_layers"] == 16 and pr["num_heads"] == 8 and en["num_heads"] == 8 and de["num_heads"] == 8
      and pr["num_chunks"] == pr["num_layers"] and en["shard_strategy"] == de["shard_strategy"] == "edges"
      and en["num_chunks"] == de["num_chunks"] == 4)
rep("P7 model", ok, f"{M['num_channels']} ch, {pr['num_layers']} layers (chunks {pr['num_chunks']}), heads {pr['num_heads']}/{en['num_heads']}/{de['num_heads']}, "
    f"mappers {en['shard_strategy']} x{en['num_chunks']}, precision {T['precision']}")
dfc = M["model"]["diffusion"]; inf = dfc.get("inference_defaults", {})
ns, sa = inf.get("noise_scheduler", {}), inf.get("diffusion_sampler", {})
ok = (T["training_approach"] in ("probabilistic_low_noise", "probabilistic_high_noise")
      and float(dfc["log_normal_mean"]) == -1.2 and float(dfc["log_normal_std"]) == 1.2 and float(dfc["sigma_data"]) == 1.0
      and ns.get("schedule_type") == "karras" and int(ns.get("num_steps", 0)) >= 10 and sa.get("sampler") == "heun")
rep("P7b diffusion", ok, f"approach {T['training_approach']}; sigma ~ lognormal({dfc['log_normal_mean']}, {dfc['log_normal_std']}), "
    f"sigma_data {dfc['sigma_data']}; sampler {ns.get('schedule_type')} {ns.get('sigma_max')}->{ns.get('sigma_min')} rho {ns.get('rho')}, "
    f"{ns.get('num_steps')} {sa.get('sampler')} steps, churn {sa.get('S_churn')}")

# ---------------- P8 diff vs template (flat config)
flat = f"{RD}/configs/diff6b_x_perfect.yaml"
old, new = open(TEMPLATE).read().splitlines(), open(flat).read().splitlines()
MOVED = [("/training_pilot/walps256/graphs", "/training_pilot/walps256/common/graphs"),   # v4: reorganisation 2026-12-02
         ("datasets/walps256/data/side/sub_walps256", "datasets/walps256/side")]
for _o, _n in MOVED:
    old = [l.replace(_o, _n) for l in old]
code = lambda l: l.split("#", 1)[0].rstrip()
bad, nchg = [], 0
sm = difflib.SequenceMatcher(None, old, new, autojunk=False)
for op, i1, i2, j1, j2 in sm.get_opcodes():
    if op == "equal":
        continue
    oc = [code(l) for l in old[i1:i2] if code(l).strip()]
    for j in range(j1, j2):
        c = code(new[j])
        if not c.strip() or c in oc:
            continue          # comment-only change, or a setting line unchanged apart from its comment
        nchg += 1
        ctx = new[max(0, j - 3):j + 1]
        if not any("(6b)" in l for l in ctx):
            bad.append(new[j])
print("---- diff period_2018-2022/configs/det6a_x_perfect.yaml (6a) -> configs/diff6b_x_perfect.yaml ----")
for l in difflib.unified_diff(old, new, "det6a_x_perfect.yaml (6a)", "diff6b_x_perfect.yaml", lineterm="", n=0):
    print("  " + l)
print("---- end diff ----")
rep("P8 config diff", not bad, f"{nchg} changed setting lines, {len(bad)} without a (6b) marker" + ("".join("\n      " + b for b in bad)))
if a.cfg != "diff6b_x_perfect":
    print(f"---- {a.cfg}.yaml (applied on top of diff6b_x_perfect) ----\n" + open(f"{RD}/configs/{a.cfg}.yaml").read() + "---- end ----")

# ---------------- P9 steps per epoch
ranks = int(copies); wk = int(dl["num_workers"]["training"])
spe = ((n_train // ranks) // wk) * wk
lim = dl["limit_batches"]["training"]
if lim:
    spe = min(spe, int(lim))
vpe = ((n_val // ranks) // int(dl["num_workers"]["validation"])) * int(dl["num_workers"]["validation"])
rep("P9 epoch size", spe > 0, f"{n_train} training hours / {ranks} ranks / {wk} workers -> {spe} steps per epoch "
    f"({spe * ranks} samples; limit {lim}); validation {vpe} hours per rank ({vpe * ranks} of {n_val})")

# ---------------- P10 shims / patch
for rel, m in SHIMS.items():
    got = md5(f"{RD}/{rel}")
    rep(f"P10 {rel}", got == m, f"md5 {got}")

# ---------------- P11 output state
runs = glob.glob(f"{RD}/output/{C['run_tag']}/checkpoint/*/last.ckpt")
rep("P11 output", len(runs) <= 1, f"{len(runs)} run dir(s) with last.ckpt: {[os.path.basename(os.path.dirname(p)) for p in runs]}"
    + (" -> the job will RESUME" if runs else " -> the job will START FRESH"))

# ---------------- P12 warm-started fine-tune runs
if WS:
    wsp = os.path.join(str(H.get("warm_start")), str(WS))
    ok = (os.path.isfile(wsp) and bool(T.get("load_weights_only")) and bool(T.get("transfer_learning"))
          and int(T["lr"]["iterations"]) <= 4 * spe and not runs)
    head = f"{wsp} ({os.path.getsize(wsp) / 1e9:.2f} GB)" if os.path.isfile(wsp) else f"{wsp} MISSING"
    rep("P12 warm start", ok, head + f"; load_weights_only {T.get('load_weights_only')}, transfer_learning {T.get('transfer_learning')}; "
        f"{T['lr']['iterations']} steps (<= 4 epochs = 1 job: {int(T['lr']['iterations']) <= 4 * spe}); run dirs {len(runs)} (must be 0)")
else:
    print("[INFO] P12 warm start: not a warm-started run")

nfail = res.count("FAIL")
print(f"\nSUMMARY {res.count('PASS')} PASS, {res.count('WARN')} WARN, {nfail} FAIL")
print(f"STEPS_PER_EPOCH {spe}\nTOTAL_STEPS {int(T['lr']['iterations'])}\nEFFECTIVE_LR {eff:.6g}")
print("RESULT", "PASS" if nfail == 0 else "FAIL")
sys.exit(1 if nfail else 0)
