#!/usr/bin/env python3
"""
34_average_checkpoints.py -- average the weights of several saved inference checkpoints of ONE training run (cheap EMA substitute)
Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/dif_pmf-imf_2018-2022/scripts/34_average_checkpoints.py
Run  : bash env/containers/run.sh python scripts/34_average_checkpoints.py OUT.ckpt IN1.ckpt IN2.ckpt ... [--check]
       (CPU only, no data; ~1 min and ~5 GB RAM for 4 walps256 checkpoints; called by slurm/run_dry_training.sh)
WHY   User decision 2026-12-03 ("proven parts only"): no EMA during training (not built into this anemoi version), instead the
      uniform average of the last epoch checkpoints (epochs 17-20 of a 20-epoch cosine run), a standard stand-in for weight EMA
      (checkpoint / stochastic weight averaging). It costs no GPU time; whether it helps is scored on the even months (last vs average).
WHAT  1. torch.load each inference checkpoint (full model object, as scripts/11_sample_2022.py loads it).
      2. All floating-point tensors of the state_dict (parameters AND float buffers) = arithmetic mean over the inputs (float64 accumulation,
         cast back to the original dtype); integer buffers are taken from the LAST input.
      3. The mean state_dict is loaded into the last model, which is saved with torch.save (same format as the inputs). The anemoi
         metadata of the last input is copied into the output (anemoi.utils.checkpoints load_metadata/save_metadata) with an added
         entry "averaged_from" (list of inputs).
CHECKS (any failure -> exit 2, output removed)
      - all inputs have the same parameter names and shapes;
      - for 3 sampled tensors, the saved value equals the mean computed independently with torch.stack(...).mean(0);
      - the output reloads with torch.load and has the same number of parameters;
      - prints the RMS relative difference between the average and the last checkpoint (a size check: tiny = inputs nearly equal).
OUT   OUT.ckpt and OUT.ckpt.json (inputs, md5 of inputs, checks).
v1 2026-12-03; v1.1 2026-12-03: state dicts cloned before averaging (v1 compared the average with itself -> check failed, no output kept)
"""
import sys, os, json, hashlib, time
import torch

def md5(p, n=1 << 24):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(n), b""):
            h.update(b)
    return h.hexdigest()

def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    out, ins = args[0], args[1:]
    assert len(ins) >= 2, "need at least 2 input checkpoints"
    assert not os.path.exists(out), f"{out} exists; refusing to overwrite"
    t0 = time.time()
    models = [torch.load(p, map_location="cpu", weights_only=False) for p in ins]
    # clone: state_dict() returns views of the model's own tensors; loading the average into models[-1] would otherwise
    # overwrite the 'last' reference (v1 bug, caught by the checks)
    sds = [{k: v.detach().clone() for k, v in m.state_dict().items()} for m in models]
    del models[:-1]
    keys = list(sds[-1].keys())
    for p, sd in zip(ins, sds):
        assert list(sd.keys()) == keys, f"parameter names differ in {p}"
        for k in keys:
            assert sd[k].shape == sds[-1][k].shape, f"shape of {k} differs in {p}"
    avg, n_float, n_int = {}, 0, 0
    for k in keys:
        if torch.is_floating_point(sds[-1][k]):
            acc = torch.zeros_like(sds[-1][k], dtype=torch.float64)
            for sd in sds:
                acc += sd[k].to(torch.float64)
            avg[k] = (acc / len(sds)).to(sds[-1][k].dtype); n_float += 1
        else:
            avg[k] = sds[-1][k].clone(); n_int += 1
    model = models[-1]
    model.load_state_dict(avg)
    # independent check on 3 tensors (first, middle, last float tensor)
    fk = [k for k in keys if torch.is_floating_point(sds[-1][k])]
    chk = {}
    for k in (fk[0], fk[len(fk) // 2], fk[-1]):
        ref = torch.stack([sd[k].to(torch.float64) for sd in sds]).mean(0).to(sds[-1][k].dtype)
        chk[k] = float((model.state_dict()[k] - ref).abs().max())
    num = sum(float(((avg[k].double() - sds[-1][k].double()) ** 2).sum()) for k in fk)
    den = sum(float((sds[-1][k].double() ** 2).sum()) for k in fk)
    torch.save(model, out)
    meta_ok = False
    try:
        from anemoi.utils.checkpoints import load_metadata, save_metadata
        md = load_metadata(ins[-1])
        md["averaged_from"] = [os.path.basename(p) for p in ins]
        save_metadata(out, md)
        meta_ok = True
    except Exception as e:  # metadata is informative only; sampling loads the model object
        print(f"[34] WARNING metadata not copied: {e!r}", flush=True)
    m2 = torch.load(out, map_location="cpu", weights_only=False)
    n_par = (sum(p.numel() for p in m2.parameters()), sum(p.numel() for p in model.parameters()))
    rep = dict(out=out, inputs=ins, md5_inputs=[md5(p) for p in ins], n_float_tensors=n_float, n_int_buffers_from_last=n_int,
               check_max_abs_diff=chk, n_params_reloaded_vs_avg=n_par, rms_rel_diff_avg_vs_last=(num / den) ** 0.5,
               metadata_copied=meta_ok, wall_s=round(time.time() - t0, 1), version=1.1)
    ok = all(v == 0.0 for v in chk.values()) and n_par[0] == n_par[1]
    rep["ok"] = bool(ok)
    json.dump(rep, open(out + ".json", "w"), indent=1)
    print(json.dumps(rep, indent=1), flush=True)
    if not ok:
        os.remove(out); sys.exit(2)

if __name__ == "__main__":
    main()
