#!/usr/bin/env python3
"""
rewrite_paths_20261202.py -- point the ACTIVE code at the new folder layout (after tools/reorg_20261202.sh)
Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/env/tools/rewrite_paths_20261202.py
Run  : python3 env/tools/rewrite_paths_20261202.py [--apply]     (default: dry run, only writes the diff)
WHAT  Replaces old absolute/relative paths by the new canonical ones (table OLD_NEW below, applied in that order) in:
        training_pilot/walps256/dif_pmf-imf_2018-2022/{scripts,slurm,configs}/  (*.py *.sh *.sbatch *.yaml)
        env/containers/run.sh, env/tools/backup_to_github.sh
      The finished historical folders (det_pmf_201907, det_pmf-imf_2018-2022, full1420/det_memtest_201907, env/containers/tests)
      are NOT edited: they keep the old paths, which still work through the symlinks the reorganisation left.
WHY   The old paths keep working, but new code should show the real locations; the user reviews the diff.
OUT   docs/rewrite_paths_20261202.diff (unified diff of every change) and a per-file count on stdout.
v1 2026-12-02
"""
import difflib, glob, os, sys
P = "/scratch/project_465003133/adriaens/ANEMOI_downscaling"
D = "training_pilot/walps256"
OLD_NEW = [
    (f"{D}/diff_2018-2022", f"{D}/dif_pmf-imf_2018-2022"),
    (f"{D}/period_2018-2022", f"{D}/det_pmf-imf_2018-2022"),
    (f"{D}/det_201907", f"{D}/det_pmf_201907"),
    (f"{D}/graphs", f"{D}/common/graphs"),
    ("/../period_2018-2022", "/../det_pmf-imf_2018-2022"),
    ("datasets/walps256/data/side/sub_walps256", "datasets/walps256/side"),
    ("datasets/walps256/walps256_zarr_2018-2022-tebfix.", "datasets/walps256/2018-2022_tebfix/walps256_zarr_2018-2022-tebfix."),
    ("datasets/walps256/walps256_zarr_2018-2022.", "datasets/walps256/2018-2022_orig/walps256_zarr_2018-2022."),
    ("datasets/walps256/walps256_zarr_201907.", "datasets/walps256/201907_pilot/walps256_zarr_201907."),
    ("datasets/walps256/walps256_x_cityfree_2018-2022-tebfix.", "datasets/walps256/2018-2022_tebfix_x_cityfree/walps256_x_cityfree_2018-2022-tebfix."),
    ("datasets/walps256/walps256_x_urbaug_2018-2022-tebfix.", "datasets/walps256/2018-2022_tebfix_x_urbaug/walps256_x_urbaug_2018-2022-tebfix."),
    ("datasets/walps256/walps256_y_df_2018-2022-tebfix.", "datasets/walps256/2018-2022_tebfix_y_driftfree/walps256_y_df_2018-2022-tebfix."),
    ("ANEMOI_downscaling/containers", "ANEMOI_downscaling/env/containers"),
    ("ANEMOI_downscaling/tools", "ANEMOI_downscaling/env/tools"),
    ("../../../containers", "../../../env/containers"),
]
files = []
for sub in ("scripts", "slurm", "configs"):
    for ext in ("py", "sh", "sbatch", "yaml"):
        files += glob.glob(f"{P}/{D}/dif_pmf-imf_2018-2022/{sub}/*.{ext}")
files += [f"{P}/env/containers/run.sh", f"{P}/env/tools/backup_to_github.sh"]
apply = "--apply" in sys.argv
diff, n_tot = [], 0
for f in sorted(set(files)):
    if os.path.islink(f): continue
    old = open(f).read(); new = old
    for a, b in OLD_NEW:
        new = new.replace(a, b)
    if new != old:
        n = sum(1 for x, y in zip(old.splitlines(), new.splitlines()) if x != y); n_tot += n
        print(f"{n:4d} lines  {os.path.relpath(f, P)}")
        diff += difflib.unified_diff(old.splitlines(True), new.splitlines(True), os.path.relpath(f, P), os.path.relpath(f, P) + " (new)")
        if apply:
            open(f, "w").write(new)
open(f"{P}/docs/rewrite_paths_20261202.diff", "w").writelines(diff)
print(f"total {n_tot} lines changed in {len(set(files))} files scanned; applied={apply}")
