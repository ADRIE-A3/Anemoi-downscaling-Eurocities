#!/usr/bin/env python3
"""
01_build_graph_full.py -- graph for the full 1420x1420 Eurocities domain, same design as walps256.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/memtest_201907/scripts/01_build_graph_full.py
Run  : inside slurm/memtest.sbatch (step 0b, on the GPU node, unless graphs/full1420_hidden10km_summary.json says all checks passed), or by hand:
       ANEMOI_EXTRA_BINDS=/scratch/project_465003133/adriaens/ANEMOI_downscaling/datasets/full1420/full1420_zarr_201907.sqsh:/full1420_sqsh:image-src=/ PYTHONPATH=/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/pyshims \
       bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/run.sh python 01_build_graph_full.py
       (graph building for 2 M points takes minutes and several GB RAM -> not on a login node)
DESIGN (identical rules to the walps256 graph, docs/DECISIONS.md items 6-8 of det_201907)
  data   : 2,016,400 fine points (y zarr)      hidden : every 4th fine point, offset 2 -> 355x355 = 126,025 (~10 km)
  lres   : coarse x points (x_perfect zarr)    edges  : encoder CutOff 0.8, decoder KNN 3, processor CutOff 1.5
  node weights UniformWeights. Recipe written to configs/graph_full1420.yaml (kept, so you can see it).
CHECKS  node counts; every data node sends >=1 encoder edge; every hidden node receives >=1; decoder exactly 3;
        processor >=1. Summary -> graphs/full1420_hidden10km_summary.json (+ build time, edge counts).
OUTPUT  /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/graphs/full1420_hidden10km.pt  and  hidden_fine4_355x355.npz
"""
import time, json, numpy as np
t0 = time.time()
from anemoi.datasets import open_dataset
from anemoi.graphs.create import GraphCreator
MNT, GF, MT = "/full1420_sqsh", "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/graphs", "/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/full1420/memtest_201907"
y = open_dataset(MNT + "/eurocities-y-201907.zarr")
fs = tuple(y.field_shape); assert fs == (1420, 1420), fs
lat = y.latitudes.reshape(fs); lon = y.longitudes.reshape(fs)
hl, hn = lat[2::4, 2::4], lon[2::4, 2::4]
np.savez(GF + "/hidden_fine4_355x355.npz", latitudes=hl.ravel(), longitudes=hn.ravel())
print("hidden nodes", hl.shape, hl.size, flush=True)
rec = """
nodes:
  data:
    node_builder: {_target_: anemoi.graphs.nodes.AnemoiDatasetNodes, dataset: /full1420_sqsh/eurocities-y-201907.zarr}
    attributes: {area_weight: {_target_: anemoi.graphs.nodes.attributes.UniformWeights, norm: unit-max}}
  hidden:
    node_builder: {_target_: anemoi.graphs.nodes.NPZFileNodes, npz_file: %s/hidden_fine4_355x355.npz, lat_key: latitudes, lon_key: longitudes}
    attributes: {area_weight: {_target_: anemoi.graphs.nodes.attributes.UniformWeights, norm: unit-max}}
  lres:
    node_builder: {_target_: anemoi.graphs.nodes.AnemoiDatasetNodes, dataset: /full1420_sqsh/eurocities-x-perfect-201907.zarr}
    attributes: {area_weight: {_target_: anemoi.graphs.nodes.attributes.UniformWeights, norm: unit-max}}
edges:
- {source_name: data, target_name: hidden, edge_builder: {_target_: anemoi.graphs.edges.CutOffEdges, cutoff_factor: 0.8}, attributes: &ea {edge_length: {_target_: anemoi.graphs.edges.attributes.EdgeLength, norm: unit-std}, edge_dirs: {_target_: anemoi.graphs.edges.attributes.EdgeDirection, norm: unit-std}}}
- {source_name: hidden, target_name: data, edge_builder: {_target_: anemoi.graphs.edges.KNNEdges, num_nearest_neighbours: 3}, attributes: *ea}
- {source_name: hidden, target_name: hidden, edge_builder: {_target_: anemoi.graphs.edges.CutOffEdges, cutoff_factor: 1.5}, attributes: *ea}
""" % GF
open(MT + "/configs/graph_full1420.yaml", "w").write(rec)
# FIX 2026-11-26 (job 24048299): inside a GPU job anemoi-graphs builds on the GPU and GraphCreator.save() writes the
# tensors as they are (cuda:0). Move to CPU first, so the file equals the walps256 format (built on a login node, CPU)
# and every rank of a multi-GPU run loads it the same way. Saved with the same GraphCreator.save() (torch.save).
gc = GraphCreator(config=MT + "/configs/graph_full1420.yaml")
g = gc.create(save_path=None).to("cpu")
gc.save(g, GF + "/full1420_hidden10km.pt", overwrite=True)
n = {k: int(g[k].num_nodes) for k in ["data", "hidden", "lres"]}
summ = {"nodes": n, "build_s": round(time.time() - t0, 1)}
ok = n["data"] == 2016400 and n["hidden"] == 355 * 355
for (s, t) in [("data", "hidden"), ("hidden", "data"), ("hidden", "hidden")]:
    ei = g[(s, "to", t)].edge_index.numpy()
    od = np.bincount(ei[0], minlength=n[s]); idg = np.bincount(ei[1], minlength=n[t])
    summ["%s->%s" % (s, t)] = dict(edges=int(ei.shape[1]), src_outdeg_min=int(od.min()), tgt_indeg_min=int(idg.min()), tgt_indeg_max=int(idg.max()))
    if (s, t) == ("data", "hidden"): ok &= od.min() >= 1 and idg.min() >= 1
    if (s, t) == ("hidden", "data"): ok &= idg.min() == 3 and idg.max() == 3
    if (s, t) == ("hidden", "hidden"): ok &= idg.min() >= 1
summ["all_checks_pass"] = bool(ok)
json.dump(summ, open(GF + "/full1420_hidden10km_summary.json", "w"), indent=1)
print(json.dumps(summ, indent=1)); print("GRAPH CHECKS", "PASS" if ok else "FAIL")
raise SystemExit(0 if ok else 1)
