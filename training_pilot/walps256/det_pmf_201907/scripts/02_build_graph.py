#!/usr/bin/env python3
"""
02_build_graph.py -- build and check the anemoi graph for the walps256 debug run.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/scripts/02_build_graph.py
Run  : bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/run.sh python 02_build_graph.py      (login node, CPU, ~1 min)

WHAT IT DOES
  1. Hidden nodes: takes the fine 256x256 lat/lon from side/sub_walps256/grids.npz,
     keeps every 4th point with offset 2 (rows/cols 2,6,...,254 -> 64x64 = 4,096 nodes, ~10 km)
     and writes graphs/hidden_fine4_64x64.npz (keys latitudes/longitudes, degrees).
     CHECK A: grids.npz fine lat/lon flattened == y-zarr lat/lon (same point order).
  2. Builds the graph from configs/graph_walps256.yaml with anemoi.graphs GraphCreator and
     saves graphs/walps256_hidden10km.pt (this file is hardware.files.graph in training).
  3. CHECKS on the built graph (fail loudly):
     B: node counts data=65,536 hidden=4,096 lres=3,249
     C: encoder data->hidden: every data node sends >=1 edge, every hidden node receives >=1
     D: decoder hidden->data: every data node receives exactly 3 edges
     E: processor hidden->hidden: every hidden node receives >=1 edge
     and prints edge counts + edge-length statistics (km).
  4. Plot graphs/walps256_hidden10km.png: data/hidden/lres nodes and a sample of edges.
"""
import numpy as np, torch, json
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from anemoi.datasets import open_dataset
from anemoi.graphs.create import GraphCreator

R = "/scratch/project_465003133/adriaens/ANEMOI_downscaling"
W = f"{R}/training_pilot/walps256"
SIDE = f"{R}/datasets/walps256/data/side/sub_walps256"
REC = f"{W}/det_201907/configs/graph_walps256.yaml"
OUT = f"{W}/graphs/walps256_hidden10km.pt"
EARTH_KM = 6371.0

g = np.load(f"{SIDE}/grids.npz")
y = open_dataset(f"{R}/datasets/walps256/data/zarr/eurocities-y-walps256-201907.zarr")
assert np.allclose(g["fine_lat"].ravel(), y.latitudes) and np.allclose(g["fine_lon"].ravel(), y.longitudes)
print("CHECK A pass: grids.npz fine grid order == y zarr order")
hl, hn = g["fine_lat"][2::4, 2::4], g["fine_lon"][2::4, 2::4]
np.savez(f"{W}/graphs/hidden_fine4_64x64.npz", latitudes=hl.ravel(), longitudes=hn.ravel())
print("hidden nodes", hl.shape, "->", hl.size)

graph = GraphCreator(config=REC).create(save_path=OUT, overwrite=True)
print(graph)
n = {k: graph[k].num_nodes for k in ["data", "hidden", "lres"]}
assert n == {"data": 65536, "hidden": 4096, "lres": 3249}, n
print("CHECK B pass: node counts", n)

def hav_km(a, b):
    la1, lo1, la2, lo2 = a[:, 0], a[:, 1], b[:, 0], b[:, 1]
    h = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(h))

summ = {"nodes": n}
for (s, t) in [("data", "hidden"), ("hidden", "data"), ("hidden", "hidden")]:
    ei = graph[(s, "to", t)].edge_index.numpy()
    d = hav_km(graph[s].x.numpy()[ei[0]], graph[t].x.numpy()[ei[1]])
    out_deg = np.bincount(ei[0], minlength=n[s]); in_deg = np.bincount(ei[1], minlength=n[t])
    summ[f"{s}->{t}"] = dict(edges=int(ei.shape[1]), len_km_min=float(d.min()), len_km_mean=float(d.mean()),
                              len_km_max=float(d.max()), src_outdeg_min=int(out_deg.min()),
                              tgt_indeg_min=int(in_deg.min()), tgt_indeg_max=int(in_deg.max()))
    print(f"{s}->{t}:", summ[f"{s}->{t}"])
    if (s, t) == ("data", "hidden"):
        assert out_deg.min() >= 1, f"{(out_deg == 0).sum()} data nodes without encoder edge"
        assert in_deg.min() >= 1, f"{(in_deg == 0).sum()} hidden nodes without encoder edge"
        print("CHECK C pass")
    if (s, t) == ("hidden", "data"):
        assert in_deg.min() == 3 and in_deg.max() == 3
        print("CHECK D pass")
    if (s, t) == ("hidden", "hidden"):
        assert in_deg.min() >= 1
        print("CHECK E pass")
json.dump(summ, open(OUT.replace(".pt", "_summary.json"), "w"), indent=1)

fig, ax = plt.subplots(1, 2, figsize=(13, 6))
deg = np.degrees
for a, zoom in zip(ax, [False, True]):
    a.scatter(deg(graph["lres"].x[:, 1]), deg(graph["lres"].x[:, 0]), s=4 if zoom else 0.5, c="tab:orange", label="lres 12.5 km (3,249)")
    a.scatter(deg(graph["hidden"].x[:, 1]), deg(graph["hidden"].x[:, 0]), s=6 if zoom else 0.6, c="tab:blue", label="hidden ~10 km (4,096)")
    if zoom:
        dx = graph["data"].x.numpy(); m = (deg(dx[:, 0]) < 42.6) & (deg(dx[:, 1]) < 4.6)
        a.scatter(deg(dx[m, 1]), deg(dx[m, 0]), s=1, c="k", label="data 2.5 km")
        for (s, t, col) in [("data", "hidden", "tab:green"), ("hidden", "hidden", "tab:red")]:
            ei = graph[(s, "to", t)].edge_index.numpy(); xs, xt = graph[s].x.numpy()[ei[0]], graph[t].x.numpy()[ei[1]]
            mm = (deg(xt[:, 0]) < 42.5) & (deg(xt[:, 1]) < 4.5)
            for p, q in zip(xs[mm][:400], xt[mm][:400]):
                a.plot(deg([p[1], q[1]]), deg([p[0], q[0]]), c=col, lw=0.4)
        a.set_xlim(3.8, 4.7); a.set_ylim(42.05, 42.7); a.set_title("SW corner: encoder (green), processor (red)")
    else:
        a.set_title("walps256 graph nodes")
    a.set_xlabel("lon"); a.set_ylabel("lat"); a.legend(loc="upper right", fontsize=7, markerscale=4)
fig.tight_layout(); fig.savefig(OUT.replace(".pt", ".png"), dpi=110)
print("saved", OUT, OUT.replace(".pt", ".png"))
