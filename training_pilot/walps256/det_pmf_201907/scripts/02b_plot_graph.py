#!/usr/bin/env python3
"""
02b_plot_graph.py -- picture of the walps256 graph: nodes AND the edges of one hidden node.

Path : /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/det_201907/scripts/02b_plot_graph.py
Run  : bash /scratch/project_465003133/adriaens/ANEMOI_downscaling/containers/run.sh python 02b_plot_graph.py      (login node, ~30 s; reads the existing .pt)
Output: /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/graphs/walps256_hidden10km_edges.png
Panels
  (a) whole domain: coarse 12.5 km input points (orange, 57x57, reach 2 cells beyond the target domain),
      hidden nodes (blue, 64x64), outline of the 2.5 km target domain (black)
  (b) interior zoom around hidden node (row 32, col 32) and (c) SW-corner zoom around hidden node (row 0, col 0):
      black dots = 2.5 km data points, blue = hidden nodes, orange = coarse points,
      green  = ENCODER edges data -> this hidden node (every fine point within ~7.9 km),
      red    = PROCESSOR edges hidden -> this hidden node (its neighbours within ~15 km),
      purple = DECODER edges hidden -> 3 example fine points (each fine point reads its 3 nearest hidden nodes)
  The hidden node is drawn as a star. Hidden nodes ARE fine points: fine row 2+4r, col 2+4c.
"""
import numpy as np, torch
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
G = torch.load("/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/graphs/walps256_hidden10km.pt", weights_only=False)
deg = np.degrees
X = {k: deg(G[k].x.numpy()) for k in ["data", "hidden", "lres"]}       # (n, 2) = lat, lon in degrees
E = {k: G[k].edge_index.numpy() for k in [("data", "to", "hidden"), ("hidden", "to", "hidden"), ("hidden", "to", "data")]}
fine = lambda R, C: R * 256 + C
hid = lambda r, c: r * 64 + c

fig, ax = plt.subplots(1, 3, figsize=(19, 6.3))
a = ax[0]
a.scatter(X["lres"][:, 1], X["lres"][:, 0], s=1.5, c="tab:orange", label="coarse input 12.5 km (57x57)")
a.scatter(X["hidden"][:, 1], X["hidden"][:, 0], s=0.6, c="tab:blue", label="hidden ~10 km (64x64)")
d2 = X["data"].reshape(256, 256, 2)
edge = np.concatenate([d2[0], d2[:, -1], d2[-1, ::-1], d2[::-1, 0]])
a.plot(edge[:, 1], edge[:, 0], "k-", lw=1, label="2.5 km target domain (256x256)")
a.set_title("(a) walps256 nodes"); a.legend(fontsize=7, markerscale=5, loc="lower right"); a.set_xlabel("lon"); a.set_ylabel("lat")

def zoom(a, r, c, title):
    h0 = hid(r, c); la0, lo0 = X["hidden"][h0]
    dla, dlo = 0.16, 0.16 / np.cos(np.radians(la0))
    box = lambda P: (np.abs(P[:, 0] - la0) < dla) & (np.abs(P[:, 1] - lo0) < dlo)
    for k, s, col, lab in [("data", 4, "k", "data 2.5 km"), ("hidden", 40, "tab:blue", "hidden"), ("lres", 40, "tab:orange", "coarse 12.5 km")]:
        m = box(X[k]); a.scatter(X[k][m, 1], X[k][m, 0], s=s, c=col, label=lab, zorder=3 if k == "data" else 4)
    ei = E[("data", "to", "hidden")]; sel = ei[1] == h0
    for s_ in ei[0, sel]:
        p, q = X["data"][s_], X["hidden"][h0]; a.plot([p[1], q[1]], [p[0], q[0]], c="tab:green", lw=0.7, zorder=2)
    nenc = int(sel.sum())
    ei = E[("hidden", "to", "hidden")]; sel = (ei[1] == h0) & (ei[0] != h0)
    for s_ in ei[0, sel]:
        p, q = X["hidden"][s_], X["hidden"][h0]; a.plot([p[1], q[1]], [p[0], q[0]], c="tab:red", lw=2, zorder=2)
    nproc = int(sel.sum())
    ei = E[("hidden", "to", "data")]
    R0, C0 = 2 + 4 * r, 2 + 4 * c
    ex = [fine(min(R0 + 3, 255), min(C0 + 1, 255)), fine(max(R0 - 2, 0), max(C0 - 2, 0)), fine(min(R0 + 2, 255), max(C0 - 3, 0))]
    for t_ in ex:
        for s_ in ei[0, ei[1] == t_]:
            p, q = X["hidden"][s_], X["data"][t_]; a.plot([p[1], q[1]], [p[0], q[0]], c="tab:purple", lw=1.5, ls="--", zorder=5)
        a.scatter(X["data"][t_, 1], X["data"][t_, 0], s=30, facecolors="none", edgecolors="tab:purple", zorder=6)
    a.scatter([lo0], [la0], marker="*", s=260, c="tab:blue", edgecolors="k", zorder=7, label="hidden node (row %d, col %d) = fine (%d,%d)" % (r, c, R0, C0))
    a.plot([], [], c="tab:green", label="encoder: %d fine points -> star" % nenc)
    a.plot([], [], c="tab:red", lw=2, label="processor: %d neighbours -> star" % nproc)
    a.plot([], [], c="tab:purple", ls="--", label="decoder: 3 nearest hidden -> fine point (circles)")
    a.set_xlim(lo0 - dlo, lo0 + dlo); a.set_ylim(la0 - dla, la0 + dla); a.set_aspect(1 / np.cos(np.radians(la0)))
    a.set_title(title); a.legend(fontsize=7, loc="upper left", framealpha=0.9); a.set_xlabel("lon"); a.set_ylabel("lat")
    print(title, "| encoder in-degree", nenc, "| processor neighbours", nproc)

zoom(ax[1], 32, 32, "(b) interior: edges of one hidden node")
zoom(ax[2], 0, 0, "(c) SW corner: edges of the corner hidden node")
fig.tight_layout(); fig.savefig("/scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/graphs/walps256_hidden10km_edges.png", dpi=110)
print("saved /scratch/project_465003133/adriaens/ANEMOI_downscaling/training_pilot/walps256/graphs/walps256_hidden10km_edges.png")
