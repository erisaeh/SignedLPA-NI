# -*- coding: utf-8 -*-
# Algorithm 1: PCA-based NI + LPA (Batch version for 3 datasets)

import time
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import os

# ---------- Batch Dataset Paths ----------
DATASETS = [
    (r"C:\Users\Erisa\Documents\Project\pythonFiles\DataSet\network_village_A.csv", "network_village_A"),
    (r"C:\Users\Erisa\Documents\Project\pythonFiles\DataSet\congress.csv", "congress"),
    (r"C:\Users\Erisa\Documents\Project\pythonFiles\DataSet\bitcoinalpha.csv", "bitcoinalpha")
]

SAVE_CSV = True
SAVE_VIZ = True
SEED = 42
MAX_ITER = 100

for DATA_PATH, TAG in DATASETS:
    print(f"\n=== Running on: {TAG} ===")
    df = pd.read_csv(DATA_PATH, header=None)
    df.columns = ["u", "v", "sign"] if df.shape[1] == 3 else ["u", "v", "sign", "weight"]
    if "weight" not in df.columns:
        df["weight"] = 1.0
    df = df.groupby(["u", "v", "sign"], as_index=False).agg({"weight": "sum"})

    G = nx.DiGraph()
    for _, row in df.iterrows():
        G.add_edge(row["u"], row["v"], sign=int(row["sign"]), weight=float(row["weight"]))

    V = list(G.nodes())
    n = len(V)
    print("Nodes:", n, "Edges:", G.number_of_edges())

    num_neg = sum(1 for _, _, d in G.edges(data=True) if d["sign"] < 0)
    neg_ratio = num_neg / G.number_of_edges()
    lambda_neg = 1.0 - neg_ratio
    lambda_pos = 1.0
    print(f"Negative edges: {num_neg}  neg_ratio: {neg_ratio:.4f}  lambda_neg: {lambda_neg:.4f}")

    deg_total = dict(G.degree())
    deg_pos = {v: sum(1 for _,_,d in G.edges(v, data=True) if d["sign"] > 0) for v in V}
    deg_neg = {v: sum(1 for _,_,d in G.edges(v, data=True) if d["sign"] < 0) for v in V}
    kshell = nx.core_number(G.to_undirected())
    btw = nx.betweenness_centrality(G)
    close = nx.closeness_centrality(G)
    UG = G.to_undirected()
    if not nx.is_connected(UG):
        largest_cc = max(nx.connected_components(UG), key=len)
        UG = UG.subgraph(largest_cc).copy()
    ecc_map = nx.eccentricity(UG)
    ecc = {v: ecc_map.get(v, 0.0) for v in V}


    def signal_score(G, v):
        score = 0.0
        for u in G.predecessors(v):
            sign = G[u][v]["sign"]
            weight = G[u][v]["weight"]
            gamma = lambda_pos if sign > 0 else lambda_neg
            score += gamma * weight
        return score

    def balanced_triangles(G, v):
        count = 0
        for u in G.successors(v):
            for w in G.successors(u):
                if G.has_edge(w, v):
                    s1 = G[v][u]["sign"]
                    s2 = G[u][w]["sign"]
                    s3 = G[w][v]["sign"]
                    if s1 * s2 * s3 > 0:
                        count += 1
        return count

    sigprop = {v: signal_score(G, v) for v in V}
    triangles = {v: balanced_triangles(G, v) for v in V}

    X = []
    for v in V:
        X.append([
            deg_total[v], deg_pos[v], deg_neg[v], kshell[v],
            btw[v], close[v], ecc[v], sigprop[v], triangles[v]
        ])
    X = np.array(X)
    X_norm = StandardScaler().fit_transform(X)
    pca = PCA(n_components=1)
    w = pca.fit(X_norm).components_[0]
    NI = {v: float(X_norm[i].dot(w)) for i, v in enumerate(V)}
    print("NI computed using PCA.")

    labels = {v: v for v in V}
    for it in range(MAX_ITER):
        changed, stable = False, 0
        nodes_ordered = sorted(V, key=lambda x: -NI[x])
        label_sum = defaultdict(float)
        for v in V:
            label_sum[labels[v]] += NI[v]

        for v in nodes_ordered:
            lw = defaultdict(float)
            for u in G.predecessors(v):
                d = G[u][v]
                gamma = 1.0 if d["sign"] > 0 else lambda_neg
                lw[labels[u]] += gamma * NI[u] * d["weight"]

            if not lw:
                stable += 1
                continue

            max_val = max(lw.values())
            max_labels = [l for l, val in lw.items() if abs(val - max_val) < 1e-9]
            chosen = max(max_labels, key=lambda lab: label_sum[lab])
            if chosen != labels[v]:
                label_sum[labels[v]] -= NI[v]
                labels[v] = chosen
                label_sum[chosen] += NI[v]
                changed = True
            else:
                stable += 1
        if not changed or stable / n > 0.9:
            break

    label_map, cid = {}, 0
    labels_compact = {}
    for v in V:
        L = labels[v]
        if L not in label_map:
            label_map[L] = cid
            cid += 1
        labels_compact[v] = label_map[L]
    num_comms = len(set(labels_compact.values()))

    node_idx = {v: i for i, v in enumerate(V)}
    W = np.zeros((n, n))
    for u, v, d in G.edges(data=True):
        W[node_idx[u], node_idx[v]] = d["sign"] * d["weight"]

    labels_idx = {node_idx[v]: labels_compact[v] for v in V}

    def signed_modularity_directed(W, labels_idx):
        n = W.shape[0]
        W_pos = np.where(W > 0, W, 0)
        W_neg = np.where(W < 0, -W, 0)
        m_pos, m_neg = W_pos.sum(), W_neg.sum()
        m = m_pos + m_neg
        Q = 0.0
        for i in range(n):
            for j in range(n):
                if labels_idx[i] == labels_idx[j]:
                    Aij = W[i, j]
                    kout_i_pos = W_pos[i].sum()
                    kin_j_pos = W_pos[:, j].sum()
                    kout_i_neg = W_neg[i].sum()
                    kin_j_neg = W_neg[:, j].sum()
                    P_pos = (kout_i_pos * kin_j_pos / m_pos) if m_pos > 0 else 0
                    P_neg = (kout_i_neg * kin_j_neg / m_neg) if m_neg > 0 else 0
                    Q += Aij - (P_pos - P_neg)
        return Q / m if m > 0 else 0.0

    def frustration(W, labels_idx):
        fr, total = 0, 0
        for i in range(W.shape[0]):
            for j in range(W.shape[1]):
                if W[i, j] != 0:
                    total += 1
                    same = labels_idx[i] == labels_idx[j]
                    if same and W[i, j] < 0: fr += 1
                    elif not same and W[i, j] > 0: fr += 1
        return fr, fr / total if total > 0 else 0

    Q = signed_modularity_directed(W, labels_idx)
    fr_abs, fr_ratio = frustration(W, labels_idx)

    out_prefix = f"communities_algo1_{TAG}"
    if SAVE_CSV:
        out_csv = out_prefix + ".csv"
        pd.DataFrame({"node": V, "community": [labels_compact[v] for v in V]}).to_csv(out_csv, index=False)
        print("Communities saved to:", out_csv)

    if SAVE_VIZ:
        try:
            pos = nx.spring_layout(G, seed=SEED)
            plt.figure(figsize=(10, 8))
            color_map = {c: plt.cm.tab20(i % 20) for i, c in enumerate(set(labels_compact.values()))}
            node_colors = [color_map[labels_compact[v]] for v in G.nodes()]
            nx.draw_networkx(G, pos, node_color=node_colors, with_labels=False, node_size=40)
            plt.title(f"Communities detected ({num_comms}) — {TAG}")
            plt.axis("off")
            plt.savefig(out_prefix + ".png", dpi=200, bbox_inches="tight")
            plt.show()
            print("Visualization saved to:", out_prefix + ".png")
        except Exception as e:
            print("[!] Visualization failed:", e)

    print("\n----- Results -----")
    print("Dataset:", TAG)
    print("Nodes:", n, "Edges:", G.number_of_edges())
    print("Communities:", num_comms)
    print("Signed modularity (directed):", Q)
    print("Frustration (abs, ratio):", fr_abs, fr_ratio)
