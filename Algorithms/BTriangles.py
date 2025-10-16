# SignalT_BalancedTriangles.py
# Algorithm 3: Balanced triangles + signal propagation based NI
# Thesis: "Improving Community Detection in Signed Networks Using LPA Based on Node Importance"

import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from collections import defaultdict
import time
import os

# --- Dataset Paths ---
DATASETS = [
    (r"C:\Users\Erisa\Documents\Project\pythonFiles\DataSet\network_village_A.csv", "network_village_A"),
    (r"C:\Users\Erisa\Documents\Project\pythonFiles\DataSet\congress.csv", "congress"),
    (r"C:\Users\Erisa\Documents\Project\pythonFiles\DataSet\bitcoinalpha.csv", "bitcoinalpha"),
]

# --- Parameters ---
alpha = 0.7
beta = 0.3
lambda_pos = 1.0
lambda_neg = 1.0
MAX_ITER = 100
EPS = 1e-6
out_dir = r"C:\Users\Erisa\Documents\Project\pythonFiles\Data"

for path, tag in DATASETS:
    print(f"\n=== Running on: {tag} ===")

    df = pd.read_csv(path, header=None)
    if df.shape[1] == 3:
        df.columns = ["u", "v", "sign"]
        df["weight"] = 1.0
    else:
        df.columns = ["u", "v", "sign", "weight"]
    df = df.groupby(["u", "v", "sign"], as_index=False).agg({"weight": "sum"})

    G = nx.DiGraph()
    for _, row in df.iterrows():
        G.add_edge(row["u"], row["v"], sign=int(row["sign"]), weight=float(row["weight"]))

    V = list(G.nodes())
    n = len(V)
    print("Nodes:", n, " Edges:", G.number_of_edges())

    def count_balanced_directed_triangles(G, v):
        count = 0.0
        for u in G.successors(v):
            for w in G.successors(u):
                if G.has_edge(w, v):
                    s1 = G[v][u]["sign"]
                    s2 = G[u][w]["sign"]
                    s3 = G[w][v]["sign"]
                    if s1 * s2 * s3 > 0:
                        w1 = G[v][u]["weight"]
                        w2 = G[u][w]["weight"]
                        w3 = G[w][v]["weight"]
                        count += min(w1, w2, w3)
        return count

    def signal_propagation_score(G, v):
        score = 0.0
        for u in G.predecessors(v):
            d = G[u][v]
            gamma = lambda_pos if d["sign"] > 0 else lambda_neg
            score += gamma * d["weight"]
        return score

    balanced = {v: count_balanced_directed_triangles(G, v) for v in V}
    signal = {v: signal_propagation_score(G, v) for v in V}

    b_vals = np.array(list(balanced.values()), dtype=float)
    s_vals = np.array(list(signal.values()), dtype=float)
    b_vals = (b_vals - b_vals.min()) / np.ptp(b_vals) if np.ptp(b_vals) > 0 else np.zeros_like(b_vals)
    s_vals = (s_vals - s_vals.min()) / np.ptp(s_vals) if np.ptp(s_vals) > 0 else np.zeros_like(s_vals)
    NI = {v: alpha * b_vals[i] + beta * s_vals[i] for i, v in enumerate(V)}

    labels = {v: v for v in V}
    for it in range(MAX_ITER):
        changed = False
        for v in sorted(V, key=lambda x: -NI[x]):
            lw = defaultdict(float)
            for u in G.predecessors(v):
                d = G[u][v]
                gamma = 1.0 if d["sign"] > 0 else lambda_neg
                lw[labels[u]] += gamma * NI[u] * d["weight"]

            if not lw:
                continue

            max_val = max(lw.values())
            max_labels = [lab for lab, val in lw.items() if abs(val - max_val) < 1e-6]
            new_label = max(max_labels, key=lambda lab: sum(NI[x] for x in V if labels[x] == lab))

            if new_label != labels[v]:
                labels[v] = new_label
                changed = True
        print(f"Iter {it+1:02d} done. Changed: {changed}")
        if not changed:
            break

    label_map = {}
    cid = 0
    labels_compact = {}
    for v in V:
        if labels[v] not in label_map:
            label_map[labels[v]] = cid
            cid += 1
        labels_compact[v] = label_map[labels[v]]

    num_comms = len(set(labels_compact.values()))

    node_idx = {v: i for i, v in enumerate(V)}
    W = np.zeros((n, n))
    for u, v, d in G.edges(data=True):
        i, j = node_idx[u], node_idx[v]
        W[i, j] = d["sign"] * d["weight"]
    labels_idx = {node_idx[v]: labels_compact[v] for v in V}

    def signed_modularity_directed(W, labels_idx):
        n = W.shape[0]
        W_pos = np.where(W > 0, W, 0.0)
        W_neg = np.where(W < 0, -W, 0.0)
        m_pos = W_pos.sum()
        m_neg = W_neg.sum()
        m = m_pos + m_neg
        if m == 0: return 0.0
        Q = 0.0
        for i in range(n):
            for j in range(n):
                if labels_idx[i] == labels_idx[j]:
                    Aij = W[i, j]
                    kout_i_pos = W_pos[i, :].sum()
                    kin_j_pos = W_pos[:, j].sum()
                    kout_i_neg = W_neg[i, :].sum()
                    kin_j_neg = W_neg[:, j].sum()
                    P_pos = kout_i_pos * kin_j_pos / m_pos if m_pos > 0 else 0.0
                    P_neg = kout_i_neg * kin_j_neg / m_neg if m_neg > 0 else 0.0
                    Q += Aij - (P_pos - P_neg)
        return Q / m

    def frustration(W, labels_idx):
        frust = 0
        total = 0
        n = W.shape[0]
        for i in range(n):
            for j in range(n):
                if W[i, j] != 0:
                    total += 1
                    same = labels_idx[i] == labels_idx[j]
                    if same and W[i, j] < 0:
                        frust += 1
                    elif not same and W[i, j] > 0:
                        frust += 1
        return frust, frust / total if total > 0 else 0.0

    Q = signed_modularity_directed(W, labels_idx)
    frust_abs, frust_ratio = frustration(W, labels_idx)

    # --- Save CSV ---
    out_csv = f"{out_dir}\\communities_signalT_{tag}.csv"
    pd.DataFrame({"node": list(V), "community": [labels_compact[v] for v in V]}).to_csv(out_csv, index=False)

    print("\n----- Signal-T Results -----")
    print(f"Dataset: {tag}")
    print(f"Nodes: {n}, Edges: {G.number_of_edges()}")
    print(f"Communities: {num_comms}")
    print(f"Signed modularity (directed): {Q:.6f}")
    print(f"Frustration (abs, ratio): {frust_abs}, {frust_ratio:.4f}")

    # --- Save PNG ---
    pos = nx.spring_layout(G, seed=42)
    colors = [labels_compact[v] for v in G.nodes()]
    plt.figure(figsize=(8, 6))
    nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=60, cmap=plt.cm.Set1)
    nx.draw_networkx_edges(G, pos, alpha=0.3, arrows=False)
    plt.title(f"Signal-T Communities — {tag}")
    plt.axis("off")
    out_png = f"{out_dir}\\communities_signalT_{tag}.png"
    plt.savefig(out_png, dpi=300, bbox_inches="tight")
    plt.show()
    plt.close()
