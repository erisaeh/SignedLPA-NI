# -*- coding: utf-8 -*-
# Optimized Signal-T: Balanced Triangles + Signal Propagation + Post-Merge

import os
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from collections import defaultdict, Counter

# ------------- Config -------------------
DATASETS = {
    "network_village_A": r"C:\Users\Erisa\Documents\Project\pythonFiles\DataSet\network_village_A.csv",
    "congress": r"C:\Users\Erisa\Documents\Project\pythonFiles\DataSet\congress.csv",
    "bitcoinalpha": r"C:\Users\Erisa\Documents\Project\pythonFiles\DataSet\bitcoinalpha.csv",
}
ALPHA = 0.5
BETA = 0.5
MAX_ITER = 30
SEED = 42
MIN_COMMUNITY_SIZE = 5

# ------------- Helper Functions -------------------
def count_balanced_triangles(G, v):
    count = 0
    for u in G.predecessors(v):
        for w in G.successors(v):
            if G.has_edge(u, w):
                s1, s2, s3 = G[u][v]["sign"], G[v][w]["sign"], G[u][w]["sign"]
                if s1 * s2 * s3 > 0:
                    count += 1
    return count

def signal_strength(G, v):
    return sum(G[u][v]["sign"] * G[u][v]["weight"] for u in G.predecessors(v))

def normalize(d):
    vals = np.array(list(d.values()), dtype=float)
    minv, maxv = vals.min(), vals.max()
    return {k: (v - minv) / (maxv - minv) if maxv > minv else 0.0 for k, v in d.items()}

def signed_modularity_directed(W, labels_idx):
    n = W.shape[0]
    W_pos, W_neg = np.where(W > 0, W, 0), np.where(W < 0, -W, 0)
    m_pos, m_neg = W_pos.sum(), W_neg.sum()
    m = m_pos + m_neg
    kout_pos, kin_pos = W_pos.sum(axis=1), W_pos.sum(axis=0)
    kout_neg, kin_neg = W_neg.sum(axis=1), W_neg.sum(axis=0)
    Q = 0.0
    for i in range(n):
        for j in range(n):
            if labels_idx[i] == labels_idx[j]:
                Aij = W[i, j]
                P_pos = kout_pos[i] * kin_pos[j] / m_pos if m_pos else 0
                P_neg = kout_neg[i] * kin_neg[j] / m_neg if m_neg else 0
                Q += Aij - (P_pos - P_neg)
    return Q / m if m > 0 else 0.0

def frustration_directed(W, labels_idx):
    frust, total = 0, 0
    for i in range(W.shape[0]):
        for j in range(W.shape[1]):
            if W[i, j] != 0:
                total += 1
                same = labels_idx[i] == labels_idx[j]
                if (same and W[i, j] < 0) or (not same and W[i, j] > 0):
                    frust += 1
    return frust, frust / total if total > 0 else 0

def merge_small_communities(labels_compact, NI, min_size):
    comm2nodes = defaultdict(list)
    for node, comm in labels_compact.items():
        comm2nodes[comm].append(node)
    small_comms = [c for c, nodes in comm2nodes.items() if len(nodes) < min_size]
    for sc in small_comms:
        nodes = comm2nodes[sc]
        # Try to assign to highest NI neighbor community
        for node in nodes:
            neighbor_labels = Counter()
            for neighbor in G.predecessors(node):
                neighbor_comm = labels_compact.get(neighbor)
                if neighbor_comm != sc:
                    neighbor_labels[neighbor_comm] += NI[neighbor]
            if neighbor_labels:
                best_comm = neighbor_labels.most_common(1)[0][0]
                labels_compact[node] = best_comm
    return labels_compact

# ------------- Main Loop -------------------
for name, path in DATASETS.items():
    print(f"\n=== Running on: {name} ===")
    df = pd.read_csv(path, header=None)
    df.columns = ["u", "v", "sign"] if df.shape[1] == 3 else ["u", "v", "sign", "weight"]
    if "weight" not in df.columns:
        df["weight"] = 1.0
    df = df.groupby(["u", "v", "sign"], as_index=False).agg({"weight": "sum"})

    G = nx.DiGraph()
    for _, row in df.iterrows():
        G.add_edge(row["u"], row["v"], sign=int(row["sign"]), weight=float(row["weight"]))

    V = list(G.nodes())
    node_index = {v: i for i, v in enumerate(V)}
    n = len(V)

    print(f"Nodes: {n}, Edges: {G.number_of_edges()}")

    # Node Importance
    NI_bal = normalize({v: count_balanced_triangles(G, v) for v in V})
    NI_sig = normalize({v: signal_strength(G, v) for v in V})
    NI = {v: ALPHA * NI_bal[v] + BETA * NI_sig[v] for v in V}

    # LPA
    labels = {v: v for v in V}
    for it in range(MAX_ITER):
        changed = False
        for v in sorted(V, key=lambda x: -NI[x]):
            neighbor_labels = Counter()
            for u in G.predecessors(v):
                d = G[u][v]
                neighbor_labels[labels[u]] += d["sign"] * d["weight"] * NI[u]
            if neighbor_labels:
                max_val = max(neighbor_labels.values())
                best = [l for l, val in neighbor_labels.items() if abs(val - max_val) < 1e-9]
                chosen = max(best)
                if chosen != labels[v]:
                    labels[v] = chosen
                    changed = True
        print(f"Iter {it+1:02d} done. Changed: {changed}")
        if not changed: break

    # Compact labels
    unique_labels = {lab: i for i, lab in enumerate(set(labels.values()))}
    labels_compact = {v: unique_labels[labels[v]] for v in V}

    # Post-processing merge
    labels_compact = merge_small_communities(labels_compact, NI, MIN_COMMUNITY_SIZE)

    # Re-compact
    unique_labels = {lab: i for i, lab in enumerate(set(labels_compact.values()))}
    labels_compact = {v: unique_labels[lab] for v, lab in labels_compact.items()}

    # Evaluation
    W = np.zeros((n, n))
    for u, v, d in G.edges(data=True):
        i, j = node_index[u], node_index[v]
        W[i, j] = d["sign"] * d["weight"]

    labels_idx = {node_index[v]: labels_compact[v] for v in V}
    Q = signed_modularity_directed(W, labels_idx)
    frust_abs, frust_ratio = frustration_directed(W, labels_idx)

    # Save results
    df_out = pd.DataFrame({"node": V, "community": [labels_compact[v] for v in V]})
    out_csv = os.path.join(os.path.dirname(path), f"communities_signalT_{name}.csv")
    df_out.to_csv(out_csv, index=False)

    try:
        UG = G.to_undirected()
        pos = nx.spring_layout(UG, seed=SEED)
        plt.figure(figsize=(10, 8))
        comm_colors = [labels_compact[v] for v in UG.nodes()]
        nx.draw_networkx_nodes(UG, pos, node_size=60, node_color=comm_colors, cmap="tab20")
        nx.draw_networkx_edges(UG, pos, width=0.3, alpha=0.2)
        plt.axis('off')
        out_img = os.path.join(os.path.dirname(path), f"communities_signalT_{name}.png")
        plt.savefig(out_img, dpi=200, bbox_inches="tight")
        plt.show()
        print("Visualization saved to:", out_img)
    except Exception as e:
        print("Visualization failed:", e)

    print("\n----- Signal-T Results -----")
    print(f"Dataset: {name}")
    print("Communities:", len(set(labels_compact.values())))
    print(f"Signed modularity (directed): {Q:.6f}")
    print(f"Frustration (abs, ratio): {frust_abs}, {frust_ratio:.4f}")

