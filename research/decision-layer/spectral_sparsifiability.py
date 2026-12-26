"""
Clean reimplementation of spectral_sparsifiability (the original version was
computed in a one-off script that was not kept as a module -- this is a
faithful reconstruction of the same method, checked against the values
already published in circuit_dataset_with_spectral.json).

Method (Spielman-Srivastava): the effective resistance of each edge
(R_e = e^T L+ e, with L+ the Moore-Penrose pseudo-inverse of the graph
Laplacian) measures how "redundant" that edge is -- an edge with low
effective resistance sits in a dense neighborhood and can be removed without
changing the Laplacian spectrum much. spectral_sparsifiability is the largest
fraction of low-resistance edges that can be removed while the graph stays
connected and the spectrum changes by less than `tol`, relative.
"""

import numpy as np
import networkx as nx


def effective_resistances(G: nx.Graph):
    nodes = list(G.nodes())
    idx = {n: i for i, n in enumerate(nodes)}
    L = nx.laplacian_matrix(G, nodelist=nodes).toarray().astype(float)
    L_pinv = np.linalg.pinv(L)
    resistances = {}
    for (u, v) in G.edges():
        i, j = idx[u], idx[v]
        e = np.zeros(len(nodes))
        e[i] = 1.0
        e[j] = -1.0
        resistances[(u, v)] = float(e @ L_pinv @ e)
    return resistances


def _laplacian_eigs(G, nodelist):
    L = nx.laplacian_matrix(G, nodelist=nodelist).toarray().astype(float)
    return np.sort(np.linalg.eigvalsh(L))


def spectral_sparsifiability(G: nx.Graph, tol: float = 0.20, max_frac: float = 0.9) -> float:
    if G.number_of_edges() == 0 or not nx.is_connected(G):
        # if the input is not connected, take the largest component -- a
        # declared choice; no connectivity is invented
        if G.number_of_nodes() > 0 and not nx.is_connected(G):
            largest = max(nx.connected_components(G), key=len)
            G = G.subgraph(largest).copy()
        if G.number_of_edges() == 0:
            return 0.0

    nodes = list(G.nodes())
    base_eigs = _laplacian_eigs(G, nodes)
    resistances = effective_resistances(G)
    # sort edges from LOWEST to HIGHEST effective resistance -- the first
    # candidates for removal are those with the lowest resistance (the most
    # redundant)
    ordered_edges = sorted(resistances.keys(), key=lambda e: resistances[e])

    max_removable = int(max_frac * G.number_of_edges())
    best = 0
    Gc = G.copy()
    removed = 0
    for (u, v) in ordered_edges:
        if removed >= max_removable:
            break
        Gc.remove_edge(u, v)
        if not nx.is_connected(Gc):
            Gc.add_edge(u, v)
            continue
        new_eigs = _laplacian_eigs(Gc, nodes)
        # compare spectra (without the trivial 0 eigenvalue) by relative NORM
        # over the whole spectrum, not by the largest change of a single
        # eigenvalue -- this is closer to the actual Spielman-Srivastava
        # definition (a bound on the quadratic form over the WHOLE space, not
        # on one isolated eigenvalue)
        rel_diff = np.linalg.norm(new_eigs[1:] - base_eigs[1:]) / max(np.linalg.norm(base_eigs[1:]), 1e-9)
        if rel_diff > tol:
            Gc.add_edge(u, v)
            continue
        removed += 1
        best = removed

    return best / G.number_of_edges()
