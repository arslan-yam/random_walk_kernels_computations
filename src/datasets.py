"""TU datasets as sparse walk matrices: labels, attributes, A or P, without networkx.

A Graph keeps local edge lists (both directions are added when matrices are
built), optional vertex labels, edge labels, vertex attributes and edge
attributes. walk_matrices() turns a dataset into the inputs of every kernel:
    labels="none"       one matrix W per graph (unlabeled RWK);
    labels="edge"       {edge label: W^(l)};
    labels="vertex"     {(lab(x), lab(y)): W^(l)}  (arc labels from vertex labels);
    labels="composite"  {(lab(x), edge label, lab(y)): W^(l)}.
Arc labels give the vertex-labeled RWK for walks of length >= 1; the length-0
term is v^T w for both graphs (no vertex-label match), the same for every
method, so all estimators and exact solvers target the same kernel.
matrix="A" keeps edge weights (1 by default), matrix="P" divides each row by
the total weighted degree (labeled matrices share that degree, as in the paper).

The registry lists the datasets the experiments use. APPROVED are the ones
already downloaded with the user's approval; PENDING need approval before
anyone downloads them (scripts/download_data.py refuses them without --pending).
LRGB lists the Long Range Graph Benchmark peptides, converted from SMILES by
scripts/convert_peptides.py into tu_datasets/<name>/<name>.npz: Peptides-func (10 binary
tasks, task "multilabel") and Peptides-struct (11 regression targets, task
"multiregression"), y of shape (graphs, targets), Dataset.split the LRGB split
(0 train, 1 valid, 2 test); the -full variants label atoms and bonds by all OGB features.
"""

from dataclasses import dataclass, field
from pathlib import Path
from urllib.request import urlopen
import zipfile

import numpy as np
import scipy.sparse as sp

TU_URL = "https://www.chrsmrrs.com/graphkerneldatasets/{name}.zip"

# name: (task, has vertex labels, has edge labels, has vertex attributes)
APPROVED = {
    "MUTAG": "edge+vertex", "PTC_MR": "edge+vertex", "AIDS": "edge+vertex", "ENZYMES": "vertex+attr",
    "NCI1": "vertex", "PROTEINS": "vertex+attr", "Mutagenicity": "edge+vertex", "DD": "vertex",
    "ZINC_test": "edge+vertex (regression)", "BZR_MD": "edge+vertex (complete, distances)",
    "COX2_MD": "edge+vertex (complete, distances)", "DHFR_MD": "edge+vertex (complete, distances)",
    "ER_MD": "edge+vertex (complete, distances)", "Cuneiform": "edge+vertex+attr",
    "Letter-low": "attr", "Letter-med": "attr", "Letter-high": "attr", "Fingerprint": "attr",
}
PENDING = {
    "PROTEINS_full": "vertex+attr (29-d)", "SYNTHETICnew": "vertex+attr", "Synthie": "vertex+attr",
    "FRANKENSTEIN": "attr (780-d)", "BZR": "vertex+attr (3-d coordinates)", "COX2": "vertex+attr (3-d)",
    "DHFR": "vertex+attr (3-d)",
}
LRGB = {
    "Peptides-func": "edge+vertex (atom, bond type; multilabel, 10 tasks)",
    "Peptides-struct": "edge+vertex (atom, bond type; 11 regression targets)",
    "Peptides-func-full": "edge+vertex (9 OGB atom / 3 bond features)",
    "Peptides-struct-full": "edge+vertex (9 OGB atom / 3 bond features)",
}
# datasets with the same graphs and labels in the same order (only the targets differ): one exact Gram
SAME_GRAPHS = {"Peptides-struct": "Peptides-func", "Peptides-struct-full": "Peptides-func-full"}
LABEL_MODES = ("none", "edge", "vertex", "composite")


@dataclass
class Graph:
    n: int
    edges: np.ndarray                       # (E, 2) local vertex ids, each undirected edge once
    vlab: np.ndarray | None = None          # (n,) int
    elab: np.ndarray | None = None          # (E,) int
    X: np.ndarray | None = None             # (n, d) vertex attributes
    eattr: np.ndarray | None = None         # (E, d') edge attributes


@dataclass
class Dataset:
    name: str
    graphs: list
    y: np.ndarray
    task: str
    info: dict = field(default_factory=dict)
    split: np.ndarray | None = None         # fixed benchmark split (LRGB: 0 train, 1 valid, 2 test)


def download(name, root="tu_datasets"):
    """Fetch and unpack a TU archive (login node only: compute nodes have no internet)."""
    root = Path(root)
    directory = root / name
    if (directory / f"{name}_graph_indicator.txt").exists():
        return directory
    root.mkdir(parents=True, exist_ok=True)
    archive = root / f"{name}.zip"
    if not archive.exists():
        with urlopen(TU_URL.format(name=name), timeout=300) as response:
            archive.write_bytes(response.read())
    with zipfile.ZipFile(archive) as zf:
        for member in zf.namelist():
            target = (root / member).resolve()
            if root.resolve() not in target.parents and target != root.resolve():
                raise ValueError(f"unsafe path in {archive}: {member}")
        zf.extractall(root)
    return directory


def _read(path, dtype=float):
    return np.loadtxt(path, delimiter=",", dtype=dtype, ndmin=2)


def load_tu(name, root="tu_datasets", min_class_size=0, drop_empty=True):
    """Read a TU dataset that is already on disk (never downloads)."""
    d = Path(root) / name
    f = lambda suffix: d / f"{name}_{suffix}.txt"
    if not f("graph_indicator").exists():
        raise FileNotFoundError(f"{f('graph_indicator')} missing; run scripts/download_data.py on the login node")
    gi = np.loadtxt(f("graph_indicator"), dtype=int, ndmin=1)
    A = _read(f("A"), int)
    if f("graph_labels").exists():
        task = "classification"
        _, y = np.unique(np.loadtxt(f("graph_labels"), dtype=int, ndmin=1), return_inverse=True)
    else:
        task = "regression"
        y = _read(f("graph_attributes"))[:, 0]
    n_graphs = len(y)
    sizes = np.bincount(gi, minlength=n_graphs + 1)[1:]
    first = np.r_[0, np.cumsum(sizes)[:-1]]
    vlab = np.unique(_read(f("node_labels"), int), axis=0, return_inverse=True)[1].ravel() \
        if f("node_labels").exists() else None
    X = _read(f("node_attributes")) if f("node_attributes").exists() else None
    elab = np.unique(_read(f("edge_labels"), int), axis=0, return_inverse=True)[1].ravel() \
        if f("edge_labels").exists() else None
    eattr = _read(f("edge_attributes")) if f("edge_attributes").exists() else None
    g_of_edge = gi[A[:, 0] - 1] - 1
    if np.any(gi[A[:, 1] - 1] - 1 != g_of_edge):
        raise ValueError(f"{name}: an edge connects different graphs")
    # TU lists both directions of every edge; keep u <= v once (first occurrence).
    u, v = A[:, 0] - 1, A[:, 1] - 1
    keep = u <= v
    _, first_idx = np.unique(np.c_[u, v][keep], axis=0, return_index=True)
    sel = np.flatnonzero(keep)[np.sort(first_idx)]
    order = np.argsort(g_of_edge[sel], kind="stable")
    sel = sel[order]
    bounds = np.searchsorted(g_of_edge[sel], np.arange(n_graphs + 1))
    graphs = []
    for g in range(n_graphs):
        o, n = first[g], sizes[g]
        idx = sel[bounds[g]:bounds[g + 1]]
        graphs.append(Graph(int(n), np.c_[u[idx], v[idx]] - o,
                            None if vlab is None else vlab[o:o + n],
                            None if elab is None else elab[idx],
                            None if X is None else X[o:o + n],
                            None if eattr is None else eattr[idx]))
    keep = np.array([g.n > 0 for g in graphs]) if drop_empty else np.ones(n_graphs, bool)
    if min_class_size and task == "classification":
        classes, counts = np.unique(y[keep], return_counts=True)
        keep &= np.isin(y, classes[counts >= min_class_size])
    dropped = int(n_graphs - keep.sum())
    graphs = [g for g, k in zip(graphs, keep) if k]
    y = y[keep]
    if task == "classification":
        y = np.unique(y, return_inverse=True)[1]
    info = {"n_graphs": len(graphs), "dropped": dropped, "mean_nodes": float(np.mean([g.n for g in graphs])),
            "max_nodes": int(max(g.n for g in graphs)), "mean_edges": float(np.mean([len(g.edges) for g in graphs])),
            "vertex_labels": vlab is not None, "edge_labels": elab is not None,
            "vertex_attributes": None if X is None else int(X.shape[1]),
            "edge_attributes": None if eattr is None else int(eattr.shape[1])}
    return Dataset(name, graphs, y, task, info)


def load_npz(name, root="tu_datasets"):
    """Read a dataset written by scripts/convert_peptides.py (never downloads)."""
    path = Path(root) / name / f"{name}.npz"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing; run scripts/convert_peptides.py")
    with np.load(path, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}                  # each f[k] decompresses the whole array
    n, m = z["n"], z["m"]
    vo, eo = np.r_[0, np.cumsum(n)], np.r_[0, np.cumsum(m)]
    graphs = [Graph(int(n[g]), z["edges"][eo[g]:eo[g + 1]], z["vlab"][vo[g]:vo[g + 1]], z["elab"][eo[g]:eo[g + 1]])
              for g in range(len(n))]
    info = {"n_graphs": len(graphs), "dropped": 0, "mean_nodes": float(n.mean()), "max_nodes": int(n.max()),
            "mean_edges": float(m.mean()), "vertex_labels": True, "edge_labels": True,
            "vertex_attributes": None, "edge_attributes": None, "targets": [str(t) for t in z["targets"]]}
    return Dataset(name, graphs, z["y"], str(z["task"]), info, z["split"])


def load(name, root="tu_datasets"):
    """Dataset-specific conventions of the paper (Fingerprint: drop classes below 20 graphs)."""
    if name in LRGB:
        return load_npz(name, root)
    return load_tu(name, root, min_class_size=20 if name == "Fingerprint" else 0)


def available_label_modes(data):
    modes = ["none"]
    if data.info["edge_labels"]:
        modes.append("edge")
    if data.info["vertex_labels"]:
        modes.append("vertex")
    if data.info["edge_labels"] and data.info["vertex_labels"]:
        modes.append("composite")
    return modes


def edge_weights(graph, weight=None):
    """Edge weights: None -> 1; "attr0" -> first edge attribute; callable(graph) -> array."""
    if weight is None:
        return np.ones(len(graph.edges))
    if weight == "attr0":
        return graph.eattr[:, 0].astype(float)
    return np.asarray(weight(graph), dtype=float)


def walk_matrices(data, matrix="A", labels="none", weight=None):
    """One W (labels="none") or one {arc label: W^(l)} per graph, see the module docstring."""
    if labels not in LABEL_MODES:
        raise ValueError(f"labels must be one of {LABEL_MODES}")
    codes = {}
    out = []
    for g in data.graphs:
        n = g.n
        w = edge_weights(g, weight)
        if np.any(w < 0) or not np.isfinite(w).all():
            raise ValueError("edge weights must be finite and nonnegative")
        a, b = g.edges[:, 0], g.edges[:, 1]
        loops = a == b
        rows = np.r_[a, b[~loops]]
        cols = np.r_[b, a[~loops]]
        vals = np.r_[w, w[~loops]]
        deg = np.bincount(rows, weights=vals, minlength=n)
        if matrix == "P":
            vals = vals / np.where(deg[rows] > 0, deg[rows], 1.0)
        elif matrix != "A":
            raise ValueError("matrix must be 'A' or 'P'")
        if labels == "none":
            W = sp.csr_matrix((vals, (rows, cols)), shape=(n, n))
            if matrix == "P" and np.any(deg == 0):
                W = W + sp.diags((deg == 0).astype(float), format="csr")   # absorbing isolates, as utils.normalized_adj_matrix
            out.append(W)
            continue
        el = np.r_[g.elab, g.elab[~loops]] if labels in ("edge", "composite") else None
        if labels == "edge":
            keys = el
        else:
            vl = g.vlab
            if vl is None:
                raise ValueError(f"{data.name} has no vertex labels")
            keys = (np.c_[vl[rows], vl[cols]] if labels == "vertex" else np.c_[vl[rows], el, vl[cols]])
        if labels == "edge":
            ids = np.array([codes.setdefault(int(k), len(codes)) for k in keys], dtype=int)
        else:
            ids = np.array([codes.setdefault(tuple(int(t) for t in k), len(codes)) for k in keys], dtype=int)
        mats = {}
        for lab in np.unique(ids):
            s = ids == lab
            mats[int(lab)] = sp.csr_matrix((vals[s], (rows[s], cols[s])), shape=(n, n))
        out.append(mats)
    return out


def boundary(data, kind="uniform", seed=42):
    """Start/stop vectors v = w; uniform 1/n, or normalized |N(0,1)| (normal, as in the paper's Fig. 1)."""
    rng = np.random.default_rng(seed)
    vs, ws = [], []
    for g in data.graphs:
        if kind == "uniform":
            v = np.full(g.n, 1.0 / g.n)
            vs.append(v); ws.append(v.copy())
        elif kind == "normal":
            a, b = np.abs(rng.standard_normal(g.n)), np.abs(rng.standard_normal(g.n))
            vs.append(a / a.sum()); ws.append(b / b.sum())
        else:
            raise ValueError("boundary kind must be uniform or normal")
    return vs, ws


def subset(data, indices):
    idx = np.asarray(indices)
    return Dataset(data.name, [data.graphs[i] for i in idx], data.y[idx], data.task, dict(data.info),
                   None if data.split is None else data.split[idx])
