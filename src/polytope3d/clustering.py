"""Group obstacle points into clusters. Labels are integers per point; -1 means noise."""

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree
from scipy.spatial import cKDTree

from polytope3d.reconstruction import project_points

CLUSTER_METHODS = ("euclidean", "dbscan", "adaptive_dbscan", "hdbscan", "depth_cc")


def _check(points, eps, min_points):
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must be (N, 3)")
    if eps <= 0 or min_points < 1:
        raise ValueError("need eps > 0 and min_points >= 1")


def _components(n, i, j):
    """Connected-component label of each of n nodes, given edges (i[k], j[k])."""
    graph = coo_matrix((np.ones(len(i)), (i, j)), shape=(n, n))
    return connected_components(graph, directed=False)[1]


def _relabel_by_size(labels, min_size):
    """Renumber clusters 0..K-1 from largest to smallest; clusters below min_size become -1."""
    valid = labels >= 0
    if not valid.any():
        return np.full(len(labels), -1, dtype=np.int64)
    counts = np.bincount(labels[valid])
    keep = np.flatnonzero(counts >= min_size)
    order = keep[np.argsort(-counts[keep], kind="stable")]
    mapping = np.full(len(counts), -1, dtype=np.int64)
    mapping[order] = np.arange(len(order))
    return np.where(valid, mapping[np.where(valid, labels, 0)], -1)


def euclidean_labels(points, eps=0.05, min_points=20):
    """Euclidean clustering: points closer than eps are linked; linked groups are clusters.

    Groups smaller than min_points are labelled -1 (noise).
    """
    _check(points, eps, min_points)
    n = len(points)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    pairs = cKDTree(points).query_pairs(eps, output_type="ndarray")
    labels = _components(n, pairs[:, 0], pairs[:, 1])
    return _relabel_by_size(labels, min_points)


def dbscan_labels(points, eps=0.05, min_points=10):
    """DBSCAN: only dense (core) points can connect clusters, so thin bridges do not merge them."""
    _check(points, eps, min_points)
    n = len(points)
    if n == 0:
        return np.empty(0, dtype=np.int64)
    tree = cKDTree(points)
    core = tree.query_ball_point(points, eps, return_length=True) >= min_points
    pairs = tree.query_pairs(eps, output_type="ndarray")
    i, j = pairs[:, 0], pairs[:, 1]

    both_core = core[i] & core[j]
    labels = np.full(n, -1, dtype=np.int64)
    if core.any():
        comp = _components(n, i[both_core], j[both_core])
        labels[core] = comp[core]

    mixed = core[i] != core[j]
    if mixed.any():
        c = np.where(core[i[mixed]], i[mixed], j[mixed])
        b = np.where(core[i[mixed]], j[mixed], i[mixed])
        dist = np.linalg.norm(points[c] - points[b], axis=1)
        order = np.lexsort((dist, b))
        b, c = b[order], c[order]
        first = np.r_[True, b[1:] != b[:-1]]
        labels[b[first]] = labels[c[first]]
    return _relabel_by_size(labels, 1)


def adaptive_dbscan_labels(points, eps=0.05, min_points=10):
    """Range-adaptive DBSCAN in (X/Z, Y/Z, ln Z) coordinates.

    Matches stereo geometry: `eps` equals metres at Z = 1.0 m, tightens automatically
    for near objects (preventing merges), and relaxes with Z for far objects.
    """
    _check(points, eps, min_points)
    if len(points) == 0:
        return np.empty(0, dtype=np.int64)
    z = np.maximum(points[:, 2].astype(np.float64), 0.1)
    scaled = np.column_stack([points[:, 0] / z, points[:, 1] / z, np.log(z)])
    return dbscan_labels(scaled, eps=eps, min_points=min_points)


def hdbscan_labels(points, eps=0.05, min_points=10):
    """Pure-SciPy HDBSCAN (mutual-reachability MST + Excess-of-Mass stability).

    Extracts persistent clusters across varying densities and naturally rejects thin
    noise bridges between foreground and background objects.
    """
    _check(points, eps, min_points)
    n = len(points)
    if n < min_points:
        return np.full(n, -1, dtype=np.int64)

    min_samples = max(2, min(min_points, max(3, min_points // 2)))
    tree = cKDTree(points)
    k_graph = min(n, max(2 * min_points + 1, 25))
    dists, nbrs = tree.query(points, k=k_graph)
    core_d = dists[:, min(min_samples, k_graph - 1)]

    src = np.repeat(np.arange(n), k_graph - 1)
    dst = nbrs[:, 1:].ravel()
    d = dists[:, 1:].ravel()
    mr = np.maximum(np.maximum(core_d[src], core_d[dst]), d)
    cap = max(eps * 4.0, 0.35)
    keep = mr <= cap
    if not keep.any():
        return np.full(n, -1, dtype=np.int64)

    graph = coo_matrix((mr[keep], (src[keep], dst[keep])), shape=(n, n))
    mst = minimum_spanning_tree(graph).tocoo()
    if mst.nnz == 0:
        return np.full(n, -1, dtype=np.int64)

    order = np.argsort(mst.data)
    u_arr, v_arr, w_arr = mst.row[order], mst.col[order], mst.data[order]

    parent = np.arange(n, dtype=np.int64)
    size = np.ones(n, dtype=np.int64)
    cid = np.full(n, -1, dtype=np.int64)
    next_cid = 0
    birth, stability, children = {}, {}, {}

    def find(par, x):
        while par[x] != x:
            par[x] = par[par[x]]
            x = par[x]
        return x

    for u, v, w in zip(u_arr, v_arr, w_arr):
        ru, rv = find(parent, int(u)), find(parent, int(v))
        if ru == rv:
            continue
        lam = 1.0 / max(float(w), 1e-6)
        su, sv = int(size[ru]), int(size[rv])
        cu, cv = int(cid[ru]), int(cid[rv])

        if su < min_points and sv < min_points:
            if su < sv:
                ru, rv = rv, ru
            parent[rv] = ru
            size[ru] = su + sv
            if size[ru] >= min_points:
                cid[ru] = next_cid
                birth[next_cid] = lam
                stability[next_cid] = 0.0
                children[next_cid] = []
                next_cid += 1
        elif su >= min_points and sv < min_points:
            stability[cu] += sv * max(0.0, birth[cu] - lam)
            parent[rv] = ru
            size[ru] = su + sv
        elif sv >= min_points and su < min_points:
            stability[cv] += su * max(0.0, birth[cv] - lam)
            parent[ru] = rv
            size[rv] = su + sv
        else:
            stability[cu] += su * max(0.0, birth[cu] - lam)
            stability[cv] += sv * max(0.0, birth[cv] - lam)
            new_c = next_cid
            next_cid += 1
            birth[new_c] = lam
            stability[new_c] = 0.0
            children[new_c] = [cu, cv]
            if su < sv:
                ru, rv = rv, ru
            parent[rv] = ru
            size[ru] = su + sv
            cid[ru] = new_c

    if next_cid == 0:
        return np.full(n, -1, dtype=np.int64)

    selected = set(range(next_cid))
    total_stab = dict(stability)
    for c in range(next_cid):
        if children[c]:
            child_sum = sum(total_stab[ch] for ch in children[c])
            if child_sum >= total_stab[c]:
                total_stab[c] = child_sum
                selected.discard(c)
            else:
                stack = list(children[c])
                while stack:
                    ch = stack.pop()
                    selected.discard(ch)
                    stack.extend(children[ch])

    parent2 = np.arange(n, dtype=np.int64)
    size2 = np.ones(n, dtype=np.int64)
    cid2 = np.full(n, -1, dtype=np.int64)
    next_c2 = 0
    labels = np.full(n, -1, dtype=np.int64)
    comp_pts = {i: [i] for i in range(n)}

    for u, v, _ in zip(u_arr, v_arr, w_arr):
        ru, rv = find(parent2, int(u)), find(parent2, int(v))
        if ru == rv:
            continue
        su, sv = int(size2[ru]), int(size2[rv])
        cu, cv = int(cid2[ru]), int(cid2[rv])
        if su < min_points and sv < min_points:
            if su < sv:
                ru, rv = rv, ru
            parent2[rv] = ru
            size2[ru] = su + sv
            comp_pts[ru].extend(comp_pts.pop(rv))
            if size2[ru] >= min_points:
                cid2[ru] = next_c2
                if next_c2 in selected:
                    for pt in comp_pts[ru]:
                        labels[pt] = next_c2
                next_c2 += 1
        elif su >= min_points and sv < min_points:
            parent2[rv] = ru
            size2[ru] = su + sv
            pts_v = comp_pts.pop(rv)
            comp_pts[ru].extend(pts_v)
            if cu in selected:
                for pt in pts_v:
                    labels[pt] = cu
        elif sv >= min_points and su < min_points:
            parent2[ru] = rv
            size2[rv] = su + sv
            pts_u = comp_pts.pop(ru)
            comp_pts[rv].extend(pts_u)
            if cv in selected:
                for pt in pts_u:
                    labels[pt] = cv
        else:
            new_c = next_c2
            next_c2 += 1
            if su < sv:
                ru, rv = rv, ru
            parent2[rv] = ru
            size2[ru] = su + sv
            comp_pts[ru].extend(comp_pts.pop(rv))
            cid2[ru] = new_c
            if new_c in selected:
                for pt in comp_pts[ru]:
                    labels[pt] = new_c

    return _relabel_by_size(labels, min_points)


def depth_cc_labels(frame, points, min_range, max_range, eps=0.06, min_points=20):
    """2.5D Depth-Image Connected Components on the 2D depth grid.

    Links 4-connected valid pixels whose depth differs by at most `eps` metres, then maps
    each 3D point in `points` to its 2D component label. Immune to 3D diagonal chaining.
    """
    _check(points, eps, min_points)
    if len(points) == 0:
        return np.empty(0, dtype=np.int64)

    d = frame.depth.astype(np.float32, copy=False)
    h, w = d.shape
    valid = np.isfinite(d) & (d >= min_range) & (d <= max_range)
    idx_map = np.full((h, w), -1, dtype=np.int64)
    n_valid = int(valid.sum())
    if n_valid == 0:
        return np.full(len(points), -1, dtype=np.int64)
    idx_map[valid] = np.arange(n_valid, dtype=np.int64)

    # 4-connected edges where depth jump <= eps
    h_ok = valid[:, :-1] & valid[:, 1:] & (np.abs(d[:, :-1] - d[:, 1:]) <= eps)
    v_ok = valid[:-1, :] & valid[1:, :] & (np.abs(d[:-1, :] - d[1:, :]) <= eps)
    src = np.concatenate([idx_map[:, :-1][h_ok], idx_map[:-1, :][v_ok]])
    dst = np.concatenate([idx_map[:, 1:][h_ok], idx_map[1:, :][v_ok]])

    comp = _components(n_valid, src, dst)
    label_img = np.full((h, w), -1, dtype=np.int64)
    label_img[valid] = comp

    uv = np.round(project_points(points, frame.intrinsics)).astype(np.int64)
    u = np.clip(uv[:, 0], 0, w - 1)
    v = np.clip(uv[:, 1], 0, h - 1)
    raw_labels = label_img[v, u]
    return _relabel_by_size(raw_labels, min_points)


def cluster_indices(labels):
    """List of index arrays, one per cluster (label 0, 1, 2, ...), noise excluded."""
    n_clusters = labels.max() + 1 if len(labels) else 0
    return [np.flatnonzero(labels == k) for k in range(n_clusters)]


def propagate_labels(coarse_points, coarse_labels, fine_points, max_dist):
    """Give each fine point the label of its nearest coarse point, or -1 if farther than max_dist."""
    if len(coarse_points) == 0:
        return np.full(len(fine_points), -1, dtype=np.int64)
    dist, idx = cKDTree(coarse_points).query(fine_points)
    return np.where(dist <= max_dist, coarse_labels[idx], -1)
