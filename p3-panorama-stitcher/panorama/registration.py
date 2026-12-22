"""Pairwise matching of all images, automatic ordering via a maximum spanning tree,
transform chaining to a reference image and a global least-squares refinement."""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .features import Features, match
from .geometry import apply, fit_affine, fit_homography, focal_from_homography, ransac, to_cylinder


@dataclass
class Pair:
    i: int
    j: int
    idx: np.ndarray          # (M, 2) matched keypoint indices
    M: np.ndarray | None     # transform mapping image i -> image j
    inliers: np.ndarray | None
    n_matches: int
    n_inliers: int
    confident: bool


@dataclass
class Registration:
    transforms: dict                     # image index -> 3x3 transform into the reference frame
    reference: int
    order: list                          # left-to-right image indices
    discarded: list
    tree_edges: list
    pairs: dict = field(default_factory=dict)
    model: str = "homography"
    projection: str = "plane"
    focal: float | None = None
    rms_before: float | None = None
    rms_after: float | None = None


def _hull_frac(pts, size):
    if len(pts) < 3:
        return 0.0
    import cv2
    return cv2.contourArea(cv2.convexHull(pts.astype(np.float32))) / float(size[0] * size[1])


def _local_scale_ok(H, at, lo=0.5, hi=2.0):
    """Panorama shots share one zoom, so inside the overlap H must neither shrink
    nor blow up the image (singular values of its Jacobian at the inliers' centroid;
    far from the overlap a rotation legitimately stretches by 1/cos^2)."""
    x, y = at
    d = H[2, 0] * x + H[2, 1] * y + H[2, 2]
    if abs(d) < 1e-9:
        return False
    u, v = (H[0, 0] * x + H[0, 1] * y + H[0, 2]) / d, (H[1, 0] * x + H[1, 1] * y + H[1, 2]) / d
    J = np.array([[H[0, 0] - u * H[2, 0], H[0, 1] - u * H[2, 1]],
                  [H[1, 0] - v * H[2, 0], H[1, 1] - v * H[2, 1]]]) / d
    sv = np.linalg.svd(J, compute_uv=False)
    return lo < sv[1] and sv[0] < hi


def match_all(feats: list[Features], ransac_thresh=3.0, min_matches=12, min_spread=0.03, log=print):
    """Match every pair and decide which pairs really overlap.

    A pair is trusted when
      * n_inliers > 8 + 0.3 * n_matches (Brown & Lowe's probabilistic check),
      * the inliers spread over >= `min_spread` of each image (convex hull):
        one identical road sign in two unrelated photos gives many inliers
        packed into a tiny area, a real overlap does not,
      * the homography keeps the scale roughly constant (same zoom).
    """
    pairs = {}
    n = len(feats)
    for i in range(n):
        for j in range(i + 1, n):
            idx = match(feats[i], feats[j])
            if len(idx) < min_matches:
                pairs[(i, j)] = Pair(i, j, idx, None, None, len(idx), 0, False)
                continue
            H, inl = ransac(feats[i].pts[idx[:, 0]], feats[j].pts[idx[:, 1]], "homography", ransac_thresh,
                            rng=np.random.default_rng(i * 1000 + j))
            k = 0 if inl is None else int(inl.sum())
            ok = H is not None and k > 8 + 0.3 * len(idx) and k >= min_matches
            if ok:
                spread = min(_hull_frac(feats[i].pts[idx[inl, 0]], feats[i].size),
                             _hull_frac(feats[j].pts[idx[inl, 1]], feats[j].size))
                ok = spread >= min_spread and _local_scale_ok(H, feats[i].pts[idx[inl, 0]].mean(axis=0))
            pairs[(i, j)] = Pair(i, j, idx, H, inl, len(idx), k, ok)
    return pairs


def max_spanning_tree(n, pairs):
    """Kruskal on confident pairs, heaviest (most inliers) first."""
    parent = list(range(n))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    edges = []
    for (i, j), p in sorted(pairs.items(), key=lambda kv: -kv[1].n_inliers):
        if p.confident and find(i) != find(j):
            parent[find(i)] = find(j)
            edges.append((i, j))
    comps = {}
    for k in range(n):
        comps.setdefault(find(k), []).append(k)
    biggest = max(comps.values(), key=len)
    return [e for e in edges if e[0] in biggest], sorted(biggest)


def tree_centre(nodes, edges, pairs):
    adj = {k: [] for k in nodes}
    for i, j in edges:
        adj[i].append(j)
        adj[j].append(i)

    def ecc(s):
        dist = {s: 0}
        q = deque([s])
        while q:
            a = q.popleft()
            for b in adj[a]:
                if b not in dist:
                    dist[b] = dist[a] + 1
                    q.append(b)
        return max(dist.values())

    weight = {k: sum(p.n_inliers for (i, j), p in pairs.items() if k in (i, j) and p.confident) for k in nodes}
    return min(nodes, key=lambda k: (ecc(k), -weight[k])), adj


def chain(ref, adj, pair_tf):
    """Breadth-first from the reference: T_child = T_parent @ (child -> parent)."""
    T = {ref: np.eye(3)}
    q = deque([ref])
    while q:
        a = q.popleft()
        for b in adj[a]:
            if b in T:
                continue
            M_ba = pair_tf[(b, a)] if (b, a) in pair_tf else np.linalg.inv(pair_tf[(a, b)])
            T[b] = T[a] @ M_ba
            T[b] /= T[b][2, 2]
            q.append(b)
    return T


def _residuals_setup(nodes, pairs, pts_of, max_per_pair=200):
    obs = []
    for (i, j), p in pairs.items():
        if not p.confident or i not in nodes or j not in nodes:
            continue
        sel = p.idx[p.inliers]
        if len(sel) > max_per_pair:
            sel = sel[np.random.default_rng(i * 7 + j).choice(len(sel), max_per_pair, replace=False)]
        obs.append((i, j, pts_of(i)[sel[:, 0]], pts_of(j)[sel[:, 1]]))
    return obs


def rms(T, obs):
    r = [apply(T[i], a) - apply(T[j], b) for i, j, a, b in obs]
    r = np.concatenate(r) if r else np.zeros((0, 2))
    return float(np.sqrt((r ** 2).sum(axis=1).mean())) if len(r) else 0.0


def refine(T, ref, obs, model):
    """Global least squares over all transforms (a light bundle adjustment):
    every inlier match, in every overlapping pair, should land on the same
    panorama pixel. Chaining alone accumulates error along the tree."""
    from scipy.optimize import least_squares

    free = [k for k in sorted(T) if k != ref]
    if not free:
        return T
    npar = 8 if model == "homography" else 6

    def unpack(x):
        out = {ref: T[ref]}
        for n, k in enumerate(free):
            v = x[n * npar:(n + 1) * npar]
            out[k] = np.r_[v, 1.0].reshape(3, 3) if npar == 8 else np.vstack([v.reshape(2, 3), [0, 0, 1]])
        return out

    x0 = np.concatenate([(T[k] / T[k][2, 2]).ravel()[:npar] for k in free])

    def fun(x):
        Tx = unpack(x)
        return np.concatenate([(apply(Tx[i], a) - apply(Tx[j], b)).ravel() for i, j, a, b in obs])

    res = least_squares(fun, x0, loss="huber", f_scale=2.0, x_scale="jac", max_nfev=200)
    return unpack(res.x)


def register(feats: list[Features], projection="auto", focal=None, log=print, refine_global=True,
             ransac_thresh=3.0) -> Registration:
    n = len(feats)
    pairs = match_all(feats, ransac_thresh, log=log)
    edges, nodes = max_spanning_tree(n, pairs)
    discarded = [k for k in range(n) if k not in nodes]
    if len(nodes) < 2:
        raise RuntimeError("no two images overlap enough to be stitched")
    ref, adj = tree_centre(nodes, edges, pairs)

    # planar first: also used to estimate the focal length
    H = {(p.i, p.j): p.M for p in pairs.values() if p.confident}
    centres = {k: np.array(feats[k].size, float) / 2 for k in range(n)}
    if focal is None:
        fs = []
        for i, j in edges:
            ci, cj = centres[i], centres[j]
            Ti = np.array([[1, 0, ci[0]], [0, 1, ci[1]], [0, 0, 1]])
            Tj = np.array([[1, 0, -cj[0]], [0, 1, -cj[1]], [0, 0, 1]])
            f = focal_from_homography(Tj @ H[(i, j)] @ Ti)
            if f:
                fs.append(f)
        focal = float(np.median(fs)) if fs else 0.73 * max(feats[ref].size)
    T_plane = chain(ref, adj, H)

    if projection == "auto":
        # A plane can only show < 180 degrees and stretches badly well before that:
        # switch to a cylinder once the shots span more than ~100 degrees.
        angs = [np.degrees(np.arctan((apply(T_plane[k], centres[k][None])[0, 0] - centres[ref][0]) / focal))
                for k in nodes]
        hfov = np.degrees(2 * np.arctan(feats[ref].size[0] / 2 / focal))
        projection = "plane" if np.ptp(angs) + hfov <= 100 else "cylindrical"

    if projection == "plane":
        model, pts_of = "homography", (lambda k: feats[k].pts)
        T = T_plane
    else:
        model = "affine"
        cyl = {k: to_cylinder(feats[k].pts, focal, centres[k]) for k in nodes}
        pts_of = lambda k: cyl[k]  # noqa: E731
        A = {}
        for (i, j), p in pairs.items():
            if p.confident and i in nodes and j in nodes:
                sel = p.idx[p.inliers]
                M, inl = ransac(cyl[i][sel[:, 0]], cyl[j][sel[:, 1]], "affine", ransac_thresh,
                                rng=np.random.default_rng(i * 31 + j))
                if M is None:
                    p.confident = False
                    continue
                p.inliers = p.inliers.copy()
                p.inliers[np.flatnonzero(p.inliers)[~inl]] = False
                A[(i, j)] = M
        T = chain(ref, adj, A)

    obs = _residuals_setup(nodes, pairs, pts_of)
    before = rms(T, obs)
    if refine_global and len(nodes) > 2:
        T = refine(T, ref, obs, model)
    after = rms(T, obs)

    xs = {}
    for k in nodes:
        w, h = feats[k].size
        c = np.array([[w / 2, h / 2]])
        xs[k] = apply(T[k], to_cylinder(c, focal, centres[k]) if projection != "plane" else c)[0, 0]
    order = sorted(nodes, key=lambda k: xs[k])
    return Registration(T, ref, order, discarded, edges, pairs, model, projection, focal, before, after)
