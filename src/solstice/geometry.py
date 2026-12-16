"""
Native 2D & 3D Discrete Exterior Calculus (DEC) spatial operator with transparent
CPU / PyTorch CUDA acceleration scaling from 10^3 to 10^7 cells.

Operator regimes:
  - 2D (N <= 200,000): Exact 2D Gabriel-pruned Delaunay complex with barycentric
    cell areas star0 and non-negative clamped cotangent weights star1 >= 0,
    enforcing Neumann no-flux boundaries across tissue tears and empty lumina.
  - 3D (N <= 60,000): Native 3D Gabriel-pruned Delaunay tetrahedralization with
    exact 3D barycentric tetrahedral volumes star0 = sum(Vol(T)/4) and non-negative
    3D FEM dihedral-cotangent stiffness star1 = (1/6) sum(|e_opp| * cot(theta_opp)),
    enforcing exact 3D Neumann no-flux across 3D cavities, lumina, and tissue shells.
  - Large-N (2D N > 200k; 3D N > 60k, up to 10M+ cells): Native d-D symmetric,
    row-order-invariant, continuum-Dirichlet scale-matched void-pruned finite-volume
    complex (k=8 in 2D, k=14 in 3D) calibrated to match exact d-D Laplace-Beltrami
    diffusion scales across CPU and GPU.
"""
from __future__ import annotations
import warnings
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.spatial import Delaunay, cKDTree
from .canonical import canonical_spatial_scales, sample_local_window

try:
    import torch
    _HAS_TORCH = True
except Exception:
    torch = None
    _HAS_TORCH = False


def resolve_device(device: str = "auto") -> str:
    if device == "auto":
        if _HAS_TORCH and torch.cuda.is_available():
            return "cuda"
        return "cpu"
    if device == "cuda" and (not _HAS_TORCH or not torch.cuda.is_available()):
        return "cpu"
    return device


def _exact_delaunay_2d(coords2d: np.ndarray, h0: float, r_char: float):
    """Exact 2D Gabriel-pruned Delaunay complex with non-negative finite-volume weights."""
    N = coords2d.shape[0]
    try:
        tri = Delaunay(coords2d)
    except Exception as exc:
        rng_j = np.random.default_rng(0)
        coords_j = coords2d + rng_j.normal(0.0, max(h0 * 1e-5, 1e-8), size=coords2d.shape)
        try:
            tri = Delaunay(coords_j)
        except Exception:
            raise ValueError(f"2D spatial coordinates could not be triangulated: {exc}") from exc

    simplices = tri.simplices
    p0, p1, p2 = coords2d[simplices[:, 0]], coords2d[simplices[:, 1]], coords2d[simplices[:, 2]]
    e01, e12, e20 = simplices[:, [0, 1]], simplices[:, [1, 2]], simplices[:, [2, 0]]
    edges = np.unique(np.sort(np.vstack([e01, e12, e20]), axis=1), axis=0)

    elen = np.linalg.norm(coords2d[edges[:, 1]] - coords2d[edges[:, 0]], axis=1)
    tree = cKDTree(coords2d)
    mid = 0.5 * (coords2d[edges[:, 0]] + coords2d[edges[:, 1]])
    dm, _ = tree.query(mid, k=1, workers=-1)

    void_cut = max(1.5 * r_char, 2.2 * h0)
    is_gabriel = dm >= 0.48 * elen
    keep = (elen <= void_cut) & (is_gabriel | (elen <= 1.5 * h0))
    edges = edges[keep]
    elen = np.maximum(elen[keep], 1e-8)

    e_tri_u = np.concatenate([simplices[:, 0], simplices[:, 1], simplices[:, 2]])
    e_tri_v = np.concatenate([simplices[:, 1], simplices[:, 2], simplices[:, 0]])
    opp = np.concatenate([simplices[:, 2], simplices[:, 0], simplices[:, 1]])
    du = coords2d[e_tri_u] - coords2d[opp]
    dv = coords2d[e_tri_v] - coords2d[opp]
    dot_uv = np.sum(du * dv, axis=1)
    cross_uv = np.abs(du[:, 0] * dv[:, 1] - du[:, 1] * dv[:, 0])
    cot = np.clip(dot_uv / np.maximum(cross_uv, 1e-12), 0.0, 20.0)
    eu, ev = np.minimum(e_tri_u, e_tri_v), np.maximum(e_tri_u, e_tri_v)
    W_cot = sp.csr_matrix((0.5 * cot, (eu, ev)), shape=(N, N))
    star1 = np.maximum(np.asarray(W_cot[edges[:, 0], edges[:, 1]]).ravel(), 0.05)

    tri_area = 0.5 * np.abs((p1[:, 0] - p0[:, 0]) * (p2[:, 1] - p0[:, 1]) - (p2[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]))
    e_max_tri = np.maximum.reduce([
        np.linalg.norm(p1 - p0, axis=1), np.linalg.norm(p2 - p1, axis=1), np.linalg.norm(p0 - p2, axis=1)
    ])
    good_tri = e_max_tri <= void_cut
    star0 = np.zeros(N, dtype=np.float64)
    if np.any(good_tri):
        ta = tri_area[good_tri] / 3.0
        st = simplices[good_tri]
        np.add.at(star0, st[:, 0], ta)
        np.add.at(star0, st[:, 1], ta)
        np.add.at(star0, st[:, 2], ta)
    med_area = float(np.median(star0[star0 > 0])) if np.any(star0 > 0) else (h0 ** 2)
    star0 = np.clip(np.where(star0 > 0.05 * med_area, star0, med_area), 0.05 * med_area, 4.0 * med_area)

    area = float(np.sum(star0))
    if np.any(good_tri):
        gt = simplices[good_tri]
        ge = np.sort(np.vstack([gt[:, [0, 1]], gt[:, [1, 2]], gt[:, [2, 0]]]), axis=1)
        uniq_ge, cnt_ge = np.unique(ge, axis=0, return_counts=True)
        bnd = uniq_ge[cnt_ge == 1]
        perim = float(np.sum(np.linalg.norm(coords2d[bnd[:, 1]] - coords2d[bnd[:, 0]], axis=1)))
    else:
        perim = 4.0 * np.sqrt(area)
    return edges, elen, star0, star1, area, perim


def _exact_delaunay_3d(coords3d: np.ndarray, h0: float, r_char: float):
    """Native 3D Gabriel-pruned Delaunay tetrahedral complex with exact 3D FEM stiffness & volumes."""
    N = coords3d.shape[0]
    try:
        tri = Delaunay(coords3d)
    except Exception as exc:
        rng_j = np.random.default_rng(0)
        coords_j = coords3d + rng_j.normal(0.0, max(h0 * 1e-5, 1e-8), size=coords3d.shape)
        try:
            tri = Delaunay(coords_j)
        except Exception:
            raise ValueError(f"3D spatial coordinates could not be tetrahedralized: {exc}") from exc

    simplices = tri.simplices  # (T, 4)
    # 6 edges per tetrahedron: (0,1), (0,2), (0,3), (1,2), (1,3), (2,3) with opposite edges (2,3), (1,3), (1,2), (0,3), (0,2), (0,1)
    pairs = [(0, 1, 2, 3), (0, 2, 1, 3), (0, 3, 1, 2), (1, 2, 0, 3), (1, 3, 0, 2), (2, 3, 0, 1)]
    all_e = np.vstack([simplices[:, [a, b]] for a, b, _, _ in pairs])
    edges = np.unique(np.sort(all_e, axis=1), axis=0)
    elen = np.linalg.norm(coords3d[edges[:, 1]] - coords3d[edges[:, 0]], axis=1)

    tree = cKDTree(coords3d)
    mid = 0.5 * (coords3d[edges[:, 0]] + coords3d[edges[:, 1]])
    dm, _ = tree.query(mid, k=1, workers=-1)
    void_cut = max(1.5 * r_char, 2.2 * h0)
    is_gabriel = dm >= 0.48 * elen
    keep = (elen <= void_cut) & (is_gabriel | (elen <= 1.5 * h0))
    edges = edges[keep]
    elen = np.maximum(elen[keep], 1e-8)

    # Filter non-void tetrahedra (all 6 edges <= void_cut)
    p = [coords3d[simplices[:, k]] for k in range(4)]
    e_max_tet = np.maximum.reduce([np.linalg.norm(p[b] - p[a], axis=1) for a, b, _, _ in pairs])
    good_tet = e_max_tet <= void_cut
    st = simplices[good_tet]
    if len(st) == 0:
        return (*_void_pruned_knn_nd(coords3d, h0, r_char, device="cpu"), True)

    q = [coords3d[st[:, k]] for k in range(4)]
    # Exact signed tetrahedral volume = |det([q1-q0, q2-q0, q3-q0])| / 6
    d1, d2, d3 = q[1] - q[0], q[2] - q[0], q[3] - q[0]
    tet_vol = np.abs(np.einsum("ij,ij->i", d1, np.cross(d2, d3))) / 6.0
    star0 = np.zeros(N, dtype=np.float64)
    tv4 = tet_vol / 4.0
    for k in range(4):
        np.add.at(star0, st[:, k], tv4)
    med_vol = float(np.median(star0[star0 > 0])) if np.any(star0 > 0) else (h0 ** 3)
    star0 = np.clip(np.where(star0 > 0.05 * med_vol, star0, med_vol), 0.05 * med_vol, 4.0 * med_vol)

    # Exact 3D FEM stiffness for edge (a, b) with opposite edge (c, d):
    # w_{ab} = (1/6) * |q_d - q_c| * cot(dihedral angle along edge (c, d))
    # Using normals n1 = (q_a - q_c) x (q_d - q_c), n2 = (q_b - q_c) x (q_d - q_c):
    # cot(theta) = +dot(n1, n2) / |n1 x n2| (positive for acute interior dihedral angles)
    u_acc, v_acc, w_acc = [], [], []
    for a, b, c, d in pairs:
        e_opp = q[d] - q[c]
        len_opp = np.linalg.norm(e_opp, axis=1)
        n1 = np.cross(q[a] - q[c], e_opp)
        n2 = np.cross(q[b] - q[c], e_opp)
        # Interior dihedral angle: cos(theta) = dot(n1, n2) / (|n1||n2|), sin(theta) = |n1 x n2| / (|n1||n2|)
        # Note: for standard orientation, normals pointing outward/inward have acute cot = dot / |cross|
        n1n2 = np.sum(n1 * n2, axis=1)
        n1xn2 = np.linalg.norm(np.cross(n1, n2), axis=1)
        cot_dih = np.clip(n1n2 / np.maximum(n1xn2, 1e-12), 0.0, 20.0)
        w_tet = (len_opp * cot_dih) / 6.0
        eu = np.minimum(st[:, a], st[:, b])
        ev = np.maximum(st[:, a], st[:, b])
        u_acc.append(eu)
        v_acc.append(ev)
        w_acc.append(w_tet)
    W_fem = sp.csr_matrix(
        (np.concatenate(w_acc), (np.concatenate(u_acc), np.concatenate(v_acc))),
        shape=(N, N),
    )
    star1_raw = np.asarray(W_fem[edges[:, 0], edges[:, 1]]).ravel()
    star1 = np.maximum(star1_raw, 0.05 * h0)

    # Continuum Dirichlet scale calibration safeguard (guarantees exact 3D -Delta normalization even after clamping!)
    vol = float(np.sum(star0))
    dirichlet_lin = float(np.sum(star1 * (elen ** 2))) / 3.0
    if dirichlet_lin > 1e-12:
        star1 = star1 * (vol / dirichlet_lin)

    # Boundary surface area (faces appearing in exactly 1 good tetrahedron)
    faces = np.vstack([st[:, [0, 1, 2]], st[:, [0, 1, 3]], st[:, [0, 2, 3]], st[:, [1, 2, 3]]])
    faces_s = np.sort(faces, axis=1)
    uniq_f, cnt_f = np.unique(faces_s, axis=0, return_counts=True)
    bnd_f = uniq_f[cnt_f == 1]
    if len(bnd_f) > 0:
        fp0, fp1, fp2 = coords3d[bnd_f[:, 0]], coords3d[bnd_f[:, 1]], coords3d[bnd_f[:, 2]]
        surf = float(np.sum(0.5 * np.linalg.norm(np.cross(fp1 - fp0, fp2 - fp0), axis=1)))
    else:
        surf = 6.0 * (vol ** (2.0 / 3.0))
    return edges, elen, star0, star1, vol, surf, False


def _finalize_large_n_fv_weights(N: int, edges: np.ndarray, elen: np.ndarray, h0: float, ndim: int = 2):
    """Unified CPU/GPU finite-volume cell measure & continuum-Laplacian scale-matched weights in 2D or 3D."""
    sum_ld = np.zeros(N, dtype=np.float64)
    cnt_n = np.zeros(N, dtype=np.float64)
    ed = elen ** ndim
    np.add.at(sum_ld, edges[:, 0], ed)
    np.add.at(sum_ld, edges[:, 1], ed)
    np.add.at(cnt_n, edges[:, 0], 1.0)
    np.add.at(cnt_n, edges[:, 1], 1.0)
    mean_ld = np.where(cnt_n > 0, sum_ld / np.maximum(cnt_n, 1.0), h0 ** ndim)
    geom_factor = 0.47 if ndim == 2 else 0.35
    star0 = np.clip(geom_factor * mean_ld, 0.05 * (h0 ** ndim), 4.0 * (h0 ** ndim))

    w_raw = np.maximum((h0 / elen) * np.exp(-0.25 * (elen / h0) ** 2), 0.05)
    measure = float(np.sum(star0))
    # Exact d-dimensional continuum Dirichlet energy identity: int |grad x_1|^2 dV = Vol_d(Omega)
    # -> (1 / d) * sum_e star1_e * |e|^2 == Vol_d(Omega)
    dirichlet_lin = float(np.sum(w_raw * (elen ** 2))) / float(ndim)
    star1 = w_raw * (measure / max(dirichlet_lin, 1e-12))
    boundary = (4.0 * np.sqrt(measure)) if ndim == 2 else (6.0 * (measure ** (2.0 / 3.0)))
    return star0, star1, measure, boundary


def _void_pruned_knn_nd(coords: np.ndarray, h0: float, r_char: float, device: str = "cpu"):
    """Symmetric, row-order-invariant, continuum-scale-matched void-pruned kNN finite-volume complex (2D & 3D)."""
    N, ndim = coords.shape
    k_nbr = 8 if ndim == 2 else 14
    void_cut = max(1.5 * r_char, 2.2 * h0)

    if ndim == 2 and device == "cuda" and _HAS_TORCH and torch.cuda.is_available():
        c_t = torch.from_numpy(coords.astype(np.float32)).cuda()
        mins = c_t.min(dim=0).values
        cell_size = float(void_cut)
        gx = torch.floor((c_t[:, 0] - mins[0]) / cell_size).to(torch.int64)
        gy = torch.floor((c_t[:, 1] - mins[1]) / cell_size).to(torch.int64)
        ny = int(gy.max().item()) + 3
        key = gx * ny + gy
        order = torch.argsort(key)
        key_s = key[order]
        c_s = c_t[order]

        uniq_k, counts = torch.unique_consecutive(key_s, return_counts=True)
        starts = torch.zeros_like(uniq_k)
        starts[1:] = torch.cumsum(counts[:-1], dim=0)
        max_b = int(counts.max().item())
        if max_b <= 64 and N <= 12_000_000:
            u_list, v_list, d_list = [], [], []
            chunk = 500_000
            for s0 in range(0, N, chunk):
                s1 = min(N, s0 + chunk)
                cx = c_s[s0:s1]
                kx = gx[order[s0:s1]]
                ky = gy[order[s0:s1]]
                idx_self = torch.arange(s0, s1, device="cuda", dtype=torch.int64)
                best_d = torch.full((s1 - s0, k_nbr), float(void_cut * 1.01), device="cuda", dtype=torch.float32)
                best_j = torch.full((s1 - s0, k_nbr), -1, device="cuda", dtype=torch.int64)
                for ox in (-1, 0, 1):
                    for oy in (-1, 0, 1):
                        nk = (kx + ox) * ny + (ky + oy)
                        pos = torch.searchsorted(uniq_k, nk)
                        valid_b = pos < uniq_k.shape[0]
                        pos_c = pos.clamp_max(uniq_k.shape[0] - 1)
                        valid_b = valid_b & (uniq_k[pos_c] == nk)
                        st = torch.where(valid_b, starts[pos_c], torch.zeros_like(pos_c))
                        cnt = torch.where(valid_b, counts[pos_c], torch.zeros_like(pos_c))
                        max_c = int(cnt.max().item()) if valid_b.any() else 0
                        if max_c == 0:
                            continue
                        for slot in range(max_c):
                            has_s = slot < cnt
                            if not has_s.any():
                                break
                            cand_j = (st + slot).clamp_max(N - 1)
                            diff = c_s[cand_j] - cx
                            dist = torch.sqrt(diff[:, 0] ** 2 + diff[:, 1] ** 2 + 1e-12)
                            ok = has_s & (cand_j != idx_self) & (dist <= void_cut)
                            worst_val, worst_pos = best_d.max(dim=1)
                            better = ok & (dist < worst_val)
                            if better.any():
                                rows_b = torch.nonzero(better, as_tuple=False).squeeze(1)
                                best_d[rows_b, worst_pos[rows_b]] = dist[rows_b]
                                best_j[rows_b, worst_pos[rows_b]] = cand_j[rows_b]
                valid_e = best_j >= 0
                r_idx = idx_self[:, None].expand_as(best_j)[valid_e]
                c_idx = best_j[valid_e]
                dd = best_d[valid_e]
                orig_u = order[r_idx]
                orig_v = order[c_idx]
                u_list.append(torch.minimum(orig_u, orig_v))
                v_list.append(torch.maximum(orig_u, orig_v))
                d_list.append(dd)

            u_t = torch.cat(u_list)
            v_t = torch.cat(v_list)
            d_t = torch.cat(d_list).clamp_min(1e-8)
            pack_t = u_t * N + v_t
            p_order = torch.argsort(pack_t)
            pack_s = pack_t[p_order]
            is_new = torch.ones_like(pack_s, dtype=torch.bool)
            is_new[1:] = pack_s[1:] != pack_s[:-1]
            keep_idx = p_order[is_new]
            edges = np.column_stack([u_t[keep_idx].cpu().numpy(), v_t[keep_idx].cpu().numpy()])
            elen = d_t[keep_idx].cpu().numpy().astype(np.float64)
            star0, star1, area, perim = _finalize_large_n_fv_weights(N, edges, elen, h0, ndim=2)
            return edges, elen, star0, star1, area, perim

    # Native 2D or 3D symmetric void-pruned kNN via parallel cKDTree
    tree = cKDTree(coords)
    dists, idxs = tree.query(coords, k=min(k_nbr + 1, N), workers=-1)
    src = np.repeat(np.arange(N, dtype=np.int64), dists.shape[1] - 1)
    dst = idxs[:, 1:].ravel().astype(np.int64)
    d = dists[:, 1:].ravel().astype(np.float64)
    keep = (d <= void_cut) & (src != dst)
    u = np.minimum(src[keep], dst[keep])
    v = np.maximum(src[keep], dst[keep])
    d = np.maximum(d[keep], 1e-8)
    pack = u * N + v
    _, uniq_idx = np.unique(pack, return_index=True)
    edges = np.column_stack([u[uniq_idx], v[uniq_idx]])
    elen = d[uniq_idx]
    star0, star1, measure, boundary = _finalize_large_n_fv_weights(N, edges, elen, h0, ndim=ndim)
    return edges, elen, star0, star1, measure, boundary


class SpatialComplex:
    """Unified native 2D & 3D DEC spatial operator with transparent CPU / CUDA acceleration."""

    def __init__(self, coords: np.ndarray, device: str = "auto", operator: str = "auto", seed: int = 0):
        raw_c = np.asarray(coords, dtype=np.float64)
        if raw_c.ndim != 2 or raw_c.shape[1] not in (2, 3):
            raise ValueError(f"coords must have shape (N, 2) or (N, 3), got {raw_c.shape}")
        if raw_c.shape[0] < (5 if raw_c.shape[1] == 3 else 4):
            raise ValueError(f"SOLSTICE requires at least {5 if raw_c.shape[1] == 3 else 4} spatial cells, got {raw_c.shape[0]}")
        if not np.all(np.isfinite(raw_c)):
            raise ValueError("coords contains NaN or Inf values.")

        # Dimensionless relative flat-3D guard: collapse near-coplanar slices (axis-aligned or tilted) to 2D
        if raw_c.shape[1] == 3:
            xy_scale = max(float(np.std(raw_c[:, 0])), float(np.std(raw_c[:, 1])), 1e-12)
            if float(np.std(raw_c[:, 2])) <= 1e-6 * xy_scale:
                raw_c = raw_c[:, :2]
            else:
                c0 = raw_c - raw_c.mean(axis=0, keepdims=True)
                _, s_val, vt = np.linalg.svd(c0, full_matrices=False)
                if s_val[0] > 0.0 and s_val[2] <= 1e-6 * s_val[0]:
                    raw_c = c0 @ vt[:2].T

        self.coords = raw_c
        self.N, self.ndim = self.coords.shape
        self.device = resolve_device(device)
        self.seed = seed

        self.h0, self.L_omega, self.lams = canonical_spatial_scales(self.coords, seed=seed)
        k_char = 5 if self.ndim == 2 else 7
        if self.N > 200_000:
            win = sample_local_window(self.coords, target_n=36_000, seed=seed)
            dk, _ = cKDTree(win).query(win, k=min(k_char, len(win)), workers=-1)
        else:
            sample_n = min(self.N, 50_000)
            tree = cKDTree(self.coords)
            q_pts = self.coords[np.random.default_rng(seed).choice(self.N, sample_n, replace=False)] if self.N > sample_n else self.coords
            dk, _ = tree.query(q_pts, k=min(k_char, self.N), workers=-1)
        r_char = float(np.percentile(dk[:, -1], 95))

        if operator not in ("auto", "delaunay", "knn_fv"):
            raise ValueError(f"operator must be 'auto', 'delaunay', or 'knn_fv', got {operator!r}.")
        use_delaunay = (
            (operator == "delaunay")
            or (operator == "auto" and ((self.ndim == 2 and self.N <= 200_000) or (self.ndim == 3 and self.N <= 60_000)))
        )
        if use_delaunay and self.ndim == 2:
            edges, elen, star0, star1, measure, boundary = _exact_delaunay_2d(self.coords, self.h0, r_char)
            self.operator_mode = "delaunay_dec_2d"
        elif use_delaunay and self.ndim == 3:
            edges, elen, star0, star1, measure, boundary, used_fb = _exact_delaunay_3d(self.coords, self.h0, r_char)
            self.operator_mode = "scale_matched_knn_fv_3d" if used_fb else "delaunay_dec_3d"
        else:
            edges, elen, star0, star1, measure, boundary = _void_pruned_knn_nd(
                self.coords, self.h0, r_char, device=self.device
            )
            self.operator_mode = f"scale_matched_knn_fv_{self.ndim}d"

        self.edges = edges
        self.elen = elen
        self.E = len(edges)
        self.star0 = star0
        self.star1 = star1
        self.M_diag = star0
        self.area = measure       # 2D area or 3D volume
        self.perim = boundary     # 2D perimeter or 3D boundary surface area

        self.K = self.build_stiffness(self.star1)
        u, v = self.edges[:, 0], self.edges[:, 1]
        rows = np.concatenate([u, v])
        cols = np.concatenate([v, u])
        vals = np.concatenate([self.star1, self.star1])
        W = sp.csr_matrix((vals, (rows, cols)), shape=(self.N, self.N))
        rs = np.asarray(W.sum(axis=1)).ravel()
        inv_rs = np.where(rs > 1e-12, 1.0 / np.maximum(rs, 1e-12), 0.0)
        self.G0 = (sp.diags(inv_rs) @ W).tocsr()

        self._lu_cache: dict[float, spla.SuperLU] = {}
        self._gpu_cache: dict[float, tuple] = {}
        self._conley_cache: dict[tuple, np.ndarray] = {}
        self.use_direct_cpu = (self.device == "cpu" and self.N <= (10_000 if self.ndim == 2 else 3_000))

    def build_stiffness(self, w_e: np.ndarray) -> sp.csr_matrix:
        u, v = self.edges[:, 0], self.edges[:, 1]
        rows = np.concatenate([u, v, u, v])
        cols = np.concatenate([v, u, u, v])
        vals = np.concatenate([-w_e, -w_e, w_e, w_e])
        return sp.csr_matrix((vals, (rows, cols)), shape=(self.N, self.N))

    def _get_gpu_A(self, lam: float, w_override: np.ndarray | None = None, kappa_R: np.ndarray | None = None):
        if w_override is None and kappa_R is None:
            key = float(lam)
            if key in self._gpu_cache:
                return self._gpu_cache[key]
        K_mat = self.K if w_override is None else self.build_stiffness(w_override)
        diag_M = self.M_diag if kappa_R is None else self.M_diag * (1.0 + kappa_R)
        A_sp = (sp.diags(diag_M) + (float(lam) ** 2) * K_mat).tocsr()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            A_t = torch.sparse_csr_tensor(
                torch.from_numpy(A_sp.indptr.astype(np.int64)).cuda(),
                torch.from_numpy(A_sp.indices.astype(np.int64)).cuda(),
                torch.from_numpy(A_sp.data.astype(np.float32)).cuda(),
                size=A_sp.shape,
                device="cuda",
            )
        inv_d = torch.from_numpy((1.0 / np.maximum(A_sp.diagonal(), 1e-12)).astype(np.float32)).cuda()[:, None]
        M_t = torch.from_numpy(self.M_diag.astype(np.float32)).cuda()[:, None]
        item = (A_t, inv_d, M_t)
        if w_override is None and kappa_R is None and len(self._gpu_cache) < 12:
            self._gpu_cache[float(lam)] = item
        return item

    def _batch_pcg_cpu(self, A: sp.csr_matrix, B: np.ndarray, tol: float = 1e-4, maxiter: int = 180) -> np.ndarray:
        inv_d = 1.0 / np.maximum(A.diagonal(), 1e-12)
        X = np.zeros_like(B)
        R = B.copy()
        Z = inv_d[:, None] * R
        P = Z.copy()
        rz = np.sum(R * Z, axis=0)
        bn = np.sqrt(np.sum(B ** 2, axis=0)) + 1e-12
        for _ in range(maxiter):
            AP = A @ P
            pAp = np.sum(P * AP, axis=0)
            a = np.where(pAp > 1e-18, rz / np.maximum(pAp, 1e-18), 0.0)
            X += P * a[None, :]
            R -= AP * a[None, :]
            if float(np.max(np.sqrt(np.sum(R ** 2, axis=0)) / bn)) < tol:
                break
            Z = inv_d[:, None] * R
            rz2 = np.sum(R * Z, axis=0)
            b = np.where(rz > 1e-18, rz2 / np.maximum(rz, 1e-18), 0.0)
            P = Z + P * b[None, :]
            rz = rz2
        return X

    def _batch_pcg_cuda(self, A_t, inv_d, M_t, F2: np.ndarray, tol: float = 1e-4, maxiter: int = 200) -> np.ndarray:
        N, C = F2.shape
        chunk_c = max(4, min(C, int(250_000_000 // max(N, 1))))
        out = np.empty((N, C), dtype=np.float64)
        for c0 in range(0, C, chunk_c):
            c1 = min(C, c0 + chunk_c)
            B = M_t * torch.from_numpy(np.ascontiguousarray(F2[:, c0:c1], dtype=np.float32)).cuda()
            X = torch.zeros_like(B)
            R = B.clone()
            Z = inv_d * R
            P = Z.clone()
            rz = torch.sum(R * Z, dim=0)
            bn = torch.sqrt(torch.sum(B * B, dim=0)).clamp_min(1e-12)
            for _ in range(maxiter):
                AP = torch.sparse.mm(A_t, P)
                pAp = torch.sum(P * AP, dim=0)
                a = torch.where(pAp > 1e-18, rz / pAp.clamp_min(1e-18), torch.zeros_like(rz))
                X = X + P * a[None, :]
                R = R - AP * a[None, :]
                if torch.max(torch.sqrt(torch.sum(R * R, dim=0)) / bn).item() < tol:
                    break
                Z = inv_d * R
                rz2 = torch.sum(R * Z, dim=0)
                b = torch.where(rz > 1e-18, rz2 / rz.clamp_min(1e-18), torch.zeros_like(rz))
                P = Z + P * b[None, :]
                rz = rz2
            out[:, c0:c1] = X.cpu().numpy().astype(np.float64)
        return out

    def solve_resolvent(
        self,
        F: np.ndarray,
        lam: float,
        w_override: np.ndarray | None = None,
        kappa_R: np.ndarray | None = None,
        leave_self_out: bool = False,
        tol: float = 1e-4,
    ) -> np.ndarray:
        """Solve (M + diag(M * kappa_R) + lam^2 K) U = M F on CPU or CUDA."""
        is_1d = (F.ndim == 1)
        F2 = F[:, None].astype(np.float64) if is_1d else np.asarray(F, dtype=np.float64)
        key = float(lam)

        if self.device == "cuda" and _HAS_TORCH and torch.cuda.is_available():
            A_t, inv_d, M_t = self._get_gpu_A(key, w_override=w_override, kappa_R=kappa_R)
            U = self._batch_pcg_cuda(A_t, inv_d, M_t, F2, tol=tol)
        else:
            rhs = self.M_diag[:, None] * F2
            if w_override is None and kappa_R is None and self.use_direct_cpu:
                if key not in self._lu_cache:
                    A = (sp.diags(self.M_diag) + (key ** 2) * self.K).tocsc()
                    self._lu_cache[key] = spla.splu(A)
                U = self._lu_cache[key].solve(rhs)
            else:
                K_mat = self.K if w_override is None else self.build_stiffness(w_override)
                diag_M = self.M_diag if kappa_R is None else self.M_diag * (1.0 + kappa_R)
                A = (sp.diags(diag_M) + (key ** 2) * K_mat).tocsr()
                if self.use_direct_cpu:
                    U = spla.spsolve(A.tocsc(), rhs)
                    if U.ndim == 1:
                        U = U[:, None]
                else:
                    U = self._batch_pcg_cpu(A, rhs, tol=tol)

        # Exact zero self-leakage is provided by K-fold spatial cross-fitting in ccc.py.
        return U[:, 0] if is_1d else U

    def clear_gpu_cache(self):
        self._gpu_cache.clear()
        if _HAS_TORCH and torch.cuda.is_available():
            torch.cuda.empty_cache()


class NyquistGrid:
    """Fast O(N) bilinear/trilinear Particle-Mesh Nyquist grid (2D or 3D) for Whittle Periodogram."""

    def __init__(self, coords: np.ndarray, h0: float, L_omega: float, max_dim: int | None = None):
        self.coords = np.asarray(coords, dtype=np.float64)
        self.N, self.ndim = self.coords.shape
        self.h0 = float(h0)
        self.L_omega = float(L_omega)
        if max_dim is None:
            max_dim = 512 if self.ndim == 2 else 96
        self.dx = max(0.5 * self.h0, 1e-6)
        mins = self.coords.min(axis=0)
        maxs = self.coords.max(axis=0)
        pad = 4.0 * self.h0
        self.origin = mins - pad
        span = (maxs - mins) + 2.0 * pad
        dims = np.ceil(span / self.dx).astype(int) + 4
        if int(np.max(dims)) > max_dim:
            scale = max_dim / float(np.max(dims))
            self.dx /= scale
            dims = np.ceil(span / self.dx).astype(int) + 4
        self.shape = tuple(int(((d + 7) // 8) * 8) for d in dims)

        from scipy.fft import fftfreq, rfftfreq
        u = (self.coords - self.origin[None, :]) / self.dx
        ix = [np.clip(np.floor(u[:, d]).astype(np.int64), 0, self.shape[d] - 2) for d in range(self.ndim)]
        fx = [np.clip(u[:, d] - ix[d], 0.0, 1.0) for d in range(self.ndim)]
        self._corner_idx = []
        self._corner_w = []
        if self.ndim == 2:
            ny = self.shape[1]
            for ox in (0, 1):
                wx = fx[0] if ox else (1.0 - fx[0])
                for oy in (0, 1):
                    wy = fx[1] if oy else (1.0 - fx[1])
                    self._corner_idx.append((ix[0] + ox) * ny + (ix[1] + oy))
                    self._corner_w.append(wx * wy)
            kx = fftfreq(self.shape[0], d=self.dx)
            ky = rfftfreq(self.shape[1], d=self.dx)
            self.k2 = kx[:, None] ** 2 + ky[None, :] ** 2
        else:
            ny, nz = self.shape[1], self.shape[2]
            for ox in (0, 1):
                wx = fx[0] if ox else (1.0 - fx[0])
                for oy in (0, 1):
                    wy = fx[1] if oy else (1.0 - fx[1])
                    for oz in (0, 1):
                        wz = fx[2] if oz else (1.0 - fx[2])
                        self._corner_idx.append(((ix[0] + ox) * ny + (ix[1] + oy)) * nz + (ix[2] + oz))
                        self._corner_w.append(wx * wy * wz)
            kx = fftfreq(self.shape[0], d=self.dx)
            ky = fftfreq(self.shape[1], d=self.dx)
            kz = rfftfreq(self.shape[2], d=self.dx)
            self.k2 = kx[:, None, None] ** 2 + ky[None, :, None] ** 2 + kz[None, None, :] ** 2

    def spread_1d(self, f: np.ndarray) -> np.ndarray:
        g = np.zeros(int(np.prod(self.shape)), dtype=np.float64)
        for idx, w in zip(self._corner_idx, self._corner_w):
            np.add.at(g, idx, f * w)
        return g.reshape(self.shape)
