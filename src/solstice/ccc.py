"""
Physics-Informed, Confounder-Controlled, Downstream-Verified Causal Cell-Cell Communication (Native 2D & 3D).

v0.5.0 Unified Continuous Formulation (Zero Regime Switches):
  1. Direct Exact 3-Fold Spatial Cross-Fitted Extracellular Diffusion on the Voronoi-DEC complex
     (0.0000 self-leakage and zero floating-point subtraction residuals across all dyadic scales).
  2. Smooth C^1 Unified Dual-Channel Instrument: blends normalized Receiver-Gated Spatial DiD
     and Dual Sender-Innovation linearly in instrument space z_uni = w1*z1n + w2*z2n using
     noise-robust relative receptor heterogeneity rr = Var(R_res) / E[R_pos^2], avoiding hard
     regime switches, abstention vetoes, tiny-noise discontinuities, and p-value OR-gate inflation.
  3. Exact Disjoint Spatial Checkerboard Two-Half Sample-Split OOF Downstream Discovery:
     trains gene weights strictly on half A and evaluates strictly on disjoint half B (and vice
     versa), fusing the two half-split p-values via Liu-Xie Cauchy Combination (eliminates leave-one-out
     degenerate U-statistic variance double-counting and selection bias under spatially
     independent / cell-permuted nulls).
  4. Guaranteed-PSD Conley Sandwich with Exact Kish/Welch Effective-df Student-t Calibration
     and Poisson Mean-Variance Heteroscedasticity Control on the Nonlinear/Bistable Pillar.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial import cKDTree
from scipy.stats import norm, rankdata, t as student_t
from sklearn.utils.extmath import randomized_svd
from .canonical import acat_combine, bh_fdr, gcv_ridge_residual, exact_mp_subspace
from .geometry import SpatialComplex


@dataclass
class CCCResult:
    table: pd.DataFrame
    downstream_matrix: np.ndarray | None


def cross_fitted_field(
    dec: SpatialComplex,
    F_mat: np.ndarray,
    lam: float,
    fold_ids: np.ndarray,
    n_folds: int = 3,
    is_contact: bool = False,
) -> np.ndarray:
    """Direct exact K-fold spatial cross-fitted extracellular concentration field (0.0000 self-leakage)."""
    is_1d = (F_mat.ndim == 1)
    F2 = F_mat[:, None].astype(np.float64) if is_1d else np.asarray(F_mat, dtype=np.float64)
    N, C = F2.shape
    out = np.empty((N, C), dtype=np.float64)
    if fold_ids.dtype == bool:
        f_int = fold_ids.astype(np.int64)
        n_f = 2
    else:
        f_int = np.asarray(fold_ids, dtype=np.int64)
        n_f = int(n_folds)
    M_other = np.column_stack([(f_int != k).astype(np.float64) for k in range(n_f)])
    if is_contact:
        W_other = dec.G0 @ M_other
        for k in range(n_f):
            mk = (f_int == k)
            if np.any(mk):
                out[mk] = (dec.G0 @ (F2 * M_other[:, k:k+1]))[mk] / np.maximum(W_other[mk, k:k+1], 1e-8)
    else:
        W_other = dec.solve_resolvent(M_other, float(lam), leave_self_out=False)
        for k in range(n_f):
            mk = (f_int == k)
            if np.any(mk):
                uk = dec.solve_resolvent(F2 * M_other[:, k:k+1], float(lam), leave_self_out=False)
                out[mk] = uk[mk] / np.maximum(W_other[mk, k:k+1], 1e-8)
    return out[:, 0] if is_1d else out


def _spatial_checkerboard_halves(coords: np.ndarray, h0: float, L_omega: float):
    """Deterministic interleaved spatial checkerboard partition into two strictly disjoint halves."""
    s_tile = max(4.0 * h0, L_omega / 12.0)
    idx = np.floor((coords - coords.min(axis=0, keepdims=True)) / max(s_tile, 1e-8)).astype(np.int64)
    half_b = (np.sum(idx, axis=1) % 2) == 1
    N = len(coords)
    if int(np.sum(half_b)) < int(0.15 * N) or int(np.sum(~half_b)) < int(0.15 * N):
        half_b = coords[:, 0] > float(np.median(coords[:, 0]))
    return ~half_b, half_b


def estimate_residual_corr_length(dec: SpatialComplex, s: np.ndarray) -> float:
    s_c = s - float(np.mean(s))
    ss = float(np.dot(s_c, s_c))
    if ss <= 1e-18:
        return dec.h0
    r1 = float(np.clip(np.dot(s_c, dec.G0 @ s_c) / ss, 1e-6, 0.92))
    xi = dec.h0 / max(-np.log(r1), 1.0 / 6.0)
    return float(np.clip(xi, dec.h0, 6.0 * dec.h0))


def psd_dec_conley_pvalue(
    dec: SpatialComplex, z: np.ndarray, y: np.ndarray, xi: float | None = None, seed: int = 0
):
    """Guaranteed-PSD O(N) Voronoi-DEC Conley Residual Sandwich test with effective-df Student-t."""
    zs, p2, pp, bs = psd_dec_conley_pvalue_batch(dec, z, np.asarray(y, dtype=np.float64)[:, None], xi=xi, seed=seed)
    return float(zs[0]), float(p2[0]), float(pp[0]), float(bs[0])


def psd_dec_conley_pvalue_batch(
    dec: SpatialComplex,
    z: np.ndarray,
    Y_mat: np.ndarray,
    xi: float | None = None,
    mask: np.ndarray | None = None,
    seed: int = 0,
):
    """Vectorized Guaranteed-PSD O(N) Voronoi-DEC Conley Sandwich with Kish/Welch effective-df Student-t."""
    z = np.asarray(z, dtype=np.float64)
    Y2 = Y_mat[:, None].astype(np.float64) if Y_mat.ndim == 1 else np.asarray(Y_mat, dtype=np.float64)
    K = Y2.shape[1]
    if mask is not None:
        m = np.asarray(mask, dtype=np.float64)
        zm = z * m
        zz = float(np.dot(zm, zm))
        if zz <= 1e-15:
            return np.zeros(K), np.ones(K), np.ones(K), np.zeros(K)
        zTy = zm @ Y2
        betas = zTy / zz
        E = (Y2 - z[:, None] * betas[None, :]) * m[:, None]
        S = zm[:, None] * E
    else:
        zz = float(np.dot(z, z))
        if zz <= 1e-15:
            return np.zeros(K), np.ones(K), np.ones(K), np.zeros(K)
        zTy = z @ Y2
        betas = zTy / zz
        E = Y2 - z[:, None] * betas[None, :]
        S = z[:, None] * E

    S2 = S * S
    var_hw = np.sum(S2, axis=0)
    df_eff = np.maximum((var_hw ** 2) / np.maximum(np.sum(S2 * S2, axis=0), 1e-30), 2.0)

    if xi is None:
        S_c = S - S.mean(axis=0, keepdims=True)
        G0S = dec.G0 @ S_c
        r1s = np.sum(S_c * G0S, axis=0) / np.maximum(np.sum(S_c * S_c, axis=0), 1e-18)
        r1_max = float(np.clip(np.max(r1s), 1e-6, 0.92))
        xi = float(np.clip(dec.h0 / max(-np.log(r1_max), 1.0 / 6.0), dec.h0, 6.0 * dec.h0))

    xi_q = max(1.0, round(2.0 * xi / max(dec.h0, 1e-8)) / 2.0) * dec.h0
    key = ("conley_d", round(xi_q / max(dec.h0, 1e-8), 2), int(seed))
    if key not in dec._conley_cache:
        rng = np.random.default_rng(seed + 777)
        Zp = rng.normal(0.0, 1.0, size=(dec.N, 24))
        Gp = dec.solve_resolvent(Zp, xi_q)
        d_raw = np.mean(Gp ** 2, axis=1)
        d_est = np.maximum(dec.solve_resolvent(d_raw, max(xi_q, 2.0 * dec.h0)), 0.25 * float(np.median(d_raw)))
        dec._conley_cache[key] = 1.0 / np.sqrt(np.maximum(d_est, 1e-10))
    inv_sqrt_d = dec._conley_cache[key]

    GS = dec.solve_resolvent(inv_sqrt_d[:, None] * S, xi_q)
    var_conley = np.sum(GS * GS, axis=0)
    var_sum = np.maximum(var_hw, var_conley)
    df_spatial = np.maximum(df_eff * (var_hw / np.maximum(var_sum, 1e-30)), 2.0)
    se_num = np.sqrt(np.maximum(var_sum, 1e-18))
    z_stats = zTy / se_num
    p_two = 2.0 * student_t.sf(np.abs(z_stats), df=df_spatial)
    p_pos = student_t.sf(z_stats, df=df_spatial)
    return z_stats, p_two, p_pos, betas


def multiscale_density_basis(coords: np.ndarray, dec: SpatialComplex) -> np.ndarray:
    """Native 2D/3D multiscale nonlinear local cell-density basis."""
    c = np.asarray(coords, dtype=np.float64)
    N, ndim = c.shape
    tree = cKDTree(c)
    feats = []
    r0 = 1.0 / np.maximum(dec.star0, 1e-8)
    feats.append(r0)
    feats.append(dec.solve_resolvent(r0, lam=2.0 * dec.h0))
    for k in (4, 16, 64):
        if k < N:
            dk, _ = tree.query(c, k=k, workers=-1)
            feats.append(1.0 / np.maximum(dk[:, -1] ** ndim, 1e-8))
    F = np.column_stack(feats)
    F = (F - F.mean(axis=0)) / np.maximum(F.std(axis=0), 1e-8)
    return np.hstack([F, F ** 2, np.maximum(0.0, F)])


def _spatial_poly_basis(coords: np.ndarray) -> np.ndarray:
    c = (coords - coords.mean(axis=0)) / (np.std(coords, axis=0) + 1e-8)
    cols = [c[:, d] for d in range(c.shape[1])]
    for i in range(c.shape[1]):
        for j in range(i, c.shape[1]):
            cols.append(c[:, i] * c[:, j])
    return np.column_stack(cols)


def _extract_col(X: np.ndarray | sp.spmatrix, col: int) -> np.ndarray:
    if sp.issparse(X):
        return np.asarray(X[:, col].toarray(), dtype=np.float64).ravel()
    return np.asarray(X[:, col], dtype=np.float64).ravel()


def _rin_squared_matrix(T_mat: np.ndarray) -> np.ndarray:
    """Exact Blom rank-inverse-normal chi^2_1 variance transform (zero arbitrary Winsor cap)."""
    N, K = T_mat.shape
    out = np.empty_like(T_mat, dtype=np.float64)
    for j in range(K):
        rk = rankdata(T_mat[:, j])
        ri = norm.ppf((rk - 0.375) / (N + 0.25))
        ri = (ri - float(np.mean(ri))) / max(float(np.std(ri)), 1.0)
        out[:, j] = ri ** 2 - 1.0
    return out


def find_signaling(
    dec: SpatialComplex,
    X: np.ndarray | sp.spmatrix,
    domains: np.ndarray,
    lr_pairs: list[dict | tuple],
    gene_names: list[str] | np.ndarray | None = None,
    prior_free: bool = False,
    include_nonlinear: bool = True,
    discover_downstream_program: bool = True,
    test_born_shadowing: bool = False,
    control_neighborhood_composition: bool = True,
    seed: int = 0,
) -> CCCResult:
    """Run confounder-controlled, 3-fold cross-fitted, physical-scale-resolved causal CCC (native 2D & 3D)."""
    N, G = X.shape
    if N != dec.N:
        raise ValueError(f"X has {N} rows but SpatialComplex has {dec.N} cells.")

    empty_cols = [
        "pair", "ligand", "receptor", "p_val", "q_val", "t_stat", "effect_r",
        "length_scale", "length_scale_h0", "signaling_mode", "w_het", "born_t", "born_p",
    ]
    if lr_pairs is None or len(lr_pairs) == 0:
        return CCCResult(table=pd.DataFrame(columns=empty_cols), downstream_matrix=None)

    g2i = {str(g): i for i, g in enumerate(gene_names)} if gene_names is not None else {}

    def _to_idx(v):
        if isinstance(v, (int, np.integer)):
            return int(v)
        return g2i[str(v)]

    parsed = []
    for item in lr_pairs:
        if isinstance(item, dict):
            li = _to_idx(item["L"])
            ri = _to_idx(item["R"])
            ts = item.get("targets", None)
            t_idxs = [_to_idx(t) for t in ts] if ts is not None and len(ts) > 0 else None
            lbl = item.get("label", f"{gene_names[li] if gene_names is not None else li}->{gene_names[ri] if gene_names is not None else ri}")
        else:
            li = _to_idx(item[0])
            ri = _to_idx(item[1])
            t_idxs = None
            if len(item) >= 3 and item[2] is not None:
                t_raw = [item[2]] if np.isscalar(item[2]) or isinstance(item[2], str) else list(item[2])
                t_idxs = [_to_idx(t) for t in t_raw]
            lbl = f"{gene_names[li] if gene_names is not None else li}->{gene_names[ri] if gene_names is not None else ri}"
        parsed.append({"L": li, "R": ri, "targets": t_idxs, "label": lbl})

    dev = dec.device
    lams = dec.lams[: min(5, len(dec.lams))]
    scale_lams = np.concatenate([[0.75 * dec.h0], lams])
    n_folds = 3
    fold_ids = np.random.default_rng(seed + 42).integers(0, n_folds, size=N)

    dom_arr = np.asarray(domains)
    if dom_arr.ndim != 1 or len(dom_arr) != N:
        raise ValueError(f"domains must be 1D with length {N}, got shape {dom_arr.shape}.")
    _, dom_codes = np.unique(
        dom_arr.astype(str) if dom_arr.dtype.kind in ("O", "U", "S") else dom_arr,
        return_inverse=True,
    )
    K_dom = int(dom_codes.max()) + 1
    D_oh = np.eye(K_dom, dtype=np.float64)[dom_codes]
    poly = _spatial_poly_basis(dec.coords)
    dens_basis = multiscale_density_basis(dec.coords, dec)
    dens_lin = dens_basis[:, : min(5, dens_basis.shape[1])]

    W_geo = np.hstack([D_oh, poly, dens_basis])
    W_sender = np.hstack([D_oh, dec.G0 @ D_oh, poly, dens_basis])

    any_untargeted = any(p["targets"] is None for p in parsed)
    need_transcriptome = prior_free or any_untargeted
    X_csc = X.tocsc() if sp.issparse(X) else None
    X_dense = None
    if need_transcriptome:
        X_dense = X.toarray().astype(np.float64) if sp.issparse(X) else np.asarray(X, dtype=np.float64)

    def get_col(idx: int) -> np.ndarray:
        if X_dense is not None:
            return X_dense[:, idx]
        return _extract_col(X_csc if X_csc is not None else X, idx)

    uniq_L = sorted(set(p["L"] for p in parsed))
    uniq_R = sorted(set(p["R"] for p in parsed))
    L_mat = np.column_stack([get_col(li) for li in uniq_L])
    R_mat = np.column_stack([get_col(ri) for ri in uniq_R])
    L_bg = np.percentile(L_mat, 10, axis=0, keepdims=True)
    L_pos_mat = np.maximum(0.0, L_mat - L_bg)
    dL_clean, _ = gcv_ridge_residual(W_sender, L_mat, device=dev)

    R_bar_all = cross_fitted_field(dec, R_mat, 1.5 * dec.h0, fold_ids, n_folds=n_folds, is_contact=False)
    R_res_all, _ = gcv_ridge_residual(W_geo, R_mat, device=dev)
    r2pos = {ri: j for j, ri in enumerate(uniq_R)}

    u_pos_map, u_dL_map, dom_diff_map = {}, {}, {}
    for s_idx, slam in enumerate(scale_lams):
        is_c = (s_idx == 0)
        upos = cross_fitted_field(dec, L_pos_mat, float(slam), fold_ids, n_folds=n_folds, is_contact=is_c)
        udL = cross_fitted_field(dec, dL_clean, float(slam), fold_ids, n_folds=n_folds, is_contact=is_c)
        if is_c:
            dom_diff_map[s_idx] = np.hstack([dec.G0 @ D_oh, dec.solve_resolvent(D_oh, lam=2.0 * dec.h0)])
        else:
            dom_diff_map[s_idx] = np.hstack([dec.solve_resolvent(D_oh, float(slam), leave_self_out=False), dec.G0 @ D_oh])
        for j, li in enumerate(uniq_L):
            u_pos_map[(li, s_idx)] = upos[:, j]
            u_dL_map[(li, s_idx)] = udL[:, j]

    Y_res_all = None
    Y_pc_top = None
    Y_oof_base = None
    oof_pool_idx = None
    U_nbr_map = None
    half_a = half_b = None
    if need_transcriptome:
        Y_res_all, _ = gcv_ridge_residual(W_geo, X_dense, device=dev)
        sd_y = np.std(Y_res_all, axis=0)
        Y_res_all = np.where(sd_y[None, :] > 1e-8, Y_res_all / np.maximum(sd_y[None, :], 1e-8), 0.0)
        k_pc = min(6, G - 1, N - 1)
        U_y, s_y, _ = randomized_svd(Y_res_all, n_components=k_pc, n_iter=2, random_state=seed)
        Y_pc_top = U_y * s_y[None, :]

        if any_untargeted:
            if control_neighborhood_composition:
                Z_state, _ = exact_mp_subspace(X_dense, k_max=36, min_rank=8, max_rank=28, seed=seed)
                U_nbr_map = {
                    s_idx: cross_fitted_field(dec, Z_state, float(slam), fold_ids, n_folds=n_folds, is_contact=(s_idx == 0))
                    for s_idx, slam in enumerate(scale_lams)
                }

            if discover_downstream_program:
                var_x = np.var(X_dense, axis=0)
                active_genes = np.where(sd_y > 1e-8)[0]
                if len(active_genes) > 1500:
                    oof_pool_idx = active_genes[np.argsort(var_x[active_genes])[::-1][:1500]]
                else:
                    oof_pool_idx = active_genes
                Y_pool_raw = Y_res_all[:, oof_pool_idx]
                if U_nbr_map is not None:
                    s_m = min(2, len(scale_lams) - 1)
                    s_l = min(4, len(scale_lams) - 1)
                    W_oof_nbr = np.hstack([W_geo, U_nbr_map[0], U_nbr_map[s_m], U_nbr_map[s_l]])
                    Y_oof_base, _ = gcv_ridge_residual(W_oof_nbr, Y_pool_raw, device=dev)
                else:
                    Y_oof_base = Y_pool_raw
                Y_oof_base /= np.maximum(np.std(Y_oof_base, axis=0, keepdims=True), 1e-8)
                half_a, half_b = _spatial_checkerboard_halves(dec.coords, dec.h0, dec.L_omega)

    rows_out = []
    downstream_mat = np.zeros((len(parsed), G), dtype=np.float64) if prior_free else None

    for p_idx, p in enumerate(parsed):
        li, ri, t_idxs = p["L"], p["R"], p["targets"]
        L_vec = get_col(li)
        R_vec = get_col(ri)
        R_pos = R_vec - min(0.0, float(np.min(R_vec)))

        R_bar_cf = R_bar_all[:, r2pos[ri]]
        R_res = R_res_all[:, r2pos[ri]]
        r_res_frac = float(np.var(R_res) / max(float(np.mean(R_pos ** 2)), 1e-12))
        w_het = float(r_res_frac / (r_res_frac + 0.01))
        w1_raw = w_het ** 2
        w2_raw = (1.0 - w_het) ** 4
        w_tot = max(w1_raw + w2_raw, 1e-12)
        w1 = w1_raw / w_tot
        w2 = w2_raw / w_tot

        if t_idxs is not None:
            T_targets = [np.mean(np.column_stack([get_col(ti) for ti in t_idxs]), axis=1)]
            one_sided = True
            use_nbr_ctrl = False
            use_oof_prog = False
        else:
            T_targets = [Y_pc_top[:, c] for c in range(Y_pc_top.shape[1])]
            one_sided = False
            use_nbr_ctrl = (U_nbr_map is not None)
            use_oof_prog = (discover_downstream_program and Y_oof_base is not None and Y_oof_base.shape[1] >= 1)

        W_cell = np.hstack([
            W_geo, R_vec[:, None], R_vec[:, None] * D_oh,
            L_vec[:, None], (R_vec * L_vec)[:, None],
        ])

        Y_oof_clean = None
        if use_oof_prog and w1 > 1e-6:
            elig = (oof_pool_idx != li) & (oof_pool_idx != ri)
            if np.any(elig):
                Y_oof_clean, _ = gcv_ridge_residual(W_cell, Y_oof_base[:, elig], device=dev)
                Y_oof_clean /= np.maximum(np.std(Y_oof_clean, axis=0, keepdims=True), 1e-8)

        scale_pvals, scale_tstats, scale_r2s = [], [], []
        best_inst = np.zeros(N, dtype=np.float64)
        best_r2 = -np.inf

        for s_idx, slam in enumerate(scale_lams):
            upos = u_pos_map[(li, s_idx)]
            udL = u_dL_map[(li, s_idx)]

            W_t_full = np.hstack([W_cell, dom_diff_map[s_idx]])
            T_mat_raw = np.column_stack(T_targets)
            T_clean_mat, T_hat_mat = gcv_ridge_residual(W_t_full, T_mat_raw, device=dev)
            T_clean_mat = T_clean_mat / np.maximum(np.std(T_clean_mat, axis=0, keepdims=True), 1e-8)

            uc = upos - float(np.mean(upos))
            if use_nbr_ctrl:
                U_nbr = U_nbr_map[s_idx]
                uc_orth, _ = gcv_ridge_residual(np.hstack([W_geo, U_nbr]), uc, device=dev)
                W_c1 = np.hstack([
                    W_t_full, R_res[:, None], uc_orth[:, None],
                    R_bar_cf[:, None], (R_bar_cf * uc_orth)[:, None],
                    U_nbr, R_res[:, None] * U_nbr, R_res[:, None] * poly, R_res[:, None] * dens_lin,
                ])
                W_c2 = np.hstack([W_t_full, U_nbr])
            else:
                uc_orth = uc
                W_c1 = np.hstack([
                    W_t_full, R_res[:, None], uc_orth[:, None],
                    R_bar_cf[:, None], (R_bar_cf * uc_orth)[:, None],
                    R_res[:, None] * dens_lin,
                ])
                W_c2 = W_t_full

            z1n = np.zeros(N, dtype=np.float64)
            if w1 > 1e-6 and float(np.std(R_res)) > 1e-8:
                z1, _ = gcv_ridge_residual(W_c1, R_res * uc_orth, device=dev)
                if np.std(z1) > 1e-8:
                    z1n = z1 / np.std(z1)

            z2n = np.zeros(N, dtype=np.float64)
            if w2 > 1e-6:
                z2, _ = gcv_ridge_residual(W_c2, R_pos * udL, device=dev)
                if np.std(z2) > 1e-8:
                    z2n = z2 / np.std(z2)

            z_uni = w1 * z1n + w2 * z2n
            pillar_ps, ch_tstats, ch_r2s = [], [], []
            w_inst = np.zeros(N, dtype=np.float64)

            if np.std(z_uni) > 1e-8:
                zn = z_uni / np.std(z_uni)
                w_inst = zn

                # Pillar 1: Linear downstream PCs (or named target)
                ts1, p2s1, pps1, _ = psd_dec_conley_pvalue_batch(dec, zn, T_clean_mat, xi=None, seed=seed)
                rs1 = (zn @ T_clean_mat) / N
                p_pc = float(acat_combine(pps1 if one_sided else p2s1))
                pillar_ps.append(p_pc)
                ch_tstats.extend((ts1 if one_sided else np.abs(ts1)).tolist())
                ch_r2s.extend((rs1 if one_sided else np.abs(rs1)).tolist())

                # Pillar 2: Exact Disjoint Spatial Checkerboard 2-Half Sample-Split OOF
                if Y_oof_clean is not None and half_a is not None:
                    k_top = min(15, Y_oof_clean.shape[1])
                    n_a = int(np.sum(half_a))
                    n_b = int(np.sum(half_b))
                    p_oof_halves = []

                    gA = (zn[half_a] @ Y_oof_clean[half_a]) / max(n_a, 1)
                    iA = np.argpartition(np.abs(gA), -k_top)[-k_top:] if k_top < len(gA) else np.arange(len(gA))
                    TB = np.zeros(N, dtype=np.float64)
                    TB[half_b] = Y_oof_clean[half_b][:, iA] @ gA[iA]
                    TB_c = np.zeros(N, dtype=np.float64)
                    TB_c[half_b], _ = gcv_ridge_residual(W_c1[half_b], TB[half_b], device=dev)
                    if np.std(TB_c[half_b]) > 1e-8:
                        TB_c[half_b] /= np.std(TB_c[half_b])
                        tB, _, ppB, _ = psd_dec_conley_pvalue_batch(dec, zn, TB_c, xi=None, mask=half_b, seed=seed)
                        p_oof_halves.append(float(ppB[0]))
                        ch_tstats.append(float(tB[0]))
                        ch_r2s.append(float((zn[half_b] @ TB_c[half_b]) / max(n_b, 1)))

                    gB = (zn[half_b] @ Y_oof_clean[half_b]) / max(n_b, 1)
                    iB = np.argpartition(np.abs(gB), -k_top)[-k_top:] if k_top < len(gB) else np.arange(len(gB))
                    TA = np.zeros(N, dtype=np.float64)
                    TA[half_a] = Y_oof_clean[half_a][:, iB] @ gB[iB]
                    TA_c = np.zeros(N, dtype=np.float64)
                    TA_c[half_a], _ = gcv_ridge_residual(W_c1[half_a], TA[half_a], device=dev)
                    if np.std(TA_c[half_a]) > 1e-8:
                        TA_c[half_a] /= np.std(TA_c[half_a])
                        tA, _, ppA, _ = psd_dec_conley_pvalue_batch(dec, zn, TA_c, xi=None, mask=half_a, seed=seed)
                        p_oof_halves.append(float(ppA[0]))
                        ch_tstats.append(float(tA[0]))
                        ch_r2s.append(float((zn[half_a] @ TA_c[half_a]) / max(n_a, 1)))

                    if p_oof_halves:
                        pillar_ps.append(float(acat_combine(np.array(p_oof_halves))))

                # Pillar 3: Nonlinear Hill & Poisson Mean-Variance-Controlled Bistable Switch
                if include_nonlinear and w1 > 1e-6 and float(np.std(R_res)) > 1e-8:
                    uh_raw = np.tanh(uc_orth / max(float(np.std(uc_orth)), 1e-8))
                    if use_nbr_ctrl:
                        U_nbr = U_nbr_map[s_idx]
                        uh_orth, _ = gcv_ridge_residual(np.hstack([W_geo, U_nbr, uc_orth[:, None]]), uh_raw, device=dev)
                        W_h = np.hstack([
                            W_t_full, R_res[:, None], uh_orth[:, None],
                            R_bar_cf[:, None], (R_bar_cf * uh_orth)[:, None],
                            U_nbr, R_res[:, None] * U_nbr, R_res[:, None] * poly, R_res[:, None] * dens_lin,
                        ])
                    else:
                        uh_orth, _ = gcv_ridge_residual(W_geo, uh_raw, device=dev)
                        W_h = np.hstack([
                            W_t_full, R_res[:, None], uh_orth[:, None],
                            R_bar_cf[:, None], (R_bar_cf * uh_orth)[:, None],
                            R_res[:, None] * dens_lin,
                        ])
                    zh, _ = gcv_ridge_residual(W_h, R_res * uh_orth, device=dev)
                    if np.std(zh) > 1e-8:
                        zh_uni = w1 * (zh / np.std(zh)) + w2 * z2n
                        if np.std(zh_uni) > 1e-8:
                            zhn = zh_uni / np.std(zh_uni)
                            T2_rin = _rin_squared_matrix(T_clean_mat)
                            Th_n = T_hat_mat / np.maximum(np.std(T_hat_mat, axis=0, keepdims=True), 1e-8)
                            W_var = np.hstack([W_h, Th_n, Th_n ** 2, (R_res ** 2)[:, None], (uh_orth ** 2)[:, None]])
                            T2c_mat, _ = gcv_ridge_residual(W_var, T2_rin, device=dev)
                            t2_sd = np.std(T2c_mat, axis=0)
                            good_t2 = t2_sd > 1e-8
                            nl_p = []
                            if np.any(good_t2):
                                T2n = T2c_mat[:, good_t2] / t2_sd[good_t2][None, :]
                                Y_batch2 = np.column_stack([T_clean_mat, T2n])
                                ts2b, p2s2b, pps2b, _ = psd_dec_conley_pvalue_batch(dec, zhn, Y_batch2, xi=None, seed=seed)
                                k_tc = T_clean_mat.shape[1]
                                rs2b = (zhn @ Y_batch2) / N
                                nl_p.extend((pps2b[:k_tc] if one_sided else p2s2b[:k_tc]).tolist())
                                nl_p.extend(pps2b[k_tc:].tolist())
                                ch_tstats.extend((ts2b[:k_tc] if one_sided else np.abs(ts2b[:k_tc])).tolist())
                                ch_tstats.extend(ts2b[k_tc:].tolist())
                                ch_r2s.extend((rs2b[:k_tc] if one_sided else np.abs(rs2b[:k_tc])).tolist())
                                ch_r2s.extend(rs2b[k_tc:].tolist())
                            else:
                                tsh, p2sh, ppsh, _ = psd_dec_conley_pvalue_batch(dec, zhn, T_clean_mat, xi=None, seed=seed)
                                rsh = (zhn @ T_clean_mat) / N
                                nl_p.extend((ppsh if one_sided else p2sh).tolist())
                                ch_tstats.extend((tsh if one_sided else np.abs(tsh)).tolist())
                                ch_r2s.extend((rsh if one_sided else np.abs(rsh)).tolist())
                            if nl_p:
                                pillar_ps.append(float(acat_combine(np.array(nl_p))))

            p_s = float(acat_combine(np.array(pillar_ps))) if pillar_ps else 1.0
            t_s = float(max(ch_tstats)) if ch_tstats else 0.0
            r2_s = float(max(ch_r2s)) if ch_r2s else 0.0
            scale_pvals.append(p_s)
            scale_tstats.append(t_s)
            scale_r2s.append(r2_s)
            if r2_s > best_r2:
                best_r2 = r2_s
                best_inst = w_inst

        p_pair = float(acat_combine(np.array(scale_pvals)))
        best_s = int(np.argmax(scale_r2s))
        lam_hat = float(scale_lams[best_s])
        if 0 < best_s < len(scale_r2s) - 1:
            y0, y1, y2 = scale_r2s[best_s - 1], scale_r2s[best_s], scale_r2s[best_s + 1]
            denom = y0 - 2.0 * y1 + y2
            if denom < -1e-6:
                delta = np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
                lam_hat = float(np.exp(np.log(scale_lams[best_s]) + delta * np.log(scale_lams[best_s + 1] / scale_lams[best_s])))

        if prior_free and downstream_mat is not None:
            wn = best_inst / max(float(np.std(best_inst)), 1e-8)
            downstream_mat[p_idx] = (wn @ Y_res_all) / N

        born_t, born_p = np.nan, np.nan
        if test_born_shadowing and t_idxs is not None:
            L_p0 = L_vec - min(0.0, float(np.min(L_vec)))
            u0 = dec.solve_resolvent(L_p0, lam_hat)
            u_shad = -dec.solve_resolvent(R_pos * u0, lam_hat)
            W_sh = np.hstack([W_geo, R_pos[:, None], (R_pos * u0)[:, None]])
            z_sh, _ = gcv_ridge_residual(W_sh, R_pos * u_shad, device=dev)
            dT_b, _ = gcv_ridge_residual(W_geo, T_targets[0], device=dev)
            if np.std(z_sh) > 1e-8 and np.std(dT_b) > 1e-8:
                born_t, _, born_p, _ = psd_dec_conley_pvalue(dec, z_sh / np.std(z_sh), dT_b / np.std(dT_b), xi=None, seed=seed)

        ratio_h0 = lam_hat / dec.h0
        if ratio_h0 <= 1.5:
            mode_str = "juxtacrine"
        elif ratio_h0 <= 6.5:
            mode_str = "short_paracrine"
        else:
            mode_str = "long_paracrine"

        rows_out.append({
            "pair": p["label"],
            "ligand": gene_names[li] if gene_names is not None else li,
            "receptor": gene_names[ri] if gene_names is not None else ri,
            "p_val": p_pair,
            "t_stat": float(max(scale_tstats)),
            "effect_r": float(max(scale_r2s)),
            "length_scale": lam_hat,
            "length_scale_h0": ratio_h0,
            "signaling_mode": mode_str,
            "w_het": round(w_het, 4),
            "born_t": born_t,
            "born_p": born_p,
        })

    table = pd.DataFrame(rows_out)
    table["q_val"] = bh_fdr(table["p_val"].to_numpy()) if len(table) > 0 else np.array([])
    return CCCResult(table=table, downstream_matrix=downstream_mat)
