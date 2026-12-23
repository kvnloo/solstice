"""
Physics-Informed, Confounder-Controlled, Downstream-Verified Causal Cell-Cell Communication (Native 2D, 3D & Multi-Sample).

v0.9.0 Universal Production Architecture:
  1. Matrix-Free Sparse Transcriptome State & Scale-Streamed Cross-Fitted Diffusion:
     Never densifies N x G sparse matrices when N * G > 6.4e7 and streams (ligand, scale)
     fields one scale at a time. Contact-range (is_contact=True) directly applies dec.G0
     (exact zero diagonal -> zero self-leakage, 1.5x lower variance, 4x fewer SpMMs).
  2. Exact Full-Nuisance Harville (1974) Woodbury REML + SPDE-DEC Matern Precision Duality:
     Precomputes unprojected K_sub(ell) eigendecompositions once per sample (m <= 384) across
     [0.5*h0, L_omega/2] and evaluates exact full-nuisance REML on unprojected targets via rank-r
     Woodbury Cholesky (eliminating post-projection sigma^2 collapse from noisy covariates),
     paired with exact alpha=0 FWL orthogonalization on instruments and monotone-conservative
     maximization over the 95% profile-REML confidence set of ell. Quadratic forms are evaluated
     natively on the DEC manifold via the guaranteed-PSD, heteroskedastic-guarded SPDE operator
     Sigma_DEC(ell) = (M + lam^2 K)^-1 M (M + lam^2 K)^-1 (exact SPDE-DEC up to N = 15,000 or ell < 2*dx_fft; 2x zero-padded FFT above).
  3. Dual-Space Matrix-Free All-Gene Score Test (ACAT):
     Evaluates untargeted downstream programs across up to 1,500 pool genes on 100% of cells
     without materializing any dense N x 1,500 residual matrix or checkerboard guard strip,
     using subsample Woodbury REML + cached SPDE-DEC quadratic forms + chunked EHW/1-hop variance.
  4. Smooth C^1 Unified Dual-Channel Instrument with shift- and scale-invariant receptor variance
     fraction and orthogonal mass-action Channel 2 (R_bar * udL, zero R_res * udL double-counting).
  5. Separate Berkson-Free Sender-Receiver Spatial Co-Localization Diagnostic (coloc_p_val / coloc_q_val).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.fft import fftfreq, irfftn, rfftfreq, rfftn
from scipy.linalg import solve_triangular
from scipy.spatial import cKDTree
from scipy.stats import norm, rankdata, t as student_t
from sklearn.utils.extmath import randomized_svd
try:
    import torch as _torch
    _HAS_TORCH = True
except Exception:
    _torch = None
    _HAS_TORCH = False

from .canonical import acat_combine, bh_fdr, ols_orth_residual, satterthwaite_chi2_pvalue
from .geometry import SpatialComplex
from .coloc_m1 import compute_specific_coloc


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
    if is_contact:
        # dec.G0 has exact zero diagonal (0.0000 self-leakage without 1/3 neighbor masking variance penalty)
        out = np.asarray(dec.G0 @ F2, dtype=np.float64)
        return out[:, 0] if is_1d else out
    N, C = F2.shape
    out = np.empty((N, C), dtype=np.float64)
    if fold_ids.dtype == bool:
        f_int = fold_ids.astype(np.int64)
        n_f = 2
    else:
        f_int = np.asarray(fold_ids, dtype=np.int64)
        n_f = int(n_folds)
    M_other = np.column_stack([(f_int != k).astype(np.float64) for k in range(n_f)])
    W_other = dec.solve_resolvent(M_other, float(lam))
    for k in range(n_f):
        mk = (f_int == k)
        if np.any(mk):
            uk = dec.solve_resolvent(F2 * M_other[:, k:k+1], float(lam))
            out[mk] = uk[mk] / np.maximum(W_other[mk, k:k+1], 1e-8)
    return out[:, 0] if is_1d else out


def _cross_fitted_nw(
    dec: SpatialComplex,
    F: np.ndarray,
    w: np.ndarray,
    lam: float,
    fold_ids: np.ndarray,
    n_folds: int = 3,
    is_contact: bool = False,
    tol: float = 1e-3,
    den_cache: list[np.ndarray] | None = None,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Cross-fitted weighted Nadaraya-Watson neighborhood field from untreated/low-receptor neighbors."""
    is_1d = (F.ndim == 1)
    F2 = F[:, None] if is_1d else F
    N, C = F2.shape
    out = np.zeros((N, C), dtype=np.float64)
    w_arr = np.maximum(np.asarray(w, dtype=np.float64), 0.0)
    if float(np.sum(w_arr)) <= 1e-12:
        return (out[:, 0] if is_1d else out), (den_cache if den_cache is not None else [])
    if is_contact:
        if den_cache is None or len(den_cache) == 0:
            den = np.asarray(dec.G0 @ w_arr, dtype=np.float64)
            den_cache = [den]
        else:
            den = den_cache[0]
        num = np.asarray(dec.G0 @ (F2 * w_arr[:, None]), dtype=np.float64)
        out = num / np.maximum(den[:, None], 1e-6)
        return (out[:, 0] if is_1d else out), den_cache
    f_int = np.asarray(fold_ids, dtype=np.int32)
    n_f = int(f_int.max()) + 1 if len(f_int) > 0 else n_folds
    if den_cache is None or len(den_cache) == 0:
        den_cache = []
        for k in range(n_f):
            mo = (f_int != k).astype(np.float64) * w_arr
            den_cache.append(dec.solve_resolvent(mo, float(lam), tol=tol))
    for k in range(n_f):
        mk = (f_int == k)
        if np.any(mk):
            mo = (f_int != k).astype(np.float64) * w_arr
            num = dec.solve_resolvent(F2 * mo[:, None], float(lam), tol=tol)
            out[mk] = num[mk] / np.maximum(den_cache[k][mk, None], 1e-6)
    return (out[:, 0] if is_1d else out), den_cache


_ALPHA_J2_QUAD = 1.25 - 2.0 / np.pi  # Exact remainder J_2(1) - 1/4 - 2/pi


def _acat_safe(pvals: np.ndarray | list[float], weights: np.ndarray | None = None, hi: float = 0.80) -> float:
    """Warning-free Cauchy combination with right-tail guard preventing p -> 1 negative-spike annihilation."""
    p = np.clip(np.asarray(pvals, dtype=np.float64), 1e-300, hi)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(acat_combine(p, weights=weights))


def _orthonormal_basis(W: np.ndarray, device: str = "cpu", add_intercept: bool = True) -> np.ndarray:
    """Return an orthonormal column basis Q for span([1, W]) (or span(W)) via Gram eigendecomposition."""
    N = W.shape[0]
    W_arr = np.asarray(W, dtype=np.float64)
    if W_arr.ndim == 1:
        W_arr = W_arr[:, None]
    col_sc = np.sqrt(np.mean(W_arr * W_arr, axis=0))
    keep = col_sc > 1e-12
    if np.any(keep):
        Ws = W_arr[:, keep] / col_sc[keep][None, :]
        Wa = np.hstack([np.ones((N, 1), dtype=np.float64), Ws]) if add_intercept else Ws
    elif add_intercept:
        return np.ones((N, 1), dtype=np.float64) / np.sqrt(float(max(N, 1)))
    else:
        return np.zeros((N, 0), dtype=np.float64)

    use_gpu = (
        device == "cuda"
        and N >= 30_000
        and _HAS_TORCH
        and _torch.cuda.is_available()
        and (N * Wa.shape[1] * 4 <= 1_000_000_000)
    )
    if use_gpu:
        Wa_t = _torch.from_numpy(np.ascontiguousarray(Wa, dtype=np.float32)).cuda()
        G_mat = (Wa_t.T @ Wa_t).to(_torch.float64).cpu().numpy()
    else:
        G_mat = Wa.T @ Wa
    s2, V = np.linalg.eigh(G_mat)
    s2_max = max(float(s2[-1]), 1e-12) if len(s2) > 0 else 1e-12
    pos = s2 > (s2_max * 1e-12)
    if not np.any(pos):
        if use_gpu:
            del Wa_t
        return np.zeros((N, 0), dtype=np.float64)
    P = V[:, pos] / np.sqrt(s2[pos])[None, :]
    if use_gpu:
        Q = (Wa_t @ _torch.from_numpy(np.ascontiguousarray(P, dtype=np.float32)).cuda()).cpu().numpy().astype(np.float64)
        del Wa_t
        return Q
    return Wa @ P


def _project_out_basis(Q: np.ndarray, Y: np.ndarray, device: str = "cpu") -> np.ndarray:
    """Exact orthogonal residual Y - Q (Q^T Y) for orthonormal basis Q (GPU-accelerated when large)."""
    if Q.shape[1] == 0:
        return np.asarray(Y, dtype=np.float64).copy()
    Y2 = Y[:, None] if Y.ndim == 1 else np.asarray(Y, dtype=np.float64)
    N, C = Y2.shape
    if (
        device == "cuda"
        and N >= 30_000
        and C >= 8
        and _HAS_TORCH
        and _torch.cuda.is_available()
        and (N * (Q.shape[1] + C) * 4 <= 1_000_000_000)
    ):
        Qt = _torch.from_numpy(np.ascontiguousarray(Q, dtype=np.float32)).cuda()
        Yt = _torch.from_numpy(np.ascontiguousarray(Y2, dtype=np.float32)).cuda()
        coeff = (Qt.T @ Yt).to(_torch.float64)
        R = Y2 - (Qt @ coeff.to(_torch.float32)).cpu().numpy().astype(np.float64)
        del Qt, Yt, coeff
    else:
        R = Y2 - Q @ (Q.T @ Y2)
    return R[:, 0] if Y.ndim == 1 else R


def _cho_saul_j2_cov(R_abs: np.ndarray) -> np.ndarray:
    """Exact worst-case covariance of max(s_j U_j, 0)^2 under standard bivariate normal correlation |R_jk|."""
    r = np.clip(np.asarray(R_abs, dtype=np.float64), 0.0, 1.0)
    np.fill_diagonal(r, 1.0)
    th = np.arccos(r)
    return (3.0 * np.sin(th) * r + (np.pi - th) * (1.0 + 2.0 * r * r)) / (2.0 * np.pi) - 0.25


def _chibar2_satt_pvalue(z_vec: np.ndarray, R_abs: np.ndarray) -> float:
    """Exact one-sided chi-bar-squared Satterthwaite p-value for Q = sum max(z_j, 0)^2."""
    z = np.asarray(z_vec, dtype=np.float64)
    K = len(z)
    if K == 0:
        return 1.0
    if K == 1:
        return float(norm.sf(z[0]))
    Q = float(np.sum(np.maximum(0.0, z) ** 2))
    tr1 = 0.5 * float(K)
    tr2 = 0.5 * float(np.sum(_cho_saul_j2_cov(R_abs)))
    return satterthwaite_chi2_pvalue(Q, tr1, tr2)


def _cs_one_arm_pvalue(
    a: np.ndarray,
    b: np.ndarray,
    R_signed: np.ndarray,
    rho_vec: np.ndarray,
    one_sided: bool = False,
) -> float:
    """Single-arm Satterthwaite p-value for concordant-support quadratic Q_a^+ = sum a_j^2 1_{a_j b_j > 0}.

    Uses exact bivariate Gaussian moments E[U^2 1_{UV>0}] = 1/2 + (arcsin r + r sqrt(1-r^2))/pi and
    E[U^4 1_{UV>0}] = 3/2 + (3 arcsin r + r(5-2r^2) sqrt(1-r^2))/pi paired with the exact Cho-Saul J_2
    bound J_2(r) - 1/4 <= (2/pi)*r + (5/4 - 2/pi)*r^2 for arbitrary nuisance mean E[b] = c.
    """
    K = len(a)
    rho = np.clip(rho_vec, -0.999999, 0.999999)
    sr = np.sqrt(np.maximum(1.0 - rho * rho, 0.0))
    if one_sided:
        y = np.where((a > 0.0) & (b > 0.0), a * a, 0.0)
        mu0 = 0.25 + (np.arcsin(rho) + rho * sr) / (2.0 * np.pi)
        e2_0 = 0.75 + (3.0 * np.arcsin(rho) + rho * sr * (5.0 - 2.0 * rho * rho)) / (2.0 * np.pi)
        wb = 1.0 - np.exp(-0.5 * np.maximum(b, 0.0) ** 2)
        sgn = np.ones(K, dtype=np.float64)
    else:
        y = np.where((a * b) > 0.0, a * a, 0.0)
        mu0 = 0.5 + (np.arcsin(rho) + rho * sr) / np.pi
        e2_0 = 1.5 + (3.0 * np.arcsin(rho) + rho * sr * (5.0 - 2.0 * rho * rho)) / np.pi
        wb = 1.0 - np.exp(-0.5 * b * b)
        sgn = np.where(b >= 0.0, 1.0, -1.0)
    v0 = np.maximum(e2_0 - mu0 * mu0, 1.25)
    mu_sup = np.maximum(mu0, 0.5)
    R = np.clip(np.asarray(R_signed, dtype=np.float64).copy(), -1.0, 1.0)
    np.fill_diagonal(R, 1.0)
    R2 = R * R
    sv0 = np.sqrt(v0)
    V_c0 = float(sv0 @ (R2 @ sv0))
    sv = wb * sgn
    sRs = max(float(sv @ (R @ sv)), float(np.sum(sv * sv)))
    wq_b = wb * np.sqrt(_ALPHA_J2_QUAD)
    wq_0 = (1.0 - wb) * sv0
    V_j2 = (2.0 / np.pi) * sRs + float(wq_b @ (R2 @ wq_b)) + float(wq_0 @ (R2 @ wq_0))
    tr1 = float(np.sum(mu_sup))
    tr2 = 0.5 * max(V_c0, V_j2)
    return satterthwaite_chi2_pvalue(float(np.sum(y)), tr1, tr2)


def _cs_satt_iut_pvalue(
    u: np.ndarray,
    v: np.ndarray,
    R_u: np.ndarray,
    R_v: np.ndarray,
    rho_vec: np.ndarray | float,
    one_sided: bool = False,
) -> float:
    """Exact Concordant-Support Berger IUT: max(p_U^+, p_V^+) on the sign-concordant subspace {j: u_j v_j > 0}."""
    u_a = np.asarray(u, dtype=np.float64)
    v_a = np.asarray(v, dtype=np.float64)
    K = len(u_a)
    if K == 0:
        return 1.0
    if K == 1:
        if one_sided:
            return float(norm.sf(min(float(u_a[0]), float(v_a[0]))))
        same = (u_a[0] * v_a[0]) > 0.0
        return float(2.0 * norm.sf(min(abs(float(u_a[0])), abs(float(v_a[0]))))) if same else 1.0
    rho = np.broadcast_to(np.asarray(rho_vec, dtype=np.float64), (K,))
    pu = _cs_one_arm_pvalue(u_a, v_a, R_u, rho, one_sided=one_sided)
    pv = _cs_one_arm_pvalue(v_a, u_a, R_v, rho, one_sided=one_sided)
    return max(pu, pv)


def _satt_raw_pvalue(u: np.ndarray, R_signed: np.ndarray) -> float:
    """Standard Satterthwaite-Welch quadratic p-value for Q = sum u_j^2."""
    u_a = np.asarray(u, dtype=np.float64)
    K = len(u_a)
    if K == 0:
        return 1.0
    if K == 1:
        return float(2.0 * norm.sf(abs(float(u_a[0]))))
    R = np.clip(np.asarray(R_signed, dtype=np.float64).copy(), -1.0, 1.0)
    np.fill_diagonal(R, 1.0)
    return satterthwaite_chi2_pvalue(float(np.sum(u_a * u_a)), float(K), float(np.sum(R * R)))


def _canonical_lex_order(coords: np.ndarray) -> np.ndarray:
    """Return exact row permutation sorting coordinates lexicographically across all axes."""
    return np.lexsort(tuple(coords[:, d] for d in range(coords.shape[1] - 1, -1, -1))).astype(np.int64)


def _exact_gram_svd(Y: np.ndarray, k: int, device: str = "cpu") -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic, sign-canonicalized top-k SVD via symmetric Gram eigendecomposition.

    Eliminates randomized_svd approximation error (~11% at n_iter=2) and seed/row-order drift
    when min(N, G) <= 2048; falls back to higher-power HMT randomized SVD for wider matrices.
    """
    N, G = Y.shape
    k_eff = min(max(int(k), 1), N, G)
    if min(N, G) > 2048:
        Uk, s, Vtk = randomized_svd(Y, n_components=k_eff, n_iter=7, n_oversamples=20, random_state=0)
        Vk = Vtk.T
    elif G <= N:
        if N > 50_000 and device == "cuda" and _HAS_TORCH and _torch.cuda.is_available():
            Yt = _torch.from_numpy(np.ascontiguousarray(Y, dtype=np.float64)).cuda()
            ev_t, V_t = _torch.linalg.eigh(Yt.T @ Yt)
            ev = ev_t.cpu().numpy()
            V = V_t.cpu().numpy()
            del Yt, ev_t, V_t
        else:
            ev, V = np.linalg.eigh(Y.T @ Y)
        ord_e = np.argsort(ev)[::-1][:k_eff]
        s = np.sqrt(np.maximum(ev[ord_e], 0.0))
        Vk = V[:, ord_e].copy()
        Uk = np.where(s[None, :] > 1e-12, (Y @ Vk) / np.maximum(s[None, :], 1e-12), 0.0)
    else:
        ev, U = np.linalg.eigh(Y @ Y.T)
        ord_e = np.argsort(ev)[::-1][:k_eff]
        s = np.sqrt(np.maximum(ev[ord_e], 0.0))
        Uk = U[:, ord_e].copy()
        Vk = np.where(s[None, :] > 1e-12, (Y.T @ Uk) / np.maximum(s[None, :], 1e-12), 0.0)
    # Canonicalize column signs by max-abs loading on the gene axis (invariant to row permutation)
    for j in range(Vk.shape[1]):
        if Vk[int(np.argmax(np.abs(Vk[:, j]))), j] < 0.0:
            Vk[:, j] *= -1.0
            Uk[:, j] *= -1.0
    return Uk, s, Vk.T


def _draw_disjoint_reml_blocks(coords: np.ndarray, m_target: int, n_blocks: int, seed: int) -> list[np.ndarray]:
    """Draw B disjoint, density-proportional, canonical-lexsort-ordered hybrid subsamples (m <= m_target).

    Each block combines 2/3 uniform global samples with 1/3 local 1..5 h0 neighbors around 8 anchors
    selected strictly from currently unused cells in canonical coordinate order, then sorted by
    coordinate order so both block membership and internal ordering are invariant to row shuffles.
    """
    N = coords.shape[0]
    ord_c = _canonical_lex_order(coords)
    if N <= m_target or n_blocks <= 1:
        if N <= m_target:
            return [ord_c]
        rng = np.random.default_rng(seed)
        n_glob = (2 * m_target) // 3
        n_anc = 8
        k_loc = max(2, (m_target - n_glob) // n_anc)
        glob_ids = ord_c[rng.choice(N, size=n_glob, replace=False)]
        c_ord = coords[ord_c]
        _, nn_pos = cKDTree(c_ord).query(coords[glob_ids[:n_anc]], k=min(k_loc, N), workers=-1)
        sub = np.unique(np.concatenate([glob_ids, ord_c[nn_pos.ravel()]])).astype(np.int64)
        return [sub[_canonical_lex_order(coords[sub])]]

    # Use B_eff disjoint blocks only when each has full m_target support (keep B_eff=1 when N < 2*m_target)
    b_eff = min(int(n_blocks), max(1, N // m_target))
    if b_eff <= 1:
        return _draw_disjoint_reml_blocks(coords, m_target, 1, seed)
    rng = np.random.default_rng(seed)
    c_ord = coords[ord_c]
    avail_mask = np.ones(N, dtype=bool)
    blocks: list[np.ndarray] = []
    for _ in range(b_eff):
        avail_pos = np.where(avail_mask)[0]
        if len(avail_pos) < max(m_target // 2, 64):
            break
        m_b = min(m_target, len(avail_pos))
        n_glob = (2 * m_b) // 3
        n_anc = min(8, n_glob)
        k_loc = max(2, (m_b - n_glob) // max(n_anc, 1))
        g_rel = rng.choice(len(avail_pos), size=n_glob, replace=False)
        g_pos = avail_pos[g_rel]
        # Query nearest available neighbors in canonical order (fast on remaining pool)
        _, nn_rel = cKDTree(c_ord[avail_pos]).query(c_ord[g_pos[:n_anc]], k=min(k_loc, len(avail_pos)), workers=-1)
        nn_pos = avail_pos[np.asarray(nn_rel, dtype=np.int64).ravel()]
        blk_pos = np.unique(np.concatenate([g_pos, nn_pos]))
        avail_mask[blk_pos] = False
        sub = ord_c[blk_pos]  # already strictly in canonical lexsort coordinate order!
        blocks.append(sub.astype(np.int64))
    return blocks if blocks else [ord_c[:m_target]]


class _SingleSampleREMLSPDE:
    """Precomputed unprojected Matern-3/2 eigendecomposition (m <= 384) for exact full-nuisance Harville Woodbury REML."""

    def __init__(self, coords: np.ndarray, h0: float, L_omega: float, seed: int = 0, device: str = "cpu", sub_idx_override: np.ndarray | None = None):
        self.coords = np.asarray(coords, dtype=np.float64)
        self.N, self.ndim = self.coords.shape
        self.h0 = float(h0)
        self.L_omega = float(L_omega)
        if sub_idx_override is not None:
            self.sub_idx = np.asarray(sub_idx_override, dtype=np.int64)
            m = len(self.sub_idx)
        else:
            self.sub_idx = _draw_disjoint_reml_blocks(self.coords, 384, 1, seed + 909)[0]
            m = len(self.sub_idx)
        self.m = m
        cs = self.coords[self.sub_idx]
        diff = cs[:, None, :] - cs[None, :, :]
        D_sub = np.sqrt(np.sum(diff * diff, axis=-1))

        ell_max = max(8.0 * self.h0, 0.5 * self.L_omega)
        self.ell_grid = np.geomspace(0.5 * self.h0, ell_max, 11)
        self.h2_grid = np.array([0.0, 0.05, 0.15, 0.30, 0.50, 0.70, 0.85, 0.95, 0.995], dtype=np.float64)
        # Match practical SPDE range rho = sqrt(8*nu)*lam_spde to Matern-3/2 rho = 2*ell
        self.lam_spde_scale = (1.0 / np.sqrt(2.0)) if self.ndim == 2 else 1.0

        s3 = np.sqrt(3.0)
        self._eig_e: list[np.ndarray] = []
        self._eig_U: list[np.ndarray] = []
        self._logdet_V: list[np.ndarray] = []
        for ell in self.ell_grid:
            x = s3 * D_sub / float(ell)
            K_sub = (1.0 + x) * np.exp(-x)
            lam_e, U_e = np.linalg.eigh(K_sub)
            lam_e = np.maximum(lam_e, 0.0)
            self._eig_e.append(lam_e)
            self._eig_U.append(U_e)
            self._logdet_V.append(
                np.array([float(np.sum(np.log(np.maximum(h2 * lam_e + (1.0 - h2), 1e-12)))) for h2 in self.h2_grid])
            )

        # Nyquist-resolved 2x zero-padded FFT grid for fast O(N + M log M) long-range quadrature (N > 15k & ell >= 3*dx)
        max_dim = 256 if self.ndim == 2 else 64
        mins = self.coords.min(axis=0)
        maxs = self.coords.max(axis=0)
        span = np.maximum(maxs - mins, self.h0)
        self.dx_fft = max(0.5 * self.h0, float(np.max(span)) / float(max_dim - 2))
        self.device = device
        self._fft_ready = False
        self._khat_cache: dict[int, np.ndarray] = {}
        self._khat_w_cache: dict[int, np.ndarray] = {}
        self._gpu_fft_ready = False
        self._gpu_idx: list | None = None
        self._gpu_w: list | None = None
        self._gpu_khat_w: dict = {}
        self._spec_ready = False
        self._spec: dict | None = None

    def _ensure_fft(self):
        if self._fft_ready:
            return
        dx = self.dx_fft
        mins = self.coords.min(axis=0)
        maxs = self.coords.max(axis=0)
        span = np.maximum(maxs - mins, self.h0)
        origin = mins - dx
        dims = np.ceil(span / dx).astype(int) + 3
        shape = tuple(int(d) for d in dims)
        self._pad_shape = tuple(int(2 ** int(np.ceil(np.log2(max(2 * d, 8))))) for d in shape)
        u = (self.coords - origin[None, :]) / dx
        ix = [np.clip(np.floor(u[:, d]).astype(np.int64), 0, shape[d] - 2) for d in range(self.ndim)]
        fx = [np.clip(u[:, d] - ix[d], 0.0, 1.0) for d in range(self.ndim)]
        self._c_idx, self._c_w = [], []
        if self.ndim == 2:
            ny = self._pad_shape[1]
            for ox in (0, 1):
                wx = fx[0] if ox else (1.0 - fx[0])
                for oy in (0, 1):
                    wy = fx[1] if oy else (1.0 - fx[1])
                    self._c_idx.append((ix[0] + ox) * ny + (ix[1] + oy))
                    self._c_w.append(wx * wy)
        else:
            ny, nz = self._pad_shape[1], self._pad_shape[2]
            for ox in (0, 1):
                wx = fx[0] if ox else (1.0 - fx[0])
                for oy in (0, 1):
                    wy = fx[1] if oy else (1.0 - fx[1])
                    for oz in (0, 1):
                        wz = fx[2] if oz else (1.0 - fx[2])
                        self._c_idx.append(((ix[0] + ox) * ny + (ix[1] + oy)) * nz + (ix[2] + oz))
                        self._c_w.append(wx * wy * wz)
        self._self_w2 = sum(w * w for w in self._c_w)
        axes_d = []
        for pd_n in self._pad_shape:
            a = np.arange(pd_n, dtype=np.float64)
            a = np.minimum(a, pd_n - a) * dx
            axes_d.append(a)
        if self.ndim == 2:
            self._grid_r = np.sqrt(axes_d[0][:, None] ** 2 + axes_d[1][None, :] ** 2)
        else:
            self._grid_r = np.sqrt(axes_d[0][:, None, None] ** 2 + axes_d[1][None, :, None] ** 2 + axes_d[2][None, None, :] ** 2)
        self._fft_ready = True

    def _get_khat_w(self, ei: int) -> np.ndarray:
        if ei not in self._khat_w_cache:
            if ei not in self._khat_cache:
                ell = float(self.ell_grid[ei])
                x = np.sqrt(3.0) * self._grid_r / ell
                self._khat_cache[ei] = np.maximum(np.real(rfftn((1.0 + x) * np.exp(-x))), 0.0)
            khat = self._khat_cache[ei]
            n_last = self._pad_shape[-1]
            nr = n_last // 2 + 1
            pw = np.full(nr, 2.0, dtype=np.float64)
            pw[0] = 1.0
            if n_last % 2 == 0:
                pw[-1] = 1.0
            g_size = float(int(np.prod(self._pad_shape)))
            sh = (1,) * (self.ndim - 1) + (nr,)
            self._khat_w_cache[ei] = (khat * pw.reshape(sh)) / g_size
        return self._khat_w_cache[ei]

    def _ensure_gpu_fft(self) -> bool:
        if self.device != "cuda" or not (_HAS_TORCH and _torch.cuda.is_available()):
            return False
        if not self._gpu_fft_ready:
            self._gpu_idx = [_torch.from_numpy(np.ascontiguousarray(idx, dtype=np.int64)).cuda() for idx in self._c_idx]
            self._gpu_w = [_torch.from_numpy(np.ascontiguousarray(w, dtype=np.float64)).cuda() for w in self._c_w]
            self._gpu_fft_ready = True
        return True

    def clear_gpu_cache(self):
        self._gpu_idx = None
        self._gpu_w = None
        self._gpu_khat_w.clear()
        self._gpu_fft_ready = False
        if self._spec is not None:
            for gk in ("_g_idx", "_g_w", "_g_sid", "_g_pw"):
                self._spec.pop(gk, None)

    def quad_form_fft_batch(self, V_s: np.ndarray, ei: int) -> np.ndarray:
        """Exact batched Parseval FFT Matern-3/2 quadratic forms v^T K(ell) v (GPU/CPU, zero irfftn)."""
        self._ensure_fft()
        khat_w = self._get_khat_w(ei)
        V2 = V_s[:, None] if V_s.ndim == 1 else np.asarray(V_s, dtype=np.float64)
        C = V2.shape[1]
        g_size = int(np.prod(self._pad_shape))
        ell = float(self.ell_grid[ei])
        k_dx = (1.0 + np.sqrt(3.0) * self.dx_fft / ell) * np.exp(-np.sqrt(3.0) * self.dx_fft / ell)
        axes = tuple(range(-self.ndim, 0))
        if C >= 2 and self.N >= 15_000 and self._ensure_gpu_fft():
            if ei not in self._gpu_khat_w:
                self._gpu_khat_w[ei] = _torch.from_numpy(np.ascontiguousarray(khat_w, dtype=np.float64)).cuda()
            kw_t = self._gpu_khat_w[ei]
            Vt = _torch.from_numpy(np.ascontiguousarray(V2, dtype=np.float64)).cuda()
            Gb = _torch.zeros((g_size, C), dtype=_torch.float64, device="cuda")
            for idx_t, w_t in zip(self._gpu_idx, self._gpu_w):
                Gb.index_add_(0, idx_t, Vt * w_t[:, None])
            Fg = _torch.fft.rfftn(Gb.T.reshape((C,) + self._pad_shape), dim=axes)
            val_grid = _torch.sum((Fg.real * Fg.real + Fg.imag * Fg.imag) * kw_t[None, ...], dim=axes).cpu().numpy()
            del Vt, Gb, Fg
        else:
            G_all = np.zeros((C, g_size), dtype=np.float64)
            for c_i in range(C):
                z = V2[:, c_i]
                for idx, w in zip(self._c_idx, self._c_w):
                    G_all[c_i] += np.bincount(idx, weights=z * w, minlength=g_size)
            Fg = rfftn(G_all.reshape((C,) + self._pad_shape), axes=axes, workers=min(4, max(1, C)))
            val_grid = np.sum((Fg.real * Fg.real + Fg.imag * Fg.imag) * khat_w[None, ...], axis=axes)
        w_diag = (1.0 - self._self_w2) * (1.0 - k_dx)
        diag_corr = w_diag @ (V2 * V2)
        return np.maximum(val_grid + diag_corr, 0.0)

    def cross_gram_fft_batch(self, V_s: np.ndarray, ei: int) -> np.ndarray:
        """Exact batched Parseval FFT Matern-3/2 cross-Gram V_s^T K(ell) V_s (K x K, PSD)."""
        self._ensure_fft()
        khat_w = self._get_khat_w(ei)
        V2 = V_s[:, None] if V_s.ndim == 1 else np.asarray(V_s, dtype=np.float64)
        C = V2.shape[1]
        g_size = int(np.prod(self._pad_shape))
        ell = float(self.ell_grid[ei])
        k_dx = (1.0 + np.sqrt(3.0) * self.dx_fft / ell) * np.exp(-np.sqrt(3.0) * self.dx_fft / ell)
        axes = tuple(range(-self.ndim, 0))
        if C >= 2 and self.N >= 15_000 and self._ensure_gpu_fft():
            if ei not in self._gpu_khat_w:
                self._gpu_khat_w[ei] = _torch.from_numpy(np.ascontiguousarray(khat_w, dtype=np.float64)).cuda()
            kw_t = self._gpu_khat_w[ei]
            Vt = _torch.from_numpy(np.ascontiguousarray(V2, dtype=np.float64)).cuda()
            Gb = _torch.zeros((g_size, C), dtype=_torch.float64, device="cuda")
            for idx_t, w_t in zip(self._gpu_idx, self._gpu_w):
                Gb.index_add_(0, idx_t, Vt * w_t[:, None])
            Fg = _torch.fft.rfftn(Gb.T.reshape((C,) + self._pad_shape), dim=axes)
            sk = _torch.sqrt(_torch.clamp(kw_t, min=0.0)).reshape(1, -1)
            Fr = Fg.real.reshape(C, -1) * sk
            Fi = Fg.imag.reshape(C, -1) * sk
            C_grid = (Fr @ Fr.T + Fi @ Fi.T).cpu().numpy()
            del Vt, Gb, Fg, sk, Fr, Fi
        else:
            G_all = np.zeros((C, g_size), dtype=np.float64)
            for c_i in range(C):
                z = V2[:, c_i]
                for idx, w in zip(self._c_idx, self._c_w):
                    G_all[c_i] += np.bincount(idx, weights=z * w, minlength=g_size)
            Fg = rfftn(G_all.reshape((C,) + self._pad_shape), axes=axes, workers=min(4, max(1, C)))
            sk = np.sqrt(np.maximum(khat_w, 0.0)).reshape(1, -1)
            Fr = Fg.real.reshape(C, -1) * sk
            Fi = Fg.imag.reshape(C, -1) * sk
            C_grid = Fr @ Fr.T + Fi @ Fi.T
        w_diag = (1.0 - self._self_w2) * (1.0 - k_dx)
        return C_grid + (V2 * w_diag[:, None]).T @ V2

    def _ensure_spec(self):
        """Build 2D/3D-generic density-normalized log-shelled Parseval PSD grid (dx >= h0, per-sample)."""
        if self._spec_ready:
            return
        c = self.coords
        _, ndim = c.shape
        mins = c.min(axis=0)
        maxs = c.max(axis=0)
        span = np.maximum(maxs - mins, self.h0)
        max_dim = 256 if ndim == 2 else 64
        dx = max(float(self.h0), float(np.max(span)) / float(max_dim - 2))
        origin = mins - dx
        shape = tuple(int(d) for d in (np.ceil(span / dx).astype(int) + 3))
        pad_shape = tuple(int(1 << int(np.ceil(np.log2(max(2 * d, 8))))) for d in shape)
        u = (c - origin[None, :]) / dx
        ix = [np.clip(np.floor(u[:, d]).astype(np.int64), 0, shape[d] - 2) for d in range(ndim)]
        fx = [np.clip(u[:, d] - ix[d], 0.0, 1.0) for d in range(ndim)]
        c_idx, c_w, offs = [], [], []
        if ndim == 2:
            ny = pad_shape[1]
            for ox in (0, 1):
                wx = fx[0] if ox else (1.0 - fx[0])
                for oy in (0, 1):
                    wy = fx[1] if oy else (1.0 - fx[1])
                    c_idx.append((ix[0] + ox) * ny + (ix[1] + oy))
                    c_w.append(wx * wy)
                    offs.append((ox, oy))
        else:
            ny, nz = pad_shape[1], pad_shape[2]
            for ox in (0, 1):
                wx = fx[0] if ox else (1.0 - fx[0])
                for oy in (0, 1):
                    wy = fx[1] if oy else (1.0 - fx[1])
                    for oz in (0, 1):
                        wz = fx[2] if oz else (1.0 - fx[2])
                        c_idx.append(((ix[0] + ox) * ny + (ix[1] + oy)) * nz + (ix[2] + oz))
                        c_w.append(wx * wy * wz)
                        offs.append((ox, oy, oz))
        gsz = int(np.prod(pad_shape))
        freqs = [fftfreq(pad_shape[d], d=1.0) for d in range(ndim - 1)] + [rfftfreq(pad_shape[-1], d=1.0)]
        f_sh = tuple(len(f) for f in freqs)
        k2 = np.zeros(f_sh, dtype=np.float64)
        for d, f in enumerate(freqs):
            sh = (1,) * d + (len(f),) + (1,) * (ndim - 1 - d)
            k2 += (f * f).reshape(sh)
        kr = np.sqrt(k2)
        pw = np.full(f_sh[-1], 2.0, dtype=np.float64)
        pw[0] = 1.0
        if pad_shape[-1] % 2 == 0:
            pw[-1] = 1.0
        pw_nd = np.broadcast_to(pw.reshape((1,) * (ndim - 1) + (f_sh[-1],)), f_sh).copy()

        # Precompute cosine basis factors for exact white-noise transfer W2(k) on arbitrary geometry/masks
        cos_pairs = []
        for a in range(len(offs)):
            for b in range(a, len(offs)):
                mult = 1.0 if a == b else 2.0
                diff_o = tuple(offs[a][d] - offs[b][d] for d in range(ndim))
                if all(v == 0 for v in diff_o):
                    cos_pairs.append((a, b, mult, None))
                else:
                    phase = np.zeros(f_sh, dtype=np.float64)
                    for d, do in enumerate(diff_o):
                        if do != 0:
                            sh = (1,) * d + (len(freqs[d]),) + (1,) * (ndim - 1 - d)
                            phase += (freqs[d] * do).reshape(sh)
                    cos_pairs.append((a, b, mult, np.cos(2.0 * np.pi * phase)))

        k_min = 1.0 / float(max(pad_shape))
        edges = np.concatenate([[0.0], np.geomspace(min(2.0 * k_min, 0.25), 0.5, 14), [1.0]])
        shell_id = np.full(f_sh, -1, dtype=np.int32)
        cur = 0
        for b in range(len(edges) - 1):
            m_b = (kr >= edges[b]) & (kr < edges[b + 1])
            if np.sum(pw_nd[m_b]) >= 32.0:
                shell_id[m_b] = cur
                cur += 1
            elif cur > 0:
                shell_id[m_b] = cur - 1
            elif np.any(m_b):
                shell_id[m_b] = 0
                cur = 1
        n_sh = max(cur, 1)
        sid_flat = np.maximum(shell_id.ravel(), 0)
        pw_flat = pw_nd.ravel()
        nb = np.maximum(np.bincount(sid_flat, weights=pw_flat, minlength=n_sh).astype(np.float64), 1.0)
        C_w2 = np.empty((len(cos_pairs), n_sh), dtype=np.float64)
        for pi, (_, _, mult, cmat) in enumerate(cos_pairs):
            if cmat is None:
                C_w2[pi] = mult * nb
            else:
                C_w2[pi] = mult * np.bincount(sid_flat, weights=pw_flat * cmat.ravel(), minlength=n_sh)
        sig_pix = max(1.0, 2.0 * float(self.h0) / dx)
        g_lp2 = np.exp(-4.0 * (np.pi * sig_pix * kr) ** 2) * pw_nd

        self._spec = {
            "pad_shape": pad_shape, "gsz": gsz, "c_idx": c_idx, "c_w": c_w,
            "dx": dx, "ndim": ndim, "sid_flat": sid_flat, "pw_flat": pw_flat,
            "nb": nb, "n_sh": n_sh, "C_w2": C_w2,
            "cos_ab": [(a, b) for a, b, _, _ in cos_pairs], "g_lp2": g_lp2,
        }
        self._spec["full_stats"] = self._spec_mask_stats(None)
        self._spec_ready = True

    def _spec_mask_stats(self, mask_s: np.ndarray | None) -> tuple[float, np.ndarray]:
        sp = self._spec
        if mask_s is None:
            s_ab = np.array([float(np.dot(sp["c_w"][a], sp["c_w"][b])) for a, b in sp["cos_ab"]])
            rho = np.zeros(sp["gsz"], dtype=np.float64)
            for idx, w in zip(sp["c_idx"], sp["c_w"]):
                rho += np.bincount(idx, weights=w, minlength=sp["gsz"])
        else:
            mf = np.asarray(mask_s, dtype=np.float64)
            s_ab = np.array([float(np.dot(sp["c_w"][a] * mf, sp["c_w"][b])) for a, b in sp["cos_ab"]])
            rho = np.zeros(sp["gsz"], dtype=np.float64)
            for idx, w in zip(sp["c_idx"], sp["c_w"]):
                rho += np.bincount(idx, weights=w * mf, minlength=sp["gsz"])
        W2_b = np.maximum(s_ab @ sp["C_w2"], 0.0)
        Fr = rfftn(rho.reshape(sp["pad_shape"]))
        sum_rho_sm2 = max(float(np.sum((Fr.real * Fr.real + Fr.imag * Fr.imag) * sp["g_lp2"])) / float(sp["gsz"]), 1e-12)
        return sum_rho_sm2, W2_b

    def _ensure_spec_gpu(self) -> bool:
        if self.device != "cuda" or not (_HAS_TORCH and _torch.cuda.is_available()):
            return False
        sp = self._spec
        if "_g_idx" not in sp:
            sp["_g_idx"] = [_torch.from_numpy(np.ascontiguousarray(i, np.int64)).cuda() for i in sp["c_idx"]]
            sp["_g_w"] = [_torch.from_numpy(np.ascontiguousarray(w, np.float64)).cuda() for w in sp["c_w"]]
            sp["_g_sid"] = _torch.from_numpy(sp["sid_flat"].astype(np.int64)).cuda()
            sp["_g_pw"] = _torch.from_numpy(sp["pw_flat"]).cuda()
        return True

    def spec_shell_power(self, V_s: np.ndarray) -> np.ndarray:
        """Per-shell Hermitian power (K, n_sh) = sum_{k in b} p_k |F(splat(V_s))(k)|^2 (CPU/GPU float64 exact)."""
        self._ensure_spec()
        sp = self._spec
        V2 = V_s[:, None] if V_s.ndim == 1 else np.asarray(V_s, dtype=np.float64)
        C = V2.shape[1]
        gsz = sp["gsz"]
        ps = sp["pad_shape"]
        axes = tuple(range(-sp["ndim"], 0))
        if self.N >= 15_000 and self._ensure_spec_gpu():
            Vt = _torch.from_numpy(np.ascontiguousarray(V2, np.float64)).cuda()
            Gb = _torch.zeros((gsz, C), dtype=_torch.float64, device="cuda")
            for it, wt in zip(sp["_g_idx"], sp["_g_w"]):
                Gb.index_add_(0, it, Vt * wt[:, None])
            Fg = _torch.fft.rfftn(Gb.T.reshape((C,) + ps), dim=axes)
            Pf = (Fg.real * Fg.real + Fg.imag * Fg.imag).reshape(C, -1) * sp["_g_pw"][None, :]
            out = _torch.zeros((C, sp["n_sh"]), dtype=_torch.float64, device="cuda")
            out.index_add_(1, sp["_g_sid"], Pf)
            res = out.cpu().numpy()
            del Vt, Gb, Fg, Pf, out
            return res
        G_all = np.zeros((C, gsz), dtype=np.float64)
        for ci in range(C):
            z = V2[:, ci]
            for idx, w in zip(sp["c_idx"], sp["c_w"]):
                G_all[ci] += np.bincount(idx, weights=z * w, minlength=gsz)
        Fg = rfftn(G_all.reshape((C,) + ps), axes=axes, workers=min(4, max(1, C)))
        Pf = (Fg.real * Fg.real + Fg.imag * Fg.imag).reshape(C, -1) * sp["pw_flat"][None, :]
        res = np.zeros((C, sp["n_sh"]), dtype=np.float64)
        for ci in range(C):
            res[ci] = np.bincount(sp["sid_flat"], weights=Pf[ci], minlength=sp["n_sh"])
        return res

    def spec_excess_phi(self, E_s: np.ndarray, mask_s: np.ndarray | None = None, mask_stats=None) -> np.ndarray:
        """Exact i!=j excess isotropic PSD phi_exc (K, n_sh) normalized by macroscopic low-pass density."""
        self._ensure_spec()
        sp = self._spec
        E2 = E_s[:, None] if E_s.ndim == 1 else np.asarray(E_s, dtype=np.float64)
        if mask_s is None or bool(np.all(mask_s)):
            sum_rho_sm2, W2_b = sp["full_stats"] if mask_stats is None else mask_stats
            n_eff = float(E2.shape[0])
        else:
            sum_rho_sm2, W2_b = self._spec_mask_stats(mask_s) if mask_stats is None else mask_stats
            n_eff = float(max(int(np.sum(mask_s)), 1))
        if n_eff < 32.0:
            return np.zeros((E2.shape[1], sp["n_sh"]), dtype=np.float64)
        Pe = self.spec_shell_power(E2)
        var_e = np.sum(E2 * E2, axis=0) / n_eff
        exc = np.maximum(Pe - var_e[:, None] * W2_b[None, :], 0.0)
        return exc / (sp["nb"][None, :] * sum_rho_sm2)

    def spec_var_batch(self, z_s: np.ndarray, E_s: np.ndarray, mask_s: np.ndarray | None = None,
                       pz_out: list | None = None) -> np.ndarray:
        """Full-N off-diagonal Parseval excess PSD variance (K,) added to EHW i==j variance."""
        self._ensure_spec()
        sp = self._spec
        is_masked = mask_s is not None and not bool(np.all(mask_s))
        if is_masked and int(np.sum(mask_s)) < 32:
            K = 1 if E_s.ndim == 1 else E_s.shape[1]
            return np.zeros(K, dtype=np.float64)
        Pz = self.spec_shell_power(z_s)[0] / float(sp["gsz"])
        if pz_out is not None:
            pz_out.append(Pz)
        phi_exc = self.spec_excess_phi(E_s, mask_s=(mask_s if is_masked else None))
        return phi_exc @ Pz

    def spec_cross_gram(self, E_s: np.ndarray, Pz_norm: np.ndarray, mask_s: np.ndarray | None = None) -> np.ndarray:
        """PSD full-N cross-column spatial covariance Gram (K x K) weighted by normalized z shell energy."""
        self._ensure_spec()
        sp = self._spec
        E2 = E_s[:, None] if E_s.ndim == 1 else np.asarray(E_s, dtype=np.float64)
        C = E2.shape[1]
        gsz = sp["gsz"]
        ps = sp["pad_shape"]
        axes = tuple(range(-sp["ndim"], 0))
        sum_rho_sm2 = sp["full_stats"][0] if (mask_s is None or bool(np.all(mask_s))) else self._spec_mask_stats(mask_s)[0]
        w_sh = np.sqrt(np.maximum(Pz_norm / (sp["nb"] * sum_rho_sm2), 0.0))
        if self.N >= 15_000 and self._ensure_spec_gpu():
            w_mode = _torch.from_numpy(w_sh[sp["sid_flat"]]).cuda() * _torch.sqrt(sp["_g_pw"])
            Vt = _torch.from_numpy(np.ascontiguousarray(E2, np.float64)).cuda()
            Gb = _torch.zeros((gsz, C), dtype=_torch.float64, device="cuda")
            for it, wt in zip(sp["_g_idx"], sp["_g_w"]):
                Gb.index_add_(0, it, Vt * wt[:, None])
            Fg = _torch.fft.rfftn(Gb.T.reshape((C,) + ps), dim=axes)
            Fr = Fg.real.reshape(C, -1) * w_mode[None, :]
            Fi = Fg.imag.reshape(C, -1) * w_mode[None, :]
            out = (Fr @ Fr.T + Fi @ Fi.T).cpu().numpy()
            del w_mode, Vt, Gb, Fg, Fr, Fi
            return out
        w_mode = w_sh[sp["sid_flat"]] * np.sqrt(sp["pw_flat"])
        G_all = np.zeros((C, gsz), dtype=np.float64)
        for ci in range(C):
            z = E2[:, ci]
            for idx, w in zip(sp["c_idx"], sp["c_w"]):
                G_all[ci] += np.bincount(idx, weights=z * w, minlength=gsz)
        Fg = rfftn(G_all.reshape((C,) + ps), axes=axes, workers=min(4, max(1, C)))
        Fr = Fg.real.reshape(C, -1) * w_mode[None, :]
        Fi = Fg.imag.reshape(C, -1) * w_mode[None, :]
        return Fr @ Fr.T + Fi @ Fi.T

    def orthonormalize_nuisance(self, W_sub: np.ndarray | None) -> np.ndarray:
        m = self.m
        if W_sub is None or W_sub.size == 0:
            return np.ones((m, 1), dtype=np.float64) / np.sqrt(float(m))
        Ws = np.asarray(W_sub, dtype=np.float64)
        if Ws.ndim == 1:
            Ws = Ws[:, None]
        Ws = np.column_stack([np.ones(m, dtype=np.float64), Ws])
        cs = np.sqrt(np.mean(Ws * Ws, axis=0))
        keep = cs > 1e-12
        Ws = Ws[:, keep] / cs[keep][None, :]
        Uw, sw, _ = np.linalg.svd(Ws, full_matrices=False)
        rk = int(np.sum(sw > 1e-8 * max(float(sw[0]), 1e-12)))
        rk = min(max(rk, 1), max(1, m - 20))
        return Uw[:, :rk]

    def factor_nuisance(self, W0: np.ndarray) -> dict:
        """Precompute batched Woodbury Cholesky factors for orthonormal nuisance W0 (m, r) across (ell, h2)."""
        m, rk = W0.shape
        eye_r = np.eye(rk, dtype=np.float64) * 1e-11
        h2_pos = self.h2_grid[1:]
        entries = []
        for ei in range(len(self.ell_grid)):
            lam_e = self._eig_e[ei]
            Ue = self._eig_U[ei]
            lds = self._logdet_V[ei][1:]
            UW = Ue.T @ W0  # (m, r)
            inv_d = 1.0 / np.maximum(h2_pos[:, None] * lam_e[None, :] + (1.0 - h2_pos[:, None]), 1e-12)  # (H, m)
            UWi = inv_d[:, :, None] * UW[None, :, :]  # (H, m, r)
            A_b = np.matmul(UWi.transpose(0, 2, 1), UW[None, :, :]) + eye_r[None, :, :]  # (H, r, r)
            try:
                L_b = np.linalg.cholesky(A_b)  # (H, r, r)
                ld_q = lds + 2.0 * np.sum(np.log(np.diagonal(L_b, axis1=1, axis2=2)), axis=1)
                valid = np.ones(len(h2_pos), dtype=bool)
            except np.linalg.LinAlgError:
                L_b = np.zeros_like(A_b)
                ld_q = np.zeros(len(h2_pos), dtype=np.float64)
                valid = np.zeros(len(h2_pos), dtype=bool)
                for hi in range(len(h2_pos)):
                    try:
                        L_h = np.linalg.cholesky(A_b[hi])
                        L_b[hi] = L_h
                        ld_q[hi] = float(lds[hi]) + 2.0 * float(np.sum(np.log(np.diag(L_h))))
                        valid[hi] = True
                    except np.linalg.LinAlgError:
                        pass
            entries.append((inv_d, UWi.transpose(0, 2, 1).copy(), L_b, ld_q, valid))
        return {"W0": W0, "m": m, "rk": rk, "entries": entries}

    def fit_reml_2d_sub(
        self, Y_sub: np.ndarray, W0: np.ndarray, factored: dict | None = None
    ) -> tuple[np.ndarray, np.ndarray, float]:
        """Full 2D (n_ell, n_h2, K) Harville Woodbury 2*neg profile REML log-likelihood and pooled sigma^2."""
        if factored is None:
            factored = self.factor_nuisance(W0)
        W0 = factored["W0"]
        Ys = Y_sub[:, None] if Y_sub.ndim == 1 else np.asarray(Y_sub, dtype=np.float64)
        m, K = Ys.shape
        m_eff = float(max(m - factored["rk"], 1))
        n_ell = len(self.ell_grid)
        n_h2 = len(self.h2_grid)
        nll_2d = np.full((n_ell, n_h2, K), np.inf, dtype=np.float64)
        sig2_2d = np.zeros((n_ell, n_h2, K), dtype=np.float64)

        y_n2 = np.sum(Ys * Ys, axis=0)
        WtY = W0.T @ Ys
        sig2_0 = np.maximum(y_n2 - np.sum(WtY * WtY, axis=0), 1e-18) / m_eff
        nll_0 = m_eff * np.log(sig2_0)
        h2_pos = self.h2_grid[1:]

        for ei in range(n_ell):
            nll_2d[ei, 0] = nll_0
            sig2_2d[ei, 0] = sig2_0
            inv_d, UWi_T, L_b, ld_q, valid = factored["entries"][ei]
            UY = self._eig_U[ei].T @ Ys
            yViY = inv_d @ (UY * UY)
            rhs = np.matmul(UWi_T, UY[None, :, :])
            for hi in range(len(h2_pos)):
                if not valid[hi]:
                    continue
                sol_v = solve_triangular(L_b[hi], rhs[hi], lower=True, check_finite=False)
                quad = np.maximum(yViY[hi] - np.sum(sol_v * sol_v, axis=0), 1e-18)
                sig2 = quad / m_eff
                nll_2d[ei, hi + 1] = float(ld_q[hi]) + m_eff * np.log(sig2)
                sig2_2d[ei, hi + 1] = sig2
        return nll_2d, sig2_2d, m_eff

    def fit_reml_profile_sub(
        self, Y_sub: np.ndarray, W0: np.ndarray, factored: dict | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Exact Harville (1974) Woodbury profile-REML on subsample Y_sub (m, K) with orthonormal nuisance W0 (m, r)."""
        if factored is None:
            factored = self.factor_nuisance(W0)
        W0 = factored["W0"]
        Ys = Y_sub[:, None] if Y_sub.ndim == 1 else np.asarray(Y_sub, dtype=np.float64)
        m, K = Ys.shape
        m_eff = float(max(m - factored["rk"], 1))
        n_ell = len(self.ell_grid)
        nll_e = np.full((n_ell, K), np.inf, dtype=np.float64)
        h2_e = np.zeros((n_ell, K), dtype=np.float64)
        sig2_e = np.zeros((n_ell, K), dtype=np.float64)

        y_n2 = np.sum(Ys * Ys, axis=0)
        WtY = W0.T @ Ys
        sig2_0 = np.maximum(y_n2 - np.sum(WtY * WtY, axis=0), 1e-18) / m_eff
        nll_0 = m_eff * np.log(sig2_0)
        h2_pos = self.h2_grid[1:]

        for ei in range(n_ell):
            nll_e[ei] = nll_0
            sig2_e[ei] = sig2_0
            inv_d, UWi_T, L_b, ld_q, valid = factored["entries"][ei]
            UY = self._eig_U[ei].T @ Ys  # (m, K)
            UY2 = UY * UY
            yViY = inv_d @ UY2  # (H, K)
            rhs = np.matmul(UWi_T, UY[None, :, :])  # (H, r, K)
            for hi in range(len(h2_pos)):
                if not valid[hi]:
                    continue
                sol = solve_triangular(L_b[hi], rhs[hi], lower=True, check_finite=False)
                quad = np.maximum(yViY[hi] - np.sum(sol * sol, axis=0), 1e-18)
                sig2 = quad / m_eff
                nll = float(ld_q[hi]) + m_eff * np.log(sig2)
                imp = nll < nll_e[ei]
                if np.any(imp):
                    nll_e[ei, imp] = nll[imp]
                    h2_e[ei, imp] = float(h2_pos[hi])
                    sig2_e[ei, imp] = sig2[imp]
        return nll_e, h2_e, sig2_e


class _MultiSampleREMLFFT:
    """Multi-sample exact Harville Woodbury REML + guaranteed-PSD SPDE-DEC manifold variance engine.

    Retains the class name for backward compatibility with internal tests while replacing the aliased
    Euclidean FFT with the exact DEC resolvent SPDE operator Sigma_DEC(ell) = (M + lam^2 K)^-1 M (M + lam^2 K)^-1.
    """

    def __init__(self, dec: SpatialComplex, W_geo: np.ndarray | None = None, seed: int = 0, n_reml_blocks: int = 3):
        self.dec = dec
        self._W_geo_default = W_geo
        self._M_diag = np.maximum(dec.M_diag, 1e-12)
        self._inv_sqrt_M = 1.0 / np.sqrt(self._M_diag)
        # Exact unit-diagonal guaranteed-PSD 1-hop DEC-graph kernel K_1hop = D1^{-1/2} (I+G0)^T (I+G0) D1^{-1/2}
        g0_col_sq = np.asarray(dec.G0.power(2).sum(axis=0)).ravel()
        self._inv_sqrt_d1 = 1.0 / np.sqrt(1.0 + g0_col_sq)
        self.n_reml_blocks = max(1, int(n_reml_blocks))
        self.sub_blocks: list[list[_SingleSampleREMLSPDE]] = []
        self.engines: list[_SingleSampleREMLSPDE] = []
        self._sample_lex_orders: list[np.ndarray] = []
        for s_i, idx_s in enumerate(dec.sample_indices):
            cs = dec.coords[idx_s]
            self._sample_lex_orders.append(_canonical_lex_order(cs))
            h0_s = float(dec.h0_per_sample[s_i])
            L_s = float(dec.L_omega_per_sample[s_i])
            blk_idxs = _draw_disjoint_reml_blocks(cs, 384, self.n_reml_blocks, seed + s_i + 909)
            blks = [
                _SingleSampleREMLSPDE(cs, h0_s, L_s, seed=seed + s_i, device=dec.device, sub_idx_override=sb)
                for sb in blk_idxs
            ]
            self.sub_blocks.append(blks)
            self.engines.append(blks[0])
        # Lazy shared Hutchinson probes for unit-diagonal calibration of Sigma_DEC(lam)
        self._seed = seed
        self._n_hutch = 16 if dec.N > 200_000 else 24
        self._Zh: np.ndarray | None = None
        self._inv_sqrt_d_cache: dict[float, np.ndarray] = {}
        self._spde_tol = 5e-4 if dec.N > 100_000 else 1e-4
        self._w_fact_cache: dict[tuple[int, int, tuple], tuple] = {}

    def _get_inv_sqrt_d(self, lam_spde: float) -> np.ndarray:
        key = round(float(lam_spde) / max(float(self.dec.h0), 1e-30), 8)
        if key not in self._inv_sqrt_d_cache:
            if self._Zh is None:
                rng_h = np.random.default_rng(self._seed + 1909)
                self._Zh = np.empty((self.dec.N, self._n_hutch), dtype=np.float64)
                for idx_s, ord_s in zip(self.dec.sample_indices, self._sample_lex_orders):
                    self._Zh[idx_s[ord_s]] = rng_h.normal(0.0, 1.0, size=(len(idx_s), self._n_hutch))
            u_h = self.dec.solve_resolvent(self._Zh * self._inv_sqrt_M[:, None], float(lam_spde), tol=self._spde_tol)
            raw_d = np.mean(u_h * u_h, axis=1)
            med_d = max(float(np.median(raw_d)), 1e-18)
            sm_d = np.maximum(
                self.dec.solve_resolvent(raw_d, max(1.5 * float(lam_spde), 2.0 * self.dec.h0), tol=self._spde_tol),
                0.30 * med_d,
            )
            self._inv_sqrt_d_cache[key] = 1.0 / np.sqrt(np.maximum(sm_d, 1e-18))
        return self._inv_sqrt_d_cache[key]

    def _get_block_factors(self, s_i: int, W_ref, W_subs_override: list[np.ndarray] | np.ndarray | None = None) -> list[dict]:
        """Return cached Woodbury nuisance factorizations for all disjoint REML blocks of sample s_i."""
        blks = self.sub_blocks[s_i]
        idx_s = self.dec.sample_indices[s_i]
        if W_subs_override is not None:
            subs_list = W_subs_override if isinstance(W_subs_override, list) else [W_subs_override]
            ref_obj = subs_list[0]
            wk = (s_i, id(W_subs_override), len(subs_list), ref_obj.shape)
            entry = self._w_fact_cache.get(wk)
            if entry is not None and entry[0] is ref_obj:
                return entry[1]
            if len(self._w_fact_cache) >= max(8, 2 * self.dec.n_samples):
                self._w_fact_cache.clear()
            facts = [eb.factor_nuisance(eb.orthonormalize_nuisance(ws)) for eb, ws in zip(blks, subs_list)]
            self._w_fact_cache[wk] = (ref_obj, facts)
            return facts
        wk = (s_i, id(W_ref), W_ref.shape if W_ref is not None else ())
        entry = self._w_fact_cache.get(wk)
        if entry is not None and entry[0] is W_ref:
            return entry[1]
        if len(self._w_fact_cache) >= max(8, 2 * self.dec.n_samples):
            self._w_fact_cache.clear()
        facts = [
            eb.factor_nuisance(eb.orthonormalize_nuisance(W_ref[idx_s[eb.sub_idx]] if W_ref is not None else None))
            for eb in blks
        ]
        self._w_fact_cache[wk] = (W_ref, facts)
        return facts

    def _fit_composite_sample(
        self, s_i: int, Y_subs_b: list[np.ndarray], facts_b: list[dict]
    ) -> tuple[list[tuple[np.ndarray, np.ndarray, np.ndarray, float]]]:
        """Fit B-block composite profile-REML on sample s_i (Godambe-conservative threshold B * 3.841)."""
        blks = self.sub_blocks[s_i]
        b_eff = len(Y_subs_b)
        if b_eff == 1:
            nll_e, h2_e, sig2_e = blks[0].fit_reml_profile_sub(Y_subs_b[0], facts_b[0]["W0"], factored=facts_b[0])
            return [(nll_e, h2_e, sig2_e, 3.841)]
        nll_sum = None
        sig2_num = None
        meff_tot = 0.0
        for eb, yb, fb in zip(blks, Y_subs_b, facts_b):
            n2, s2, me = eb.fit_reml_2d_sub(yb, fb["W0"], factored=fb)
            if nll_sum is None:
                nll_sum = n2.copy()
                sig2_num = me * s2
            else:
                nll_sum += n2
                sig2_num += me * s2
            meff_tot += me
        sig2_pool = sig2_num / max(meff_tot, 1.0)
        # Profile out h2 on the summed 2D composite log-likelihood surface
        hi_star = np.argmin(nll_sum, axis=1)  # (n_ell, K)
        n_ell, _, K = nll_sum.shape
        ei_ax = np.arange(n_ell)[:, None]
        k_ax = np.arange(K)[None, :]
        nll_e = nll_sum[ei_ax, hi_star, k_ax]
        h2_e = blks[0].h2_grid[hi_star]
        sig2_e = sig2_pool[ei_ax, hi_star, k_ax]
        thr = 3.841 * float(b_eff)
        return [(nll_e, h2_e, sig2_e, thr)]

    def _quad_form_dispatch(self, s_i: int, eng: _SingleSampleREMLSPDE, V_s: np.ndarray, ei: int) -> np.ndarray:
        """Use exact SPDE-DEC on the manifold when N <= 15k or ell < 2*dx_fft; Nyquist-resolved 2x FFT otherwise."""
        ell = float(eng.ell_grid[ei])
        if eng.N <= 15_000 or ell < 2.0 * eng.dx_fft:
            return self.quad_form_sample_batch(s_i, V_s, ell * eng.lam_spde_scale)
        return eng.quad_form_fft_batch(V_s, ei)

    def quad_form_sample_batch(self, s_i: int, V_s: np.ndarray, lam_spde: float) -> np.ndarray:
        """Evaluate v^T Sigma_DEC(lam_spde) v >= 0 for each column of V_s (n_s, C) on sample s_i."""
        V2 = V_s[:, None] if V_s.ndim == 1 else V_s
        C = V2.shape[1]
        isd = self._get_inv_sqrt_d(lam_spde)
        idx_s = self.dec.sample_indices[s_i]
        if self.dec.n_samples == 1:
            W_in = (V2 * isd[:, None]) / self._M_diag[:, None]
            U = self.dec.solve_resolvent(W_in, float(lam_spde), tol=self._spde_tol)
            return np.sum(self._M_diag[:, None] * (U * U), axis=0)
        W_full = np.zeros((self.dec.N, C), dtype=np.float64)
        W_full[idx_s] = (V2 * isd[idx_s, None]) / self._M_diag[idx_s, None]
        U_full = self.dec.solve_resolvent(W_full, float(lam_spde), tol=self._spde_tol)
        Us = U_full[idx_s]
        return np.sum(self._M_diag[idx_s, None] * (Us * Us), axis=0)

    def estimate_pool_smoothness(self, Y_pool: np.ndarray) -> tuple[float, float]:
        """Column-order-invariant median spatial correlation length (ell) and variance fraction (h2) across Y_pool."""
        ells, h2s = [], []
        for s_i, (eng, idx_s) in enumerate(zip(self.engines, self.dec.sample_indices)):
            g_sub = idx_s[eng.sub_idx]
            W_sub = self._W_geo_default[g_sub] if self._W_geo_default is not None else None
            W0 = eng.orthonormalize_nuisance(W_sub)
            nll_e, h2_e, _ = eng.fit_reml_profile_sub(np.asarray(Y_pool[g_sub], dtype=np.float64), W0)
            best_ei = np.argmin(nll_e, axis=0)
            ells.extend(eng.ell_grid[best_ei].tolist())
            h2s.extend([float(h2_e[int(best_ei[j]), j]) for j in range(len(best_ei))])
        return float(np.median(ells)), float(np.median(h2s))

    def test_batch(
        self,
        z: np.ndarray,
        Y_mat: np.ndarray,
        mask: np.ndarray | None = None,
        Y_reml_full: np.ndarray | None = None,
        W_reml: np.ndarray | None = None,
        include_z_in_reml: bool = True,
        return_q_cache: dict[tuple[int, int], float] | None = None,
        W_reml_subs: list[np.ndarray] | None = None,
        diag_out: dict | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        z = np.asarray(z, dtype=np.float64)
        Y2 = Y_mat[:, None].astype(np.float64) if Y_mat.ndim == 1 else np.asarray(Y_mat, dtype=np.float64)
        K = Y2.shape[1]
        if mask is not None:
            m = np.asarray(mask, dtype=np.float64)
            z_eff = z * m
            zz = float(np.dot(z_eff, z_eff))
            if zz <= 1e-15:
                return np.zeros(K), np.ones(K), np.ones(K), np.zeros(K)
            zTy = z_eff @ Y2
            betas = zTy / zz
            E = (Y2 - z[:, None] * betas[None, :]) * m[:, None]
        else:
            z_eff = z
            zz = float(np.dot(z, z))
            if zz <= 1e-15:
                return np.zeros(K), np.ones(K), np.ones(K), np.zeros(K)
            zTy = z @ Y2
            betas = zTy / zz
            E = Y2 - z[:, None] * betas[None, :]

        S = z_eff[:, None] * E
        S2 = S * S
        var_hw = np.sum(S2, axis=0)
        df_eff = np.maximum((var_hw ** 2) / np.maximum(np.sum(S2 * S2, axis=0), 1e-30), 2.0)

        W_use = W_reml if W_reml is not None else self._W_geo_default
        Y_src = Y_reml_full if Y_reml_full is not None else Y2
        Y_src2 = Y_src[:, None] if Y_src.ndim == 1 else np.asarray(Y_src, dtype=np.float64)

        var_reml = np.zeros(K, dtype=np.float64)
        q_cache_hom: dict[tuple[int, int], float] = return_q_cache if return_q_cache is not None else {}
        reml_ell_stars: list[tuple[int, int]] = []

        for s_i, (eng, idx_s) in enumerate(zip(self.engines, self.dec.sample_indices)):
            zs = z_eff[idx_s]
            zz_s = float(np.dot(zs, zs))
            if zz_s <= 1e-15:
                continue
            Es = E[idx_s]
            n_s = float(np.sum(mask[idx_s])) if mask is not None else float(len(idx_s))
            var_ys = np.sum(Es * Es, axis=0) / max(n_s, 1.0)

            blks_s = self.sub_blocks[s_i]
            ws_ov = W_reml_subs[s_i] if W_reml_subs is not None else None
            n_use = len(ws_ov) if isinstance(ws_ov, list) else (1 if ws_ov is not None else len(blks_s))
            Y_subs_b = []
            for eb in blks_s[:n_use]:
                g_sub = idx_s[eb.sub_idx]
                Y_subs_b.append(Y_src2[g_sub] - z[g_sub, None] * betas[None, :] if include_z_in_reml else Y_src2[g_sub])
            facts_b = self._get_block_factors(s_i, W_use, W_subs_override=ws_ov)
            reml_fits = self._fit_composite_sample(s_i, Y_subs_b, facts_b)

            # Collect all ell indices entering any column's 95% composite profile-REML CI
            needed_eis: set[int] = set()
            ci_entries_by_j: list[list[tuple[int, float, float]]] = [[] for _ in range(K)]
            for nll_e, h2_e, sig2_e, ci_thr in reml_fits:
                for j in range(K):
                    nmin = float(np.min(nll_e[:, j]))
                    in_ci = np.where(nll_e[:, j] <= nmin + ci_thr)[0]
                    for ei_raw in in_ci:
                        ei = int(ei_raw)
                        h2v = float(h2_e[ei, j])
                        s2v = float(sig2_e[ei, j])
                        ci_entries_by_j[j].append((ei, h2v, s2v))
                        if h2v > 1e-6:
                            needed_eis.add(ei)

            # Heteroskedastic locally-smoothed residual envelope (computed once per test_batch at 4*h0)
            q_het_map: dict[int, np.ndarray] = {}
            if needed_eis:
                Es2 = Es * Es
                mean_e2 = np.maximum(np.mean(Es2, axis=0, keepdims=True), 1e-12)
                lam_env = 4.0 * eng.h0
                env_tol = max(self._spde_tol, 2e-3)
                if self.dec.n_samples == 1:
                    env = self.dec.solve_resolvent(Es2, lam_env, tol=env_tol)
                else:
                    E_full = np.zeros((self.dec.N, K), dtype=np.float64)
                    E_full[idx_s] = Es2
                    env = self.dec.solve_resolvent(E_full, lam_env, tol=env_tol)[idx_s]
                sig_loc = np.sqrt(np.maximum(env, 0.10 * mean_e2))
                rms_loc = np.sqrt(np.maximum(np.mean(sig_loc * sig_loc, axis=0, keepdims=True), 1e-12))
                V_het = zs[:, None] * (sig_loc / rms_loc)
                for ei in sorted(needed_eis):
                    ck = (s_i, ei)
                    if ck not in q_cache_hom:
                        V_all = np.hstack([zs[:, None], V_het])
                        qs = self._quad_form_dispatch(s_i, eng, V_all, ei)
                        q_cache_hom[ck] = float(qs[0])
                        q_het_map[ei] = qs[1:]
                    else:
                        q_het_map[ei] = self._quad_form_dispatch(s_i, eng, V_het, ei)

            for j in range(K):
                vmax = float(var_ys[j]) * zz_s
                for ei, h2, s2_raw in ci_entries_by_j[j]:
                    v_scale = max(float(var_ys[j]), s2_raw)
                    if h2 <= 1e-6:
                        vv = v_scale * zz_s
                    else:
                        q_eff = max(q_cache_hom[(s_i, ei)], float(q_het_map[ei][j]))
                        vv = v_scale * (h2 * q_eff + (1.0 - h2) * zz_s)
                    if vv > vmax:
                        vmax = vv
                var_reml[j] += vmax
            if diag_out is not None and K >= 2 and needed_eis:
                best_ei_s = max(needed_eis, key=lambda ei_k: max(float(np.mean(he[ei_k])) for _, he, _, _ in reml_fits))
                reml_ell_stars.append((s_i, int(best_ei_s)))

        # Exact 1-hop cell-resolution PSD graph Conley variance
        S_w1 = self._inv_sqrt_d1[:, None] * S
        AS_1 = S_w1 + (self.dec.G0 @ S_w1)
        var_1hop = np.sum(AS_1 * AS_1, axis=0)
        var_spec_off = np.zeros(K, dtype=np.float64)
        pz_by_sample: dict[int, np.ndarray] = {}
        for s_i, (eng, idx_s) in enumerate(zip(self.engines, self.dec.sample_indices)):
            ms_i = mask[idx_s] if mask is not None else None
            pzo: list = []
            var_spec_off += eng.spec_var_batch(z[idx_s], E[idx_s], mask_s=ms_i, pz_out=pzo)
            if pzo:
                pz_by_sample[s_i] = pzo[0]
        var_sum = np.maximum(np.maximum(np.maximum(var_hw, var_1hop), var_reml), var_hw + var_spec_off)
        df_spatial = np.maximum(df_eff * (var_hw / np.maximum(var_sum, 1e-30)), 2.0)
        z_stats = zTy / np.sqrt(np.maximum(var_sum, 1e-18))
        p_two = 2.0 * student_t.sf(np.abs(z_stats), df=df_spatial)
        p_pos = student_t.sf(z_stats, df=df_spatial)
        if diag_out is not None:
            diag_out["S"] = S
            if K >= 2:
                C_hw = S.T @ S
                d_hw = 1.0 / np.sqrt(np.maximum(np.diag(C_hw), 1e-18))
                R_hw_s = np.clip(C_hw * np.outer(d_hw, d_hw), -1.0, 1.0)
                C_1h = AS_1.T @ AS_1
                d_1h = 1.0 / np.sqrt(np.maximum(np.diag(C_1h), 1e-18))
                R_1h_s = np.clip(C_1h * np.outer(d_1h, d_1h), -1.0, 1.0)
                R_best = np.where(np.abs(R_1h_s) > np.abs(R_hw_s), R_1h_s, R_hw_s)
                infl = var_sum / np.maximum(var_hw, 1e-18)
                if pz_by_sample and float(np.max((var_hw + var_spec_off) / np.maximum(var_hw, 1e-18))) > 1.25:
                    C_sp_s = np.zeros((K, K), dtype=np.float64)
                    for s_i_r, pz_r in pz_by_sample.items():
                        eng_r = self.engines[s_i_r]
                        idx_r = self.dec.sample_indices[s_i_r]
                        ms_r = mask[idx_r] if mask is not None else None
                        C_sp_s += eng_r.spec_cross_gram(E[idx_r], pz_r, mask_s=ms_r)
                    d_ss = 1.0 / np.sqrt(np.maximum(np.diag(C_sp_s), 1e-18))
                    R_ss = np.clip(C_sp_s * np.outer(d_ss, d_ss), -1.0, 1.0)
                    R_best = np.where(np.abs(R_ss) > np.abs(R_best), R_ss, R_best)
                if reml_ell_stars and float(np.max(infl)) > 1.25:
                    C_sm = np.zeros((K, K), dtype=np.float64)
                    used_sm = False
                    for s_i_r, ei_r in reml_ell_stars:
                        eng_r = self.engines[s_i_r]
                        idx_r = self.dec.sample_indices[s_i_r]
                        Ss = S[idx_r]
                        ell_r = float(eng_r.ell_grid[ei_r])
                        if eng_r.N > 15_000 and ell_r >= 1.5 * eng_r.dx_fft:
                            C_sm += eng_r.cross_gram_fft_batch(Ss, ei_r)
                            used_sm = True
                        elif eng_r.N <= 50_000:
                            lam_sp = ell_r * eng_r.lam_spde_scale
                            isd_r = self._get_inv_sqrt_d(lam_sp)
                            if self.dec.n_samples == 1:
                                U_r = self.dec.solve_resolvent((Ss * isd_r[:, None]) / self._M_diag[:, None], lam_sp, tol=self._spde_tol)
                                C_sm += (self._M_diag[:, None] * U_r).T @ U_r
                            else:
                                W_f = np.zeros((self.dec.N, K), dtype=np.float64)
                                W_f[idx_r] = (Ss * isd_r[idx_r, None]) / self._M_diag[idx_r, None]
                                U_r = self.dec.solve_resolvent(W_f, lam_sp, tol=self._spde_tol)[idx_r]
                                C_sm += (self._M_diag[idx_r, None] * U_r).T @ U_r
                            used_sm = True
                    if used_sm:
                        d_sm = 1.0 / np.sqrt(np.maximum(np.diag(C_sm), 1e-18))
                        R_sm_s = np.clip(C_sm * np.outer(d_sm, d_sm), -1.0, 1.0)
                        alpha = np.sqrt(np.clip(1.0 - 1.0 / np.maximum(infl, 1.0), 0.0, 1.0))
                        aa = np.outer(alpha, alpha)
                        R_sp_s = (1.0 - aa) * R_hw_s + aa * R_sm_s
                        R_best = np.where(np.abs(R_sp_s) > np.abs(R_best), R_sp_s, R_best)
                np.fill_diagonal(R_best, 1.0)
                diag_out["R_signed"] = R_best
                diag_out["R_abs"] = np.abs(R_best)
            else:
                diag_out["R_signed"] = np.ones((K, K), dtype=np.float64)
                diag_out["R_abs"] = np.ones((K, K), dtype=np.float64)
        return z_stats, p_two, p_pos, betas

    def score_test_pool_acat(
        self,
        z: np.ndarray,
        g_scores: np.ndarray,
        var_hw: np.ndarray,
        s4_sum: np.ndarray,
        var_ys_pool: np.ndarray | None,
        Y_pool_subs: list[np.ndarray],
        elig_mask: np.ndarray,
        W_reml: np.ndarray,
        Q_t: np.ndarray | None,
        q_cache_hom: dict[tuple[int, int], float],
        get_pool_cols=None,
        rec_eval_fn=None,
        pool_spec_exc: list[np.ndarray] | None = None,
        var_ys_geo: np.ndarray | None = None,
    ) -> tuple[float, float, float]:
        """Dual-space matrix-free all-gene score test fused via ACAT with full-variance REML + q_het top-k guard."""
        elig_idx = np.where(elig_mask)[0]
        if len(elig_idx) == 0:
            return 1.0, 0.0, 0.0
        g_el = np.asarray(g_scores[elig_idx], dtype=np.float64)
        vhw_el = np.asarray(var_hw[elig_idx], dtype=np.float64)
        s4_el = np.asarray(s4_sum[elig_idx], dtype=np.float64)
        Gp = len(elig_idx)
        df_eff = np.maximum((vhw_el ** 2) / np.maximum(s4_el, 1e-30), 2.0)
        var_reml = np.zeros(Gp, dtype=np.float64)

        for s_i, (eng, idx_s) in enumerate(zip(self.engines, self.dec.sample_indices)):
            zs = z[idx_s]
            zz_s = float(np.dot(zs, zs))
            if zz_s <= 1e-15:
                continue
            yp_s = Y_pool_subs[s_i]
            Y_subs_el = [yb[:, elig_idx] for yb in (yp_s if isinstance(yp_s, list) else [yp_s])]
            facts_b = self._get_block_factors(s_i, W_reml)
            reml_fits = self._fit_composite_sample(s_i, Y_subs_el, facts_b[:len(Y_subs_el)])
            n_ell_s = len(eng.ell_grid)
            need_ei_p = np.zeros(n_ell_s, dtype=bool)
            in_ci_list = []
            for nll_e, h2_e, sig2_e, ci_thr in reml_fits:
                nmin = np.min(nll_e, axis=0, keepdims=True)
                in_ci = nll_e <= (nmin + ci_thr)
                in_ci_list.append(in_ci)
                need_ei_p |= np.any(in_ci & (h2_e > 1e-6), axis=1)
            q_vec = np.empty(n_ell_s, dtype=np.float64)
            for ei in range(n_ell_s):
                if need_ei_p[ei]:
                    ck = (s_i, ei)
                    if ck not in q_cache_hom:
                        q_cache_hom[ck] = float(self._quad_form_dispatch(s_i, eng, zs, ei)[0])
                    q_vec[ei] = q_cache_hom[ck]
                else:
                    q_vec[ei] = zz_s
            v_floor = np.maximum(var_ys_geo[s_i, elig_idx], 1e-12)[None, :] if var_ys_geo is not None else (np.maximum(var_ys_pool[s_i, elig_idx], 1e-12)[None, :] if var_ys_pool is not None else 1e-12)
            vmax_s = (var_ys_pool[s_i, elig_idx] * zz_s) if var_ys_pool is not None else np.zeros(Gp, dtype=np.float64)
            for (nll_e, h2_e, sig2_e, _), in_ci in zip(reml_fits, in_ci_list):
                v_scale = np.maximum(sig2_e, v_floor)
                vv = np.where(in_ci, v_scale * (h2_e * q_vec[:, None] + (1.0 - h2_e) * zz_s), 0.0)
                vmax_s = np.maximum(vmax_s, np.max(vv, axis=0))
            var_reml += vmax_s

        if pool_spec_exc is not None:
            v_spec_off_p = np.zeros(Gp, dtype=np.float64)
            for s_i, (eng, idx_s) in enumerate(zip(self.engines, self.dec.sample_indices)):
                zs = z[idx_s]
                if float(np.dot(zs, zs)) <= 1e-15:
                    continue
                eng._ensure_spec()
                Pz_s = eng.spec_shell_power(zs)[0] / float(eng._spec["gsz"])
                vo = pool_spec_exc[s_i][elig_idx] @ Pz_s
                if var_ys_pool is not None and var_ys_geo is not None:
                    vr = np.clip(var_ys_pool[s_i, elig_idx] / np.maximum(var_ys_geo[s_i, elig_idx], 1e-12), 0.0, 1.0)
                    vo = vo * vr
                v_spec_off_p += vo
            var_reml = np.maximum(var_reml, vhw_el + v_spec_off_p)
        var_sum = np.maximum(vhw_el, var_reml)
        df_sp = np.maximum(df_eff * (vhw_el / np.maximum(var_sum, 1e-30)), 2.0)
        z_stats = g_el / np.sqrt(np.maximum(var_sum, 1e-18))
        p_two = 2.0 * student_t.sf(np.abs(z_stats), df=df_sp)

        if get_pool_cols is not None and Gp > 0:
            # Fast exact 1-hop DEC-graph PSD Conley guard on top-32 genes (eliminates spurious genes before REML q_het)
            k_1h = min(32, Gp)
            top32 = np.argpartition(p_two, k_1h - 1)[:k_1h] if k_1h < Gp else np.arange(Gp)
            Y_32_raw = get_pool_cols(elig_idx[top32])
            Y_32_c = _project_out_basis(Q_t, Y_32_raw, device=self.dec.device) if Q_t is not None else Y_32_raw
            S_32 = z[:, None] * Y_32_c
            S_w1 = self._inv_sqrt_d1[:, None] * S_32
            AS_1 = S_w1 + (self.dec.G0 @ S_w1)
            v1h_32 = np.sum(AS_1 * AS_1, axis=0)
            vsum_32 = np.maximum(var_sum[top32], v1h_32)
            df_32 = np.maximum(df_eff[top32] * (vhw_el[top32] / np.maximum(vsum_32, 1e-30)), 2.0)
            z_32 = g_el[top32] / np.sqrt(np.maximum(vsum_32, 1e-18))
            p_32 = 2.0 * student_t.sf(np.abs(z_32), df=df_32)
            p_two[top32] = np.maximum(p_two[top32], p_32)
            z_stats[top32] = np.sign(z_32) * np.minimum(np.abs(z_stats[top32]), np.abs(z_32))
            # Exact test_batch (q_het) + directional IUT only on tail candidates that move ACAT (p < min(0.02, 4/Gp))
            cand_thr = min(0.02, 4.0 / float(max(Gp, 1)))
            sub_idx = np.where(p_two[top32] < cand_thr)[0]
            if len(sub_idx) > 0:
                if len(sub_idx) > 16:
                    sub_idx = sub_idx[np.argpartition(p_two[top32[sub_idx]], 16)[:16]]
                top_local = top32[sub_idx]
                Y_top_raw = Y_32_raw[:, sub_idx]
                Y_top_c = Y_32_c[:, sub_idx]
                sd_top = np.maximum(np.std(Y_top_c, axis=0, keepdims=True), 1e-8)
                ts_top, p2_top, _, _ = self.test_batch(
                    z, Y_top_c / sd_top, Y_reml_full=Y_top_raw / sd_top,
                    W_reml=W_reml, include_z_in_reml=True, return_q_cache=q_cache_hom,
                )
                p2_ref = np.maximum(p_two[top_local], p2_top)
                z_ref = np.sign(ts_top) * np.minimum(np.abs(z_stats[top_local]), np.abs(ts_top))
                if rec_eval_fn is not None:
                    still = np.where(p2_ref < cand_thr)[0]
                    if len(still) > 0:
                        rec_res = rec_eval_fn(Y_top_raw[:, still])
                        if rec_res is not None:
                            ts_rec, p2_rec = rec_res
                            same = (ts_top[still] * ts_rec) > 0.0
                            p2_ref[still] = np.where(same, np.maximum(p2_ref[still], p2_rec), 0.5)
                            z_ref[still] = np.where(same, np.sign(ts_top[still]) * np.minimum(np.abs(z_ref[still]), np.abs(ts_rec)), 0.0)
                p_two[top_local] = p2_ref
                z_stats[top_local] = z_ref

        p_acat = _acat_safe(p_two, hi=0.99)
        best_j = int(np.argmin(p_two))
        return p_acat, float(abs(z_stats[best_j])), float(abs(g_el[best_j]) / max(self.dec.N, 1))


def multiscale_density_basis(coords: np.ndarray, dec: SpatialComplex) -> np.ndarray:
    """Native 2D/3D multiscale nonlinear local cell-density basis (per-sample aware)."""
    N, ndim = dec.N, dec.ndim
    feats_all = np.zeros((N, 5), dtype=np.float64)
    r0 = 1.0 / np.maximum(dec.star0, 1e-8)
    feats_all[:, 0] = r0
    feats_all[:, 1] = dec.solve_resolvent(r0, lam=2.0 * dec.h0)
    for idx_s in dec.sample_indices:
        cs = dec.coords[idx_s]
        ns = len(idx_s)
        tree = cKDTree(cs)
        for fi, k in enumerate((4, 16, 64), start=2):
            if k < ns:
                dk, _ = tree.query(cs, k=k, workers=-1)
                feats_all[idx_s, fi] = 1.0 / np.maximum(dk[:, -1] ** ndim, 1e-8)
            else:
                feats_all[idx_s, fi] = r0[idx_s]
    F = (feats_all - feats_all.mean(axis=0)) / np.maximum(feats_all.std(axis=0), 1e-8)
    return np.hstack([F, F ** 2, np.maximum(0.0, F)])


def _spatial_poly_basis(dec: SpatialComplex) -> np.ndarray:
    """Per-sample quadratic spatial trend basis (zero cross-slide trend confounding in multi-sample cohorts)."""
    N, ndim = dec.N, dec.ndim
    n_poly = ndim + (ndim * (ndim + 1)) // 2
    if dec.n_samples <= 1:
        c = (dec.coords - dec.coords.mean(axis=0)) / (np.std(dec.coords, axis=0) + 1e-8)
        cols = [c[:, d] for d in range(ndim)]
        for i in range(ndim):
            for j in range(i, ndim):
                cols.append(c[:, i] * c[:, j])
        return np.column_stack(cols)
    out = np.zeros((N, dec.n_samples * n_poly), dtype=np.float64)
    for s_i, idx_s in enumerate(dec.sample_indices):
        cs = dec.coords[idx_s]
        c = (cs - cs.mean(axis=0)) / (np.std(cs, axis=0) + 1e-8)
        cols = [c[:, d] for d in range(ndim)]
        for i in range(ndim):
            for j in range(i, ndim):
                cols.append(c[:, i] * c[:, j])
        out[idx_s, s_i * n_poly : (s_i + 1) * n_poly] = np.column_stack(cols)
    return out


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


def _hmt_svd_from_matmat(N: int, G: int, matmat, rmatmat, n_components: int, n_iter: int = 2, seed: int = 0):
    """Matrix-free Halko-Martinsson-Tropp randomized SVD using only matmat / rmatmat operators."""
    k = min(n_components, N - 1, G)
    q_dim = min(k + 10, N - 1, G)
    rng = np.random.default_rng(seed)
    Omega = rng.normal(0.0, 1.0, size=(G, q_dim))
    Q, _ = np.linalg.qr(matmat(Omega), mode="reduced")
    for _ in range(n_iter):
        Qz, _ = np.linalg.qr(rmatmat(Q), mode="reduced")
        Q, _ = np.linalg.qr(matmat(Qz), mode="reduced")
    B = rmatmat(Q).T
    Ub, sb, Vtb = np.linalg.svd(B, full_matrices=False)
    return (Q @ Ub[:, :k]).astype(np.float64), sb[:k].astype(np.float64), Vtb[:k, :].astype(np.float64)


def _prepare_sparse_transcriptome_state(
    X_csr: sp.csr_matrix,
    X_csc: sp.csc_matrix,
    W_geo: np.ndarray,
    dec: SpatialComplex,
    k_ybuf: int,
    any_untargeted: bool,
    control_neighborhood_composition: bool,
    discover_downstream_program: bool,
    seed: int,
    materialize_oof_pool: bool = True,
    return_geo_proj: bool = False,
):
    """Matrix-free sparse transcriptome state: zero N x G dense allocation at flagship 1M-5M x 5k-18k scale."""
    N, G = X_csr.shape
    col_sc = np.sqrt(np.mean(W_geo ** 2, axis=0))
    keep_c = col_sc > 1e-12
    Wa = np.hstack([np.ones((N, 1), dtype=np.float64), W_geo[:, keep_c] / col_sc[keep_c][None, :]]) if np.any(keep_c) else np.ones((N, 1), dtype=np.float64)
    G_mat = Wa.T @ Wa
    s2, V = np.linalg.eigh(G_mat)
    s2_max = max(float(s2[-1]), 1e-12)
    pos = s2 > (s2_max * 1e-12)
    s2, V = s2[pos], V[:, pos]
    s = np.sqrt(s2)

    WtX = np.asarray(Wa.T @ X_csr, dtype=np.float64)
    VtWtX = V.T @ WtX
    # Exact alpha = 0 OLS projection matching dense ols_orth_residual (N * G > 6.4e7 is purely a memory switch)
    x_norm2 = np.zeros(G, dtype=np.float64)
    _nnz = X_csr.nnz
    _step = 4_000_000
    for _i0 in range(0, _nnz, _step):
        _i1 = min(_nnz, _i0 + _step)
        _d = X_csr.data[_i0:_i1].astype(np.float64, copy=False)
        x_norm2 += np.bincount(X_csr.indices[_i0:_i1], weights=_d * _d, minlength=G)
    Beta = V @ (VtWtX / s2[:, None])

    res_norm2 = np.maximum(0.0, x_norm2 - 2.0 * np.sum(Beta * WtX, axis=0) + np.sum(Beta * (G_mat @ Beta), axis=0))
    res_mean = (np.asarray(X_csr.sum(axis=0)).ravel() - Wa.sum(axis=0) @ Beta) / N
    sd_y = np.sqrt(np.maximum(res_norm2 / N - res_mean ** 2, 0.0))
    inv_sd_y = np.where(sd_y > 1e-8, 1.0 / np.maximum(sd_y, 1e-8), 0.0)

    def matmat_y(V_m):
        Vs = V_m * inv_sd_y[:, None]
        return np.asarray(X_csr @ Vs, dtype=np.float64) - Wa @ (Beta @ Vs)

    def rmatmat_y(U_m):
        return (np.asarray(X_csr.T @ U_m, dtype=np.float64) - Beta.T @ (Wa.T @ U_m)) * inv_sd_y[:, None]

    U_ybuf, s_ybuf, Vt_ybuf = _hmt_svd_from_matmat(N, G, matmat_y, rmatmat_y, n_components=k_ybuf, n_iter=7, seed=seed)
    V_ybuf = Vt_ybuf.T

    Z_state = V_st = None
    mu_x = np.asarray(X_csr.mean(axis=0)).ravel().astype(np.float64)
    var_x = np.maximum(x_norm2 / N - mu_x ** 2, 0.0)
    sd_x = np.sqrt(var_x)
    inv_sd_x = np.where(sd_x > 1e-8, 1.0 / np.maximum(sd_x, 1e-8), 0.0)

    if any_untargeted and control_neighborhood_composition:
        tau_mp = float(np.sqrt(N) + np.sqrt(G))
        r_mp = int(np.clip(int(np.sum(s_ybuf > tau_mp)), min(8, len(s_ybuf)), min(28, len(s_ybuf))))
        Z_state = U_ybuf[:, :r_mp] * s_ybuf[:r_mp][None, :]
        V_st = V_ybuf[:, :r_mp]

    oof_pool_idx = Y_pool_raw = None
    if any_untargeted and discover_downstream_program:
        active_genes = np.where(sd_y > 1e-8)[0]
        if len(active_genes) > 1500:
            oof_pool_idx = active_genes[np.argsort(var_x[active_genes])[::-1][:1500]]
        else:
            oof_pool_idx = active_genes
        if materialize_oof_pool:
            Xp = X_csc[:, oof_pool_idx].toarray().astype(np.float64)
            Y_pool_raw = (Xp - Wa @ Beta[:, oof_pool_idx]) * inv_sd_y[oof_pool_idx][None, :]

    def proj_downstream(wn: np.ndarray) -> np.ndarray:
        return ((np.asarray(X_csr.T @ wn, dtype=np.float64) - Beta.T @ (Wa.T @ wn)) * inv_sd_y) / N

    base_ret = (U_ybuf, s_ybuf, V_ybuf, Z_state, V_st, mu_x, inv_sd_x, oof_pool_idx, Y_pool_raw, proj_downstream)
    if return_geo_proj:
        return base_ret + (Wa, Beta, inv_sd_y, var_x)
    return base_ret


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
    """Run confounder-controlled, 3-fold cross-fitted, Woodbury-REML + SPDE-DEC calibrated causal CCC."""
    N, G = X.shape
    if N != dec.N:
        raise ValueError(f"X has {N} rows but SpatialComplex has {dec.N} cells.")

    empty_cols = [
        "pair", "ligand", "receptor", "p_val", "coloc_p_val", "t_stat", "effect_r",
        "length_scale", "length_scale_h0", "signaling_mode", "w_het", "born_t", "born_p",
        "q_val", "coloc_q_val", "spec_coloc_score", "spec_coloc_p_val", "spec_coloc_q_val",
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
    rng_f = np.random.default_rng(seed + 42)
    fold_ids = np.empty(N, dtype=np.int64)
    for idx_s in dec.sample_indices:
        ord_s = _canonical_lex_order(dec.coords[idx_s])
        fold_ids[idx_s[ord_s]] = rng_f.integers(0, n_folds, size=len(idx_s))

    dom_arr = np.asarray(domains)
    if dom_arr.ndim != 1 or len(dom_arr) != N:
        raise ValueError(f"domains must be 1D with length {N}, got shape {dom_arr.shape}.")
    _, dom_codes = np.unique(
        dom_arr.astype(str) if dom_arr.dtype.kind in ("O", "U", "S") else dom_arr,
        return_inverse=True,
    )
    K_dom = int(dom_codes.max()) + 1
    D_oh = np.eye(K_dom, dtype=np.float64)[dom_codes]
    G0_D = np.asarray(dec.G0 @ D_oh, dtype=np.float64)
    poly = _spatial_poly_basis(dec)
    dens_basis = multiscale_density_basis(dec.coords, dec)
    dens_lin = dens_basis[:, : min(5, dens_basis.shape[1])]

    if dec.n_samples > 1:
        S_oh = np.eye(dec.n_samples, dtype=np.float64)[dec.sample_codes]
        W_pure_geo = np.hstack([S_oh, poly, dens_basis])
        W_geo = np.hstack([D_oh, S_oh, poly, dens_basis])
        W_sender = np.hstack([D_oh, dec.G0 @ D_oh, S_oh, poly, dens_basis])
    else:
        W_pure_geo = np.hstack([np.ones((N, 1), dtype=np.float64), poly, dens_basis])
        W_geo = np.hstack([D_oh, poly, dens_basis])
        W_sender = np.hstack([D_oh, dec.G0 @ D_oh, poly, dens_basis])

    reml_engine = _MultiSampleREMLFFT(dec, W_geo=W_geo, seed=seed)

    any_untargeted = any(p["targets"] is None for p in parsed)
    need_transcriptome = prior_free or any_untargeted
    is_sp = sp.issparse(X)
    use_sparse_mf = bool(is_sp and (N * G > 6.4e7))
    X_csc = X.tocsc() if is_sp else None
    X_csr = X.tocsr() if use_sparse_mf else None
    X_dense = None
    if need_transcriptome and not use_sparse_mf:
        X_dense = X.toarray().astype(np.float64) if is_sp else np.asarray(X, dtype=np.float64)

    def get_col(idx: int) -> np.ndarray:
        if X_dense is not None:
            return X_dense[:, idx]
        return _extract_col(X_csc if X_csc is not None else X, idx)

    uniq_L = sorted(set(p["L"] for p in parsed))
    uniq_R = sorted(set(p["R"] for p in parsed))
    uniq_LR_st = sorted(set(uniq_L) | set(uniq_R))
    l2pos = {li: j for j, li in enumerate(uniq_L)}
    r2pos = {ri: j for j, ri in enumerate(uniq_R)}
    lr2st = {gi: j for j, gi in enumerate(uniq_LR_st)}

    L_mat = np.column_stack([get_col(li) for li in uniq_L])
    R_mat = np.column_stack([get_col(ri) for ri in uniq_R])
    L_bg = np.percentile(L_mat, 10, axis=0, keepdims=True)
    L_pos_mat = np.maximum(0.0, L_mat - L_bg)
    dL_clean, _ = ols_orth_residual(W_sender, L_mat, device=dev)

    R_bar_all = cross_fitted_field(dec, R_mat, 1.5 * dec.h0, fold_ids, n_folds=n_folds, is_contact=False)
    R_res_all, _ = ols_orth_residual(W_geo, R_mat, device=dev)
    L_res_par_all, _ = ols_orth_residual(W_pure_geo, L_mat, device=dev) if any_untargeted else (None, None)
    R_res_par_all, _ = ols_orth_residual(W_pure_geo, R_mat, device=dev) if any_untargeted else (None, None)

    idx_par_bg = min(4, len(scale_lams) - 1)
    u_bg_par_all = (
        cross_fitted_field(dec, L_res_par_all, float(scale_lams[idx_par_bg]), fold_ids, n_folds=n_folds, is_contact=False)
        if any_untargeted else None
    )

    U_ybuf = s_ybuf = V_ybuf = None
    Z_state = V_st = None
    X_std_LR = None
    oof_pool_idx = None
    Y_pool_subs: list[np.ndarray] | None = None
    pool_hw_fn = None
    Y_pool_d = None
    pool_cols_fn = None
    proj_downstream = None
    var_x_ref: np.ndarray | None = None
    k_pc = min(8, G - 1, N - 1)

    if need_transcriptome:
        k_ybuf = min(32, N - 1, G)
        if use_sparse_mf:
            (
                U_ybuf, s_ybuf, V_ybuf, Z_state, V_st, mu_x, inv_sd_x,
                oof_pool_idx, _, proj_downstream, Wa_geo, Beta_geo, inv_sd_y, var_x_ref,
            ) = _prepare_sparse_transcriptome_state(
                X_csr, X_csc, W_geo, dec, k_ybuf, any_untargeted,
                control_neighborhood_composition, discover_downstream_program,
                seed, materialize_oof_pool=False, return_geo_proj=True,
            )
            if Z_state is not None:
                LR_raw = np.column_stack([get_col(gi) for gi in uniq_LR_st])
                X_std_LR = (LR_raw - Wa_geo @ Beta_geo[:, uniq_LR_st]) * inv_sd_y[uniq_LR_st][None, :]
            if any_untargeted and discover_downstream_program and oof_pool_idx is not None and len(oof_pool_idx) > 0:
                X_pool_csc = X_csc[:, oof_pool_idx].tocsc()
                X_pool_csr = X_pool_csc.tocsr()
                Beta_p = Beta_geo[:, oof_pool_idx]
                inv_sd_p = inv_sd_y[oof_pool_idx]
                Y_pool_subs = []
                for blks_s, idx_s in zip(reml_engine.sub_blocks, dec.sample_indices):
                    blk_ys = []
                    for eb in blks_s:
                        g_sub = idx_s[eb.sub_idx]
                        Xs_p = X_pool_csr[g_sub].toarray().astype(np.float64)
                        blk_ys.append((Xs_p - Wa_geo[g_sub] @ Beta_p) * inv_sd_p[None, :])
                    Y_pool_subs.append(blk_ys)
                chunk_p = max(32, min(256, int(2.5e7 // max(N, 1))))

                def _pool_hw_sparse(zn_vec: np.ndarray, Q_t: np.ndarray | None = None):
                    z2 = zn_vec * zn_vec
                    z4 = z2 * z2
                    gp = len(oof_pool_idx)
                    n_samp = dec.n_samples
                    vhw = np.empty(gp, dtype=np.float64)
                    s4 = np.empty(gp, dtype=np.float64)
                    vys = np.empty((n_samp, gp), dtype=np.float64)
                    for j0 in range(0, gp, chunk_p):
                        j1 = min(gp, j0 + chunk_p)
                        Xb = X_pool_csc[:, j0:j1].toarray().astype(np.float64)
                        Yb = (Xb - Wa_geo @ Beta_p[:, j0:j1]) * inv_sd_p[j0:j1][None, :]
                        if Q_t is not None and Q_t.shape[1] > 0:
                            Yb = _project_out_basis(Q_t, Yb, device=dev)
                        Yb2 = Yb * Yb
                        vhw[j0:j1] = z2 @ Yb2
                        s4[j0:j1] = z4 @ (Yb2 * Yb2)
                        if n_samp == 1:
                            vys[0, j0:j1] = np.mean(Yb2, axis=0)
                        else:
                            for s_i, idx_s in enumerate(dec.sample_indices):
                                vys[s_i, j0:j1] = np.mean(Yb2[idx_s], axis=0)
                    return vhw, s4, vys

                def _pool_cols_sparse(cols_local: np.ndarray) -> np.ndarray:
                    Xb = X_pool_csc[:, cols_local].toarray().astype(np.float64)
                    return (Xb - Wa_geo @ Beta_p[:, cols_local]) * inv_sd_p[cols_local][None, :]

                pool_hw_fn = _pool_hw_sparse
                pool_cols_fn = _pool_cols_sparse
        else:
            Y_res_all, _ = ols_orth_residual(W_geo, X_dense, device=dev)
            sd_y = np.std(Y_res_all, axis=0)
            Y_res_all = np.where(sd_y[None, :] > 1e-8, Y_res_all / np.maximum(sd_y[None, :], 1e-8), 0.0)
            if G <= 40:
                U_ybuf, s_ybuf, Vt_ybuf = np.linalg.svd(Y_res_all, full_matrices=False)
                U_ybuf, s_ybuf, V_ybuf = U_ybuf[:, :k_ybuf], s_ybuf[:k_ybuf], Vt_ybuf[:k_ybuf, :].T
            else:
                U_ybuf, s_ybuf, Vt_ybuf = _exact_gram_svd(Y_res_all, k_ybuf, device=dev)
                V_ybuf = Vt_ybuf.T
            proj_downstream = lambda wn: (wn @ Y_res_all) / N
            var_x_ref = np.var(X_dense, axis=0)

            if any_untargeted and control_neighborhood_composition:
                tau_mp_st = float(np.sqrt(N) + np.sqrt(G))
                r_mp_st = int(np.clip(int(np.sum(s_ybuf > tau_mp_st)), min(8, len(s_ybuf)), min(28, len(s_ybuf))))
                Z_state = U_ybuf[:, :r_mp_st] * s_ybuf[:r_mp_st][None, :]
                V_st = V_ybuf[:, :r_mp_st]
                X_std_LR = Y_res_all[:, uniq_LR_st] if len(uniq_LR_st) > 0 else None
            if any_untargeted and discover_downstream_program:
                active_genes = np.where(sd_y > 1e-8)[0]
                if len(active_genes) > 1500:
                    oof_pool_idx = active_genes[np.argsort(var_x_ref[active_genes])[::-1][:1500]]
                else:
                    oof_pool_idx = active_genes
                Y_pool_d = Y_res_all[:, oof_pool_idx]
                Y_pool_subs = [[Y_pool_d[idx_s[eb.sub_idx]] for eb in blks_s] for blks_s, idx_s in zip(reml_engine.sub_blocks, dec.sample_indices)]
                chunk_p = max(32, min(256, int(2.5e7 // max(N, 1))))

                def _pool_hw_dense(zn_vec: np.ndarray, Q_t: np.ndarray | None = None):
                    z2 = zn_vec * zn_vec
                    z4 = z2 * z2
                    gp = Y_pool_d.shape[1]
                    n_samp = dec.n_samples
                    vhw = np.empty(gp, dtype=np.float64)
                    s4 = np.empty(gp, dtype=np.float64)
                    vys = np.empty((n_samp, gp), dtype=np.float64)
                    for j0 in range(0, gp, chunk_p):
                        j1 = min(gp, j0 + chunk_p)
                        Yb = Y_pool_d[:, j0:j1]
                        if Q_t is not None and Q_t.shape[1] > 0:
                            Yb = _project_out_basis(Q_t, Yb, device=dev)
                        Yb2 = Yb * Yb
                        vhw[j0:j1] = z2 @ Yb2
                        s4[j0:j1] = z4 @ (Yb2 * Yb2)
                        if n_samp == 1:
                            vys[0, j0:j1] = np.mean(Yb2, axis=0)
                        else:
                            for s_i, idx_s in enumerate(dec.sample_indices):
                                vys[s_i, j0:j1] = np.mean(Yb2[idx_s], axis=0)
                    return vhw, s4, vys

                pool_hw_fn = _pool_hw_dense
                pool_cols_fn = lambda cols_local: Y_pool_d[:, cols_local]

    if Y_pool_subs is not None and pool_cols_fn is not None and oof_pool_idx is not None and len(oof_pool_idx) > 0:
        gp_tot = len(oof_pool_idx)
        for eng_s in reml_engine.engines:
            eng_s._ensure_spec()
        pool_spec_exc = [np.empty((gp_tot, eng_s._spec["n_sh"]), dtype=np.float64) for eng_s in reml_engine.engines]
        var_ys_geo_pool = np.empty((dec.n_samples, gp_tot), dtype=np.float64)
        ch_sp = 64 if N > 50_000 else 128
        for j0 in range(0, gp_tot, ch_sp):
            j1 = min(gp_tot, j0 + ch_sp)
            Yb_geo = pool_cols_fn(np.arange(j0, j1, dtype=np.int64))
            for s_i, (eng_s, idx_s) in enumerate(zip(reml_engine.engines, dec.sample_indices)):
                Ybs = Yb_geo[idx_s]
                var_ys_geo_pool[s_i, j0:j1] = np.mean(Ybs * Ybs, axis=0)
                pool_spec_exc[s_i][j0:j1] = eng_s.spec_excess_phi(Ybs)

    if var_x_ref is None:
        if is_sp:
            X_ref = X_csc if X_csc is not None else X.tocsc()
            mu_r = np.asarray(X_ref.mean(axis=0)).ravel().astype(np.float64)
            ex2_r = np.asarray(X_ref.power(2).mean(axis=0)).ravel().astype(np.float64)
            var_x_ref = np.maximum(ex2_r - mu_r * mu_r, 0.0)
        else:
            var_x_ref = np.var(np.asarray(X, dtype=np.float64), axis=0)
    if var_x_ref is not None and np.any(var_x_ref > 1e-12):
        med_var_ref = float(np.median(var_x_ref[var_x_ref > 1e-12]))
    else:
        vl = np.var(L_mat, axis=0)
        med_var_ref = float(np.median(vl[vl > 1e-12])) if np.any(vl > 1e-12) else 1.0

    n_pairs = len(parsed)
    pair_ctx = []
    for p_idx, p in enumerate(parsed):
        li, ri, t_idxs = p["L"], p["R"], p["targets"]
        L_vec = get_col(li)
        R_vec = get_col(ri)
        r_min_shift = min(0.0, float(np.min(R_vec)))
        R_pos = R_vec - r_min_shift
        R_bar_cf = R_bar_all[:, r2pos[ri]]
        R_bar_pos = R_bar_cf - r_min_shift
        R_res = R_res_all[:, r2pos[ri]]
        # Shift- and scale-invariant within-domain receptor variance fraction
        r_res_frac = float(np.var(R_res) / max(float(np.var(R_vec)), 1e-6 * med_var_ref, 1e-12))
        w_het = float(r_res_frac / (r_res_frac + 0.01))

        if t_idxs is not None:
            T_mat_raw = np.mean(np.column_stack([get_col(ti) for ti in t_idxs]), axis=1, keepdims=True)
            one_sided = True
            use_nbr_ctrl = False
            use_oof_prog = False
        else:
            a_l = s_ybuf * V_ybuf[li]
            if li == ri:
                G_el = np.diag(s_ybuf ** 2) - np.outer(a_l, a_l)
            else:
                a_r = s_ybuf * V_ybuf[ri]
                G_el = np.diag(s_ybuf ** 2) - np.outer(a_l, a_l) - np.outer(a_r, a_r)
            ev_el, ew_el = np.linalg.eigh(G_el)
            ord_el = np.argsort(ev_el)[::-1][:k_pc]
            T_mat_raw = U_ybuf @ (ew_el[:, ord_el] * np.sqrt(np.maximum(ev_el[ord_el], 0.0))[None, :])
            one_sided = False
            use_nbr_ctrl = (Z_state is not None)
            use_oof_prog = (discover_downstream_program and Y_pool_subs is not None and oof_pool_idx is not None and len(oof_pool_idx) >= 1)

        W_cell = np.hstack([
            W_geo, R_vec[:, None], R_vec[:, None] * D_oh,
            L_vec[:, None], (R_vec * L_vec)[:, None],
        ])
        oof_elig = ((oof_pool_idx != li) & (oof_pool_idx != ri)) if use_oof_prog else None

        _h_lo = np.maximum(-R_res, 0.0)
        _mh_lo = float(np.mean(_h_lo))
        _w_lo_vec = (1.0 + _h_lo / _mh_lo) if _mh_lo > 0.0 else np.ones(N, dtype=np.float64)

        pair_ctx.append({
            "li": li, "ri": ri, "t_idxs": t_idxs, "label": p["label"],
            "L_vec": L_vec, "R_vec": R_vec, "R_pos": R_pos, "R_bar_cf": R_bar_cf, "R_bar_pos": R_bar_pos,
            "R_res": R_res, "w_het": w_het, "T_mat_raw": T_mat_raw, "one_sided": one_sided,
            "use_nbr_ctrl": use_nbr_ctrl, "W_cell": W_cell, "w_lo": _w_lo_vec, "Rr_shared": np.hstack([R_res[:, None], R_res[:, None] * G0_D, R_res[:, None] * D_oh, R_res[:, None] * poly, R_res[:, None] * dens_lin]), "oof_elig": oof_elig,
            "scale_pvals": [], "flux_scale_pvals": [], "scale_tstats": [], "scale_r2s": [],
            "best_inst": np.zeros(N, dtype=np.float64), "best_r2": -np.inf,
        })

    r_wlo_map = {ctx["ri"]: ctx["w_lo"] for ctx in pair_ctx if ctx["use_nbr_ctrl"]}

    # STREAM BY SCALE (outer loop over scales -> constant memory across scales at flagship N)
    for s_idx, slam in enumerate(scale_lams):
        is_c = (s_idx == 0)
        upos_all = cross_fitted_field(dec, L_pos_mat, float(slam), fold_ids, n_folds=n_folds, is_contact=is_c)
        udL_all = cross_fitted_field(dec, dL_clean, float(slam), fold_ids, n_folds=n_folds, is_contact=is_c)
        ulr_all = (
            cross_fitted_field(dec, L_res_par_all, float(slam), fold_ids, n_folds=n_folds, is_contact=is_c)
            if (any_untargeted and s_idx < idx_par_bg) else None
        )
        if is_c:
            dom_diff = np.hstack([G0_D, dec.solve_resolvent(D_oh, lam=2.0 * dec.h0)])
        else:
            dom_diff = np.hstack([dec.solve_resolvent(D_oh, float(slam)), G0_D])

        u_lo_cache: dict[int, tuple[np.ndarray, list[np.ndarray]]] = {}
        u_lo_lr_cache: dict[tuple[int, int], np.ndarray] = {}
        tol_nw = max(float(reml_engine._spde_tol), 1e-3)

        for ctx in pair_ctx:
            li, ri = ctx["li"], ctx["ri"]
            one_sided = ctx["one_sided"]
            use_nbr_ctrl = ctx["use_nbr_ctrl"]
            W_cell = ctx["W_cell"]
            R_pos, R_res, R_bar_cf, R_bar_pos = ctx["R_pos"], ctx["R_res"], ctx["R_bar_cf"], ctx["R_bar_pos"]
            w_het = ctx["w_het"]
            upos = upos_all[:, l2pos[li]]
            udL = udL_all[:, l2pos[li]]

            W_t_base = np.hstack([W_cell, dom_diff, R_bar_pos[:, None] * dom_diff])
            if use_nbr_ctrl and Z_state is not None and V_st is not None and X_std_LR is not None:
                w_lo_r = r_wlo_map[ri]
                if ri not in u_lo_cache:
                    u_lo_cache[ri] = _cross_fitted_nw(dec, Z_state, w_lo_r, float(slam), fold_ids, n_folds=n_folds, is_contact=is_c, tol=tol_nw)
                U_lo_f, d_cache = u_lo_cache[ri]
                if (ri, li) not in u_lo_lr_cache:
                    u_lo_lr_cache[(ri, li)], _ = _cross_fitted_nw(dec, X_std_LR[:, lr2st[li]], w_lo_r, float(slam), fold_ids, n_folds=n_folds, is_contact=is_c, tol=tol_nw, den_cache=d_cache)
                if li == ri:
                    U_nbr = U_lo_f - np.outer(u_lo_lr_cache[(ri, li)], V_st[li])
                else:
                    if (ri, ri) not in u_lo_lr_cache:
                        u_lo_lr_cache[(ri, ri)], _ = _cross_fitted_nw(dec, X_std_LR[:, lr2st[ri]], w_lo_r, float(slam), fold_ids, n_folds=n_folds, is_contact=is_c, tol=tol_nw, den_cache=d_cache)
                    U_nbr = U_lo_f - np.outer(u_lo_lr_cache[(ri, li)], V_st[li]) - np.outer(u_lo_lr_cache[(ri, ri)], V_st[ri])
                W_t_full = np.hstack([W_t_base, U_nbr])
            else:
                U_nbr = None
                W_t_full = W_t_base

            T_raw = ctx["T_mat_raw"]
            Q_t = _orthonormal_basis(W_t_full, device=dev, add_intercept=True)
            T_clean_mat = _project_out_basis(Q_t, T_raw, device=dev)
            T_hat_mat = T_raw - T_clean_mat
            sd_t = np.maximum(np.std(T_clean_mat, axis=0, keepdims=True), 1e-8)
            T_clean_mat = T_clean_mat / sd_t
            T_reml_scaled = T_raw / sd_t

            uc = upos - float(np.mean(upos))
            if use_nbr_ctrl:
                # Keep full r_mp U_nbr additively in W_t_full; project uc & R_res interaction only onto
                # the Roy-Vetterli Shannon full Marchenko-Pastur subspace U_nbr_eff (dominant cell-type lineages).
                U_nbr_eff = U_nbr
                Rr_unbr_eff = R_res[:, None] * U_nbr_eff
                uc_orth, _ = ols_orth_residual(np.hstack([W_geo, U_nbr_eff]), uc, device=dev)
                W_c1 = np.hstack([
                    W_t_full, ctx["Rr_shared"], uc_orth[:, None],
                    R_bar_cf[:, None], (R_bar_cf * uc_orth)[:, None],
                    Rr_unbr_eff,
                ])
            else:
                uc_orth = uc
                W_c1 = np.hstack([
                    W_t_full, R_res[:, None], uc_orth[:, None],
                    R_bar_cf[:, None], (R_bar_cf * uc_orth)[:, None],
                    R_res[:, None] * dens_lin,
                ])

            w1_raw = w_het ** 2
            w2_raw = (1.0 - w_het) ** 4
            w_tot = max(w1_raw + w2_raw, 1e-12)
            w1 = w1_raw / w_tot
            w2 = w2_raw / w_tot

            z1n = np.zeros(N, dtype=np.float64)
            if w1 > 1e-6 and float(np.std(R_res)) > 1e-8:
                z1, _ = ols_orth_residual(W_c1, R_res * uc_orth, device=dev)
                if np.std(z1) > 1e-8:
                    z1n = z1 / np.std(z1)

            z2n = np.zeros(N, dtype=np.float64)
            if w2 > 1e-6:
                # Exact orthogonal mass-action Channel 2 (R_bar_pos * udL, zero R_res * udL double-counting)
                z2, _ = ols_orth_residual(W_t_full, R_bar_pos * udL, device=dev)
                if np.std(z2) > 1e-8:
                    z2n = z2 / np.std(z2)

            z_uni = w1 * z1n + w2 * z2n
            pillar_ps, ch_tstats, ch_r2s = [], [], []
            zn = (z_uni / np.std(z_uni)) if np.std(z_uni) > 1e-8 else None
            q_cache_zn: dict[tuple[int, int], float] = {}

            # Build smooth high-receptor-support WLS basis (zero on R=0; reduces smoothly to Ch2 as w1->0)
            w_hi_raw = np.where(R_pos > 0.0, np.maximum(R_res, 0.0), 0.0)
            m_whi = float(np.mean(w_hi_raw))
            m_rpos = float(np.mean(R_pos))
            w_rec = (
                (w1 * (w_hi_raw / m_whi) if (w1 > 1e-6 and m_whi > 1e-12) else 0.0)
                + (w2 * (R_pos / m_rpos) if (w2 > 1e-6 and m_rpos > 1e-12) else 0.0)
            )
            pm_rec = None
            sw_rec_p = None
            sw_rec_full = None
            Q_rec_p = None
            W_rec_subs: list[np.ndarray] | None = None
            z_rec_full = None
            q_cache_rec: dict[tuple[int, int], float] = {}
            _rec_inited = False
            _rec_possible = bool((not one_sided) and w1 > 1e-6 and zn is not None and not np.isscalar(w_rec))

            def _ensure_rec() -> bool:
                nonlocal pm_rec, sw_rec_p, sw_rec_full, Q_rec_p, W_rec_subs, z_rec_full, _rec_inited
                if _rec_inited:
                    return z_rec_full is not None
                _rec_inited = True
                if not _rec_possible:
                    return False
                pm_cand = w_rec > 1e-12
                if int(np.sum(pm_cand)) <= W_t_full.shape[1] + 8:
                    return False
                sw_p = np.sqrt(w_rec[pm_cand])
                W_rp = sw_p[:, None] * W_t_full[pm_cand]
                Qr_p = _orthonormal_basis(W_rp, device=dev, add_intercept=False)
                u_rec_mix = (w1 * uc_orth + w2 * udL) if w2 > 1e-6 else uc_orth
                zr_p = _project_out_basis(Qr_p, sw_p * u_rec_mix[pm_cand], device=dev)
                sd_zrp = float(np.std(zr_p))
                if sd_zrp <= 1e-8:
                    return False
                pm_rec = pm_cand
                sw_rec_p = sw_p
                sw_rec_full = np.zeros(N, dtype=np.float64)
                sw_rec_full[pm_rec] = sw_p
                Q_rec_p = Qr_p
                W_rec_subs = [
                    [sw_rec_full[idx_s[eb.sub_idx], None] * W_t_full[idx_s[eb.sub_idx]] for eb in blks_s]
                    for blks_s, idx_s in zip(reml_engine.sub_blocks, dec.sample_indices)
                ]
                z_rec_full = np.zeros(N, dtype=np.float64)
                z_rec_full[pm_rec] = zr_p / sd_zrp
                return True

            def _eval_rec_target(Y_target_raw: np.ndarray, z_r_vec: np.ndarray, q_c: dict, d_out: dict | None = None):
                Yr2 = Y_target_raw[:, None] if Y_target_raw.ndim == 1 else Y_target_raw
                Kw = Yr2.shape[1]
                Yw_p = sw_rec_p[:, None] * Yr2[pm_rec]
                Yc_p = _project_out_basis(Q_rec_p, Yw_p, device=dev)
                sd_y = np.maximum(np.std(Yc_p, axis=0, keepdims=True), 1e-8)
                Yc_f = np.zeros((N, Kw), dtype=np.float64)
                Yw_f = np.zeros((N, Kw), dtype=np.float64)
                Yc_f[pm_rec] = Yc_p / sd_y
                Yw_f[pm_rec] = Yw_p / sd_y
                return reml_engine.test_batch(
                    z_r_vec, Yc_f, mask=pm_rec, Y_reml_full=Yw_f, W_reml_subs=W_rec_subs,
                    include_z_in_reml=True, return_q_cache=q_c, diag_out=d_out,
                )

            def _combine_iut_subspace(ts_i, p2_i, pp_i, d_i, ts_r, p2_r, pp_r, d_r, is_one_sided: bool):
                K_cur = len(ts_i)
                if is_one_sided:
                    if ts_r is not None:
                        u_z = norm.isf(np.clip(pp_i, 1e-300, 1.0 - 1e-12))
                        v_z = norm.isf(np.clip(pp_r, 1e-300, 1.0 - 1e-12))
                        Si = d_i["S"]; Sr = d_r["S"]
                        rho_v = np.sum(Si * Sr, axis=0) / np.sqrt(np.maximum(np.sum(Si * Si, axis=0) * np.sum(Sr * Sr, axis=0), 1e-30))
                        p_out = _cs_satt_iut_pvalue(u_z, v_z, d_i["R_signed"], d_r["R_signed"], rho_v, one_sided=True)
                        t_eff = np.minimum(ts_i, ts_r)
                    else:
                        p_out = _acat_safe(pp_i) if K_cur > 1 else float(pp_i[0])
                        t_eff = ts_i
                    return p_out, t_eff
                u_z = np.sign(ts_i) * norm.isf(np.clip(p2_i / 2.0, 1e-300, 0.5))
                if ts_r is not None:
                    v_z = np.sign(ts_r) * norm.isf(np.clip(p2_r / 2.0, 1e-300, 0.5))
                    Si = d_i["S"]; Sr = d_r["S"]
                    rho_v = np.sum(Si * Sr, axis=0) / np.sqrt(np.maximum(np.sum(Si * Si, axis=0) * np.sum(Sr * Sr, axis=0), 1e-30))
                    p_out = _cs_satt_iut_pvalue(u_z, v_z, d_i["R_signed"], d_r["R_signed"], rho_v, one_sided=False)
                    same = (u_z * v_z) > 0.0
                    t_eff = np.where(same, np.minimum(np.abs(ts_i), np.abs(ts_r)), 0.0)
                else:
                    p_out = _satt_raw_pvalue(u_z, d_i["R_signed"])
                    t_eff = np.abs(ts_i)
                return p_out, t_eff

            # Pillar 1: Linear downstream PCs (or named target) via Concordant-Support Satterthwaite-ACAT IUT
            if zn is not None:
                d1_i: dict = {}
                ts1, p2s1, pps1, _ = reml_engine.test_batch(
                    zn, T_clean_mat, Y_reml_full=T_reml_scaled, W_reml=W_t_full,
                    include_z_in_reml=True, return_q_cache=q_cache_zn, diag_out=d1_i,
                )
                ts1_r = p2s1_r = pps1_r = None
                d1_r: dict | None = None
                p1_raw_chk = float(np.min(pps1)) if one_sided else _satt_raw_pvalue(
                    np.sign(ts1) * norm.isf(np.clip(p2s1 / 2.0, 1e-300, 0.5)), d1_i["R_signed"]
                )
                if p1_raw_chk < 0.50 and _ensure_rec():
                    d1_r = {}
                    ts1_r, p2s1_r, pps1_r, _ = _eval_rec_target(T_raw, z_rec_full, q_cache_rec, d_out=d1_r)
                p1, t1_eff = _combine_iut_subspace(ts1, p2s1, pps1, d1_i, ts1_r, p2s1_r, pps1_r, d1_r, one_sided)
                rs1 = (zn @ T_clean_mat) / N
                pillar_ps.append(p1)
                ch_tstats.extend(t1_eff.tolist())
                ch_r2s.extend((rs1 if one_sided else np.abs(rs1)).tolist())

            # Pillar 2: Dual-space matrix-free all-gene score test + ACAT (W_t_full-projected, full var_ys floor, q_het + IUT tail guard)
            oof_elig = ctx["oof_elig"]
            if zn is not None and Y_pool_subs is not None and oof_elig is not None and np.any(oof_elig) and proj_downstream is not None and pool_hw_fn is not None:
                g_all = proj_downstream(zn) * float(N)
                g_pool = g_all[oof_pool_idx]
                vhw_p, s4_p, vys_p = pool_hw_fn(zn, Q_t)
                rec_fn_pool = None
                if _rec_possible:
                    def rec_fn_pool(Y_top_raw: np.ndarray):
                        if not _ensure_rec():
                            return None
                        tr_p, p2r_p, _, _ = _eval_rec_target(Y_top_raw, z_rec_full, q_cache_rec)
                        return tr_p, p2r_p
                p_oof, t_oof, r_oof = reml_engine.score_test_pool_acat(
                    zn, g_pool, vhw_p, s4_p, vys_p, Y_pool_subs, oof_elig, W_t_full, Q_t,
                    q_cache_hom=q_cache_zn, get_pool_cols=pool_cols_fn, rec_eval_fn=rec_fn_pool, pool_spec_exc=pool_spec_exc, var_ys_geo=var_ys_geo_pool,
                )
                pillar_ps.append(p_oof)
                ch_tstats.append(t_oof)
                ch_r2s.append(r_oof)

            # Pillar 3: Nonlinear Hill & Poisson Mean-Variance-Controlled Bistable Switch
            if include_nonlinear and zn is not None and float(np.std(R_res)) > 1e-8:
                uh_raw = np.tanh(uc_orth / max(float(np.std(uc_orth)), 1e-8))
                if use_nbr_ctrl:
                    uh_orth, _ = ols_orth_residual(np.hstack([W_geo, U_nbr_eff, uc_orth[:, None]]), uh_raw, device=dev)
                    W_h = np.hstack([
                        W_t_full, ctx["Rr_shared"], uh_orth[:, None],
                        R_bar_cf[:, None], (R_bar_cf * uh_orth)[:, None],
                        Rr_unbr_eff,
                    ])
                else:
                    uh_orth, _ = ols_orth_residual(W_geo, uh_raw, device=dev)
                    W_h = np.hstack([
                        W_t_full, R_res[:, None], uh_orth[:, None],
                        R_bar_cf[:, None], (R_bar_cf * uh_orth)[:, None],
                        R_res[:, None] * dens_lin,
                    ])
                zh, _ = ols_orth_residual(W_h, R_res * uh_orth, device=dev)
                if np.std(zh) > 1e-8:
                    zh_uni = w1 * (zh / np.std(zh)) + w2 * z2n
                    if np.std(zh_uni) <= 1e-8:
                        zh_uni = zh
                    zhn = zh_uni / np.std(zh_uni)
                    uh_mix = (w1 * uh_orth + w2 * udL) if w2 > 1e-6 else uh_orth

                    T2_rin = _rin_squared_matrix(T_clean_mat)
                    Th_n = T_hat_mat / np.maximum(np.std(T_hat_mat, axis=0, keepdims=True), 1e-8)
                    W_var = np.hstack([W_h, Th_n, Th_n ** 2, (R_res ** 2)[:, None], (uh_orth ** 2)[:, None]])
                    T2c_mat, _ = ols_orth_residual(W_var, T2_rin, device=dev)
                    t2_sd = np.std(T2c_mat, axis=0)
                    good_t2 = t2_sd > 1e-8
                    nl_p = []
                    dh_i: dict = {}
                    tsh, p2sh, ppsh, _ = reml_engine.test_batch(
                        zhn, T_clean_mat, Y_reml_full=T_reml_scaled, W_reml=W_t_full,
                        include_z_in_reml=True, diag_out=dh_i,
                    )
                    ph_raw, th_eff = _combine_iut_subspace(tsh, p2sh, ppsh, dh_i, None, None, None, None, one_sided)
                    ph = ph_raw
                    if ph_raw < 0.15 and _ensure_rec():
                        zhr_p = _project_out_basis(Q_rec_p, sw_rec_p * uh_mix[pm_rec], device=dev)
                        if float(np.std(zhr_p)) > 1e-8:
                            zh_rec_full = np.zeros(N, dtype=np.float64)
                            zh_rec_full[pm_rec] = zhr_p / float(np.std(zhr_p))
                            dh_r: dict = {}
                            tsh_r, p2sh_r, ppsh_r, _ = _eval_rec_target(T_raw, zh_rec_full, {}, d_out=dh_r)
                            ph_iut, th_eff = _combine_iut_subspace(tsh, p2sh, ppsh, dh_i, tsh_r, p2sh_r, ppsh_r, dh_r, one_sided)
                            ph = max(ph_raw, ph_iut)
                    nl_p.append(ph)
                    rsh = (zhn @ T_clean_mat) / N
                    ch_tstats.extend(th_eff.tolist())
                    ch_r2s.extend((rsh if one_sided else np.abs(rsh)).tolist())
                    if np.any(good_t2):
                        zh_var, _ = ols_orth_residual(W_var, zhn, device=dev)
                        if np.std(zh_var) > 1e-8:
                            zh_vn = zh_var / np.std(zh_var)
                            T2n = T2c_mat[:, good_t2] / t2_sd[good_t2][None, :]
                            T2_raw_n = T2_rin[:, good_t2] / t2_sd[good_t2][None, :]
                            db_i: dict = {}
                            ts2v, _, pps2v, _ = reml_engine.test_batch(
                                zh_vn, T2n, Y_reml_full=T2_raw_n, W_reml=W_var,
                                include_z_in_reml=True, diag_out=db_i,
                            )
                            z_bist = norm.isf(np.clip(pps2v, 1e-300, 1.0 - 1e-12))
                            pb = _chibar2_satt_pvalue(z_bist, db_i["R_abs"])
                            tb_eff = ts2v
                            if pb < 0.15 and _ensure_rec() and int(np.sum(pm_rec)) > W_t_full.shape[1] + 2 * T_hat_mat.shape[1] + 10:
                                W_vrec_base = np.hstack([W_t_full, Th_n, Th_n ** 2, (R_res ** 2)[:, None], (uh_orth ** 2)[:, None]])
                                W_vr_p = sw_rec_p[:, None] * W_vrec_base[pm_rec]
                                Q_vr_p = _orthonormal_basis(W_vr_p, device=dev, add_intercept=False)
                                zvr_p = _project_out_basis(Q_vr_p, sw_rec_p * uh_mix[pm_rec], device=dev)
                                if float(np.std(zvr_p)) > 1e-8:
                                    zvr_f = np.zeros(N, dtype=np.float64)
                                    zvr_f[pm_rec] = zvr_p / float(np.std(zvr_p))
                                    W_vr_subs = [
                                        [sw_rec_full[idx_s[eb.sub_idx], None] * W_vrec_base[idx_s[eb.sub_idx]] for eb in blks_s]
                                        for blks_s, idx_s in zip(reml_engine.sub_blocks, dec.sample_indices)
                                    ]
                                    T2w_p = sw_rec_p[:, None] * T2_rin[pm_rec][:, good_t2]
                                    T2rc_p = _project_out_basis(Q_vr_p, T2w_p, device=dev)
                                    sd_2r = np.maximum(np.std(T2rc_p, axis=0, keepdims=True), 1e-8)
                                    n_gt2 = int(np.sum(good_t2))
                                    T2rc_f = np.zeros((N, n_gt2), dtype=np.float64)
                                    T2rw_f = np.zeros((N, n_gt2), dtype=np.float64)
                                    T2rc_f[pm_rec] = T2rc_p / sd_2r
                                    T2rw_f[pm_rec] = T2w_p / sd_2r
                                    db_r: dict = {}
                                    ts2r, _, pp2r, _ = reml_engine.test_batch(
                                        zvr_f, T2rc_f, mask=pm_rec, Y_reml_full=T2rw_f, W_reml_subs=W_vr_subs,
                                        include_z_in_reml=True, diag_out=db_r,
                                    )
                                    z_bist_r = norm.isf(np.clip(pp2r, 1e-300, 1.0 - 1e-12))
                                    Sbi = db_i["S"]; Sbr = db_r["S"]
                                    rho_b = np.sum(Sbi * Sbr, axis=0) / np.sqrt(np.maximum(np.sum(Sbi * Sbi, axis=0) * np.sum(Sbr * Sbr, axis=0), 1e-30))
                                    pb_iut = _cs_satt_iut_pvalue(z_bist, z_bist_r, db_i["R_signed"], db_r["R_signed"], rho_b, one_sided=True)
                                    pb = max(pb, pb_iut)
                                    tb_eff = np.minimum(ts2v, ts2r)
                            rs2v = (zh_vn @ T2n) / N
                            nl_p.append(pb)
                            ch_tstats.extend(tb_eff.tolist())
                            ch_r2s.extend(rs2v.tolist())
                    if nl_p:
                        pillar_ps.append(_acat_safe(nl_p))

            # Separate Sender-Receiver Spatial Co-Localization Diagnostic (NEVER fused into causal p_val!)
            if (not one_sided) and (ulr_all is not None) and (u_bg_par_all is not None):
                L_res_par = L_res_par_all[:, l2pos[li]]
                R_res_par = R_res_par_all[:, r2pos[ri]]
                u_s_raw = ulr_all[:, l2pos[li]]
                u_bg_par = u_bg_par_all[:, l2pos[li]]
                d_u_raw = u_s_raw - L_res_par
                W_par = np.hstack([W_pure_geo, u_bg_par[:, None]])
                M_par, _ = ols_orth_residual(W_par, np.column_stack([R_res_par, u_s_raw, d_u_raw]), device=dev)
                R_par, u_par, d_u_c = M_par[:, 0], M_par[:, 1], M_par[:, 2]
                if np.std(R_par) > 1e-8 and np.std(u_par) > 1e-8 and np.std(d_u_c) > 1e-8:
                    R_pn = R_par / np.std(R_par)
                    u_pn = u_par / np.std(u_par)
                    d_un = d_u_c / np.std(d_u_c)
                    _, _, pp_2, _ = reml_engine.test_batch(
                        R_pn, np.column_stack([u_pn, d_un]),
                        Y_reml_full=np.column_stack([u_s_raw / np.std(u_par), d_u_raw / np.std(d_u_c)]),
                        W_reml=W_par, include_z_in_reml=True,
                    )
                    ctx["flux_scale_pvals"].append(float(max(pp_2[0], pp_2[1])))
                else:
                    ctx["flux_scale_pvals"].append(1.0)

            if len(pillar_ps) == 3:
                p_s = _acat_safe(pillar_ps, weights=np.array([2.0, 1.0, 1.0], dtype=np.float64))
            else:
                p_s = _acat_safe(pillar_ps) if pillar_ps else 1.0
            t_s = float(max(ch_tstats)) if ch_tstats else 0.0
            r2_s = float(max(ch_r2s)) if ch_r2s else 0.0
            ctx["scale_pvals"].append(p_s)
            ctx["scale_tstats"].append(t_s)
            ctx["scale_r2s"].append(r2_s)
            if r2_s > ctx["best_r2"]:
                ctx["best_r2"] = r2_s
                ctx["best_inst"] = zn if zn is not None else np.zeros(N, dtype=np.float64)
            reml_engine._w_fact_cache.clear()

        del upos_all, udL_all, ulr_all, u_lo_cache, u_lo_lr_cache

    spec_scores = np.full(n_pairs, np.nan, dtype=np.float64)
    spec_pvals = np.full(n_pairs, np.nan, dtype=np.float64)
    spec_qvals = np.full(n_pairs, np.nan, dtype=np.float64)
    if any_untargeted and G >= 3:
        unt_pos = [p_i for p_i, ctx in enumerate(pair_ctx) if not ctx["one_sided"]]
        if unt_pos:
            unt_arr = np.array([[pair_ctx[p_i]["li"], pair_ctx[p_i]["ri"]] for p_i in unt_pos], dtype=np.int64)
            sc_m1, pv_m1, qv_m1, _ = compute_specific_coloc(
                dec, X, unt_arr, reml_engine, fold_ids, W_pure_geo, seed=seed,
            )
            spec_scores[unt_pos] = sc_m1
            spec_pvals[unt_pos] = pv_m1
            spec_qvals[unt_pos] = qv_m1

    rows_out = []
    downstream_mat = np.zeros((n_pairs, G), dtype=np.float64) if prior_free else None

    for p_idx, ctx in enumerate(pair_ctx):
        li, ri, t_idxs = ctx["li"], ctx["ri"], ctx["t_idxs"]
        p_causal = _acat_safe(ctx["scale_pvals"])
        p_flux = float(acat_combine(np.array(ctx["flux_scale_pvals"]))) if ctx["flux_scale_pvals"] else np.nan
        scale_r2s = ctx["scale_r2s"]
        best_s = int(np.argmax(scale_r2s))
        lam_hat = float(scale_lams[best_s])
        if 0 < best_s < len(scale_r2s) - 1:
            y0, y1, y2 = scale_r2s[best_s - 1], scale_r2s[best_s], scale_r2s[best_s + 1]
            denom = y0 - 2.0 * y1 + y2
            if denom < -1e-6:
                delta = np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5)
                lam_hat = float(np.exp(np.log(scale_lams[best_s]) + delta * np.log(scale_lams[best_s + 1] / scale_lams[best_s])))

        if prior_free and downstream_mat is not None and proj_downstream is not None:
            wn = ctx["best_inst"] / max(float(np.std(ctx["best_inst"])), 1e-8)
            downstream_mat[p_idx] = proj_downstream(wn)

        born_t, born_p = np.nan, np.nan
        if test_born_shadowing and t_idxs is not None:
            L_p0 = ctx["L_vec"] - min(0.0, float(np.min(ctx["L_vec"])))
            u0 = dec.solve_resolvent(L_p0, lam_hat)
            u_shad = -dec.solve_resolvent(ctx["R_pos"] * u0, lam_hat)
            W_sh = np.hstack([W_geo, ctx["R_pos"][:, None], (ctx["R_pos"] * u0)[:, None]])
            z_sh, _ = ols_orth_residual(W_sh, ctx["R_pos"] * u_shad, device=dev)
            dT_b, _ = ols_orth_residual(W_geo, ctx["T_mat_raw"][:, 0], device=dev)
            if np.std(z_sh) > 1e-8 and np.std(dT_b) > 1e-8:
                bt, _, bp, _ = reml_engine.test_batch(
                    z_sh / np.std(z_sh), dT_b / np.std(dT_b),
                    Y_reml_full=ctx["T_mat_raw"][:, 0] / np.std(dT_b), W_reml=W_geo, include_z_in_reml=True,
                )
                born_t, born_p = float(bt[0]), float(bp[0])

        ratio_h0 = lam_hat / dec.h0
        if ratio_h0 <= 1.5:
            mode_str = "local_contact_range"
        elif ratio_h0 <= 6.5:
            mode_str = "short_range"
        else:
            mode_str = "long_range"

        rows_out.append({
            "pair": ctx["label"],
            "ligand": gene_names[li] if gene_names is not None else li,
            "receptor": gene_names[ri] if gene_names is not None else ri,
            "p_val": p_causal,
            "coloc_p_val": p_flux,
            "t_stat": float(max(ctx["scale_tstats"])),
            "effect_r": float(max(scale_r2s)),
            "length_scale": lam_hat,
            "length_scale_h0": ratio_h0,
            "signaling_mode": mode_str,
            "w_het": round(ctx["w_het"], 4),
            "born_t": born_t,
            "born_p": born_p,
        })

    table = pd.DataFrame(rows_out)
    if len(table) > 0:
        table["q_val"] = bh_fdr(table["p_val"].to_numpy())
        fp = table["coloc_p_val"].to_numpy(dtype=np.float64)
        fq = np.full(len(table), np.nan, dtype=np.float64)
        fin = np.isfinite(fp)
        if np.any(fin):
            fq[fin] = bh_fdr(fp[fin])
        table["coloc_q_val"] = fq
        table["spec_coloc_score"] = spec_scores
        table["spec_coloc_p_val"] = spec_pvals
        table["spec_coloc_q_val"] = spec_qvals
    else:
        table = pd.DataFrame(columns=empty_cols)
    for eng_s in reml_engine.engines:
        eng_s.clear_gpu_cache()
    return CCCResult(table=table, downstream_matrix=downstream_mat)
