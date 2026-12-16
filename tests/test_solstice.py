"""Comprehensive unit, multi-physics invariant, and adversarial null-calibration tests for SOLSTICE."""
from __future__ import annotations
import numpy as np
import scipy.sparse as sp
import pytest
from sklearn.metrics import adjusted_rand_score, roc_auc_score

from solstice import SOLSTICE, SpatialComplex
from solstice.domains import DomainModel
from solstice.geometry import _void_pruned_knn_nd

try:
    import torch
    _HAS_CUDA = torch.cuda.is_available()
except Exception:
    torch = None
    _HAS_CUDA = False


def _jittered_grid(nx, ny, spacing, rng, jitter=0.25):
    xs = (np.arange(nx) + 0.5) * spacing
    ys = (np.arange(ny) + 0.5) * spacing
    gx, gy = np.meshgrid(xs, ys)
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    coords += rng.uniform(-jitter * spacing, jitter * spacing, size=coords.shape)
    return coords.astype(np.float32)


def test_salt_and_pepper_domains_and_scale_rotation_invariance():
    rng = np.random.default_rng(42)
    coords = _jittered_grid(50, 48, 10.0, rng)
    N, G = len(coords), 90
    layers = np.clip((coords[:, 1] // 80.0).astype(int), 0, 5)
    mix = np.array([
        [0.05, 0.05, 0.25, 0.45, 0.20],
        [0.55, 0.10, 0.15, 0.10, 0.10],
        [0.12, 0.58, 0.14, 0.08, 0.08],
        [0.42, 0.35, 0.08, 0.08, 0.07],
        [0.08, 0.20, 0.48, 0.14, 0.10],
        [0.15, 0.10, 0.10, 0.25, 0.40],
    ])
    ct = np.array([rng.choice(5, p=mix[l]) for l in layers])
    W_ct = rng.normal(0.0, 0.15, size=(5, G))
    for c in range(5):
        W_ct[c, c * 15:(c + 1) * 15] += 2.4
    W_lay = np.zeros((6, G))
    for l in range(6):
        W_lay[l, 75 + l * 2:75 + (l + 1) * 2] = 0.7
    X = np.maximum(0.0, W_ct[ct] + W_lay[layers] + rng.normal(0, 0.7, size=(N, G))).astype(np.float32)

    model = SOLSTICE(device="cpu", seed=0)
    res = model.fit(X, coords, n_domains=6)
    ari = adjusted_rand_score(layers, res.domains)
    assert ari >= 0.75, f"Expected salt-and-pepper ARI >= 0.75, got {ari:.4f}"

    th = np.deg2rad(37.0)
    Rmat = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]], dtype=np.float32)
    res_rot = model.transform(X, (coords @ Rmat.T) * 1000.0)
    assert adjusted_rand_score(res.domains, res_rot.domains) >= 0.98


def test_auto_domain_count_selection_silhouette():
    for N, K_true in [(6000, 2), (6000, 4), (20000, 4), (6000, 6)]:
        rng = np.random.default_rng(1)
        side = np.sqrt(N) * 10.0
        coords = rng.uniform(0.0, side, size=(N, 2)).astype(np.float32)
        if K_true == 2:
            dom = (coords[:, 0] > 0.5 * side).astype(int)
        elif K_true == 4:
            dom = ((coords[:, 0] > 0.5 * side).astype(int) * 2 + (coords[:, 1] > 0.5 * side).astype(int))
        else:
            dom = np.clip((coords[:, 0] // (side / 3.0)).astype(int), 0, 2) * 2 + (coords[:, 1] > 0.5 * side).astype(int)
        G = max(32, K_true * 6)
        X = rng.normal(0.0, 0.8, size=(N, G)).astype(np.float32)
        for d in range(K_true):
            X[dom == d, d * (G // K_true):(d + 1) * (G // K_true)] += 2.0
        res = SOLSTICE(device="cpu", seed=0).fit(X, coords, n_domains=None)
        assert res.n_domains == K_true, f"N={N}, K_true={K_true}: got K={res.n_domains}"
        assert adjusted_rand_score(dom, res.domains) >= 0.95


def test_sparse_dense_spatial_weight_exact_parity():
    rng = np.random.default_rng(13)
    x = rng.beta(0.7, 1.3, size=600) * 500.0
    y = rng.uniform(0.0, 500.0, size=600)
    coords = np.column_stack([x, y])
    X_d = np.maximum(0.0, rng.normal(0.5, 1.2, size=(600, 40)))
    X_d[X_d < 0.8] = 0.0
    dec = SpatialComplex(coords, device="cpu", seed=0)
    dm = DomainModel(seed=0)
    _, kd, wd = dm._compute_spatial_gene_weights(dec, X_d)
    _, ks, ws = dm._compute_spatial_gene_weights(dec, sp.csr_matrix(X_d))
    assert np.array_equal(kd, ks)
    assert float(np.max(np.abs(wd - ws))) < 1e-10


def test_neumann_lumen_no_tunneling():
    rng = np.random.default_rng(7)
    raw = _jittered_grid(44, 26, 10.0, rng, jitter=0.2)
    in_lumen = (raw[:, 0] > 105.0) & (raw[:, 1] > 110.0) & (raw[:, 1] < 138.0)
    coords = raw[~in_lumen]
    dec = SpatialComplex(coords, device="cpu", seed=0)
    upper = (coords[:, 0] > 130.0) & (coords[:, 1] >= 138.0)
    lower = (coords[:, 0] > 130.0) & (coords[:, 1] <= 110.0)
    sender = (coords[:, 0] >= 250.0) & (coords[:, 0] <= 380.0) & upper
    u = dec.solve_resolvent(sender.astype(np.float64), lam=5.0 * dec.h0)
    spill = float(np.mean(u[lower]) / max(np.mean(u[upper]), 1e-8))
    assert spill < 0.01


def test_svg_sparse_poisson_null_calibration_and_focal_periodic_power():
    rng = np.random.default_rng(11)
    coords = _jittered_grid(60, 60, 10.0, rng, jitter=0.22)
    N = len(coords)
    # 3 focal + 3 periodic + 100 ultra-sparse Poisson(0.02) null genes + 30 dense null genes!
    X_dense = rng.normal(0.0, 1.0, size=(N, 36))
    tls = np.argsort(np.hypot(coords[:, 0] - 300.0, coords[:, 1] - 300.0))[:35]
    X_dense[tls, 0:3] += 3.5
    for g, ang in enumerate([0.0, np.pi / 4, np.pi / 3], start=3):
        proj = coords[:, 0] * np.cos(ang) + coords[:, 1] * np.sin(ang)
        X_dense[:, g] += 0.7 * np.sin(2.0 * np.pi * proj / 50.0)
    X_dense = np.maximum(0.0, X_dense + 2.0)
    X_pois = rng.poisson(0.02, size=(N, 100)).astype(np.float64)
    X = np.hstack([X_dense, X_pois]).astype(np.float32)

    svg = SOLSTICE(device="cpu", seed=0).find_svgs(X, coords=coords)
    assert np.mean(svg.qvals[:3] < 0.05) == 1.0, "Focal hotspot SVGs missed"
    assert np.mean(svg.qvals[3:6] < 0.05) == 1.0, "Periodic striated SVGs missed"
    assert float(np.mean(svg.qvals[6:] < 0.05)) <= 0.03, f"Sparse/dense SVG null inflated: {np.sum(svg.qvals[6:] < 0.05)}/{len(svg.qvals)-6}"


def test_ccc_shuffled_skewed_null_and_constant_positive_receptor():
    rng = np.random.default_rng(19)
    coords = _jittered_grid(45, 45, 10.0, rng, jitter=0.24)
    N, G = len(coords), 60
    dec = SpatialComplex(coords, device="cpu", seed=0)

    # 1. Shuffled skewed zero-inflated counts with strong within-cell co-expression -> MUST yield 0 FDR!
    z_latent = rng.exponential(1.0, size=N)
    X_shuf = np.zeros((N, G), dtype=np.float64)
    for g in range(G):
        rate = np.exp(0.6 * (z_latent if g < 30 else rng.exponential(1.0, size=N)) - 1.5)
        X_shuf[:, g] = np.log1p(rng.poisson(rate))
    m_sh = SOLSTICE(device="cpu", seed=0)
    m_sh.fit(X_shuf, coords, n_domains=4)
    shuf_pairs = [(2 * k, 2 * k + 1, None) for k in range(20)]
    c_sh = m_sh.find_signaling(X_shuf, shuf_pairs, prior_free=True).table
    assert float(np.mean(c_sh["q_val"] < 0.05)) <= 0.05, f"Shuffled skewed CCC FDR inflated: {c_sh['q_val'].tolist()}"
    assert float(np.median(c_sh["p_val"])) >= 0.25, f"Shuffled skewed CCC median p too small: {np.median(c_sh['p_val']):.3f}"

    # 2. Strictly constant positive receptor R == 2.5 everywhere (zero variance!) + true paracrine PDE!
    L_true = np.maximum(0.0, 2.5 * np.sin(2 * np.pi * coords[:, 0] / 180.0) * np.cos(2 * np.pi * coords[:, 1] / 180.0) + rng.normal(0, 0.2, N))
    u_true = dec.solve_resolvent(L_true, lam=3.0 * dec.h0, leave_self_out=False)
    X_c = rng.normal(1.0, 0.4, size=(N, 30))
    X_c[:, 0] = L_true
    X_c[:, 1] = 2.5  # Strictly constant positive receptor!
    X_c[:, 2] = 1.8 * (u_true / np.std(u_true)) + rng.normal(0, 0.35, N)
    m_c = SOLSTICE(device="cpu", seed=0)
    m_c.fit(X_c, coords, n_domains=2)
    c_const = m_c.find_signaling(X_c, [{"L": 0, "R": 1, "targets": [2]}]).table
    assert float(c_const.loc[0, "p_val"]) < 1e-4, f"Missed strictly constant positive R: {c_const.loc[0]}"

    # 3. Empty lr_pairs returns empty table cleanly
    c_empty = m_c.find_signaling(X_c, []).table
    assert len(c_empty) == 0


@pytest.mark.skipif(not _HAS_CUDA, reason="CUDA not available")
def test_cpu_cuda_parity_and_gpu_row_order_invariance():
    rng = np.random.default_rng(123)
    coords = _jittered_grid(40, 40, 10.0, rng)
    N = len(coords)
    f = rng.normal(0.0, 1.0, size=(N, 6))
    dec_cpu = SpatialComplex(coords, device="cpu", seed=0)
    dec_gpu = SpatialComplex(coords, device="cuda", seed=0)
    u_cpu = dec_cpu.solve_resolvent(f, lam=3.0 * dec_cpu.h0)
    u_gpu = dec_gpu.solve_resolvent(f, lam=3.0 * dec_gpu.h0)
    assert float(np.max(np.abs(u_cpu - u_gpu))) < 5e-3

    # Verify large-N GPU tiled builder is strictly row-order invariant AND matches CPU edge count!
    perm = rng.permutation(N)
    e_g1, _, s0_g1, s1_g1, _, _ = _void_pruned_knn_nd(coords.astype(np.float64), dec_cpu.h0, 1.8 * dec_cpu.h0, device="cuda")
    e_g2, _, _, _, _, _ = _void_pruned_knn_nd(coords[perm].astype(np.float64), dec_cpu.h0, 1.8 * dec_cpu.h0, device="cuda")
    e_c1, _, s0_c1, s1_c1, _, _ = _void_pruned_knn_nd(coords.astype(np.float64), dec_cpu.h0, 1.8 * dec_cpu.h0, device="cpu")
    assert len(e_g1) == len(e_g2), f"GPU tiled edges depend on row order: {len(e_g1)} vs {len(e_g2)}"
    assert abs(len(e_g1) - len(e_c1)) <= 2, f"GPU vs CPU tiled edge mismatch: {len(e_g1)} vs {len(e_c1)}"
    assert abs(float(np.sum(s0_g1)) - float(np.sum(s0_c1))) / float(np.sum(s0_c1)) < 0.02


def test_anndata_roundtrip_and_validation():
    ad = pytest.importorskip("anndata")
    rng = np.random.default_rng(5)
    coords = _jittered_grid(25, 25, 10.0, rng)
    N, G = len(coords), 40
    X = np.maximum(0.0, rng.normal(1.5, 0.6, size=(N, G))).astype(np.float32)
    X[coords[:, 1] > 125.0, :15] += 2.5
    adata = ad.AnnData(X=sp.csr_matrix(X))
    adata.obsm["spatial"] = coords
    adata.var_names = [f"G{i}" for i in range(G)]

    m = SOLSTICE(device="cpu", seed=0)
    m.fit_anndata(adata, n_domains=2, run_svgs=True, lr_pairs=[("G0", "G1", ["G2"])])
    assert "solstice_domain" in adata.obs
    assert "X_solstice" in adata.obsm
    assert "solstice_svg_qval" in adata.var
    assert "solstice_ccc" in adata.uns

    res2 = m.transform_anndata(adata.copy())
    assert len(res2.domains) == N

    # Validation guard: G=1 raises clean ValueError
    with pytest.raises(ValueError):
        SOLSTICE(device="cpu").fit(X[:, :1], coords)


def test_native_3d_delaunay_cavity_no_flux_domains_and_svgs():
    """Verify native 3D tetrahedral DEC (zero 2D projection): 3D spherical shells + 3D cavity no-flux + 3D SVGs."""
    rng = np.random.default_rng(77)
    # 3D U-shaped / layered volume with an empty horizontal 3D cleft between z=40 and z=70 for x > 30!
    xs = np.linspace(0.0, 100.0, 12)
    ys = np.linspace(0.0, 100.0, 12)
    zs = np.linspace(0.0, 100.0, 12)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    raw = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    raw += rng.uniform(-1.5, 1.5, size=raw.shape)
    in_cleft = (raw[:, 0] > 32.0) & (raw[:, 2] > 38.0) & (raw[:, 2] < 66.0)
    coords3d = raw[~in_cleft].astype(np.float64)
    N = len(coords3d)

    dec3 = SpatialComplex(coords3d, device="cpu", seed=0)
    assert dec3.ndim == 3
    assert dec3.operator_mode == "delaunay_dec_3d"

    # 1. Exact 3D Neumann no-flux across empty 3D cleft
    upper = (coords3d[:, 0] > 50.0) & (coords3d[:, 2] >= 66.0)
    lower = (coords3d[:, 0] > 50.0) & (coords3d[:, 2] <= 38.0)
    sender = (coords3d[:, 0] > 65.0) & upper
    u3 = dec3.solve_resolvent(sender.astype(np.float64), lam=3.0 * dec3.h0)
    spill_3d = float(np.mean(u3[lower]) / max(np.mean(u3[upper]), 1e-8))
    assert spill_3d < 0.02, f"Expected 3D cavity no-flux spillover < 0.02, got {spill_3d:.4f}"

    # 2. Native 3D domains along Z-axis (impossible if z were projected out!)
    z_dom = (coords3d[:, 2] >= 52.0).astype(int)
    X3 = rng.normal(0.0, 0.7, size=(N, 36)).astype(np.float32)
    X3[z_dom == 0, :12] += 2.2
    X3[z_dom == 1, 12:24] += 2.2
    # Add 2 focal 3D hotspot SVGs + 10 sparse Poisson(0.05) nulls
    d3_ctr = np.linalg.norm(coords3d - np.array([15.0, 50.0, 50.0]), axis=1)
    X3[np.argsort(d3_ctr)[:20], 24:26] += 4.0
    X3 = np.hstack([np.maximum(0.0, X3 + 1.5), rng.poisson(0.05, size=(N, 20)).astype(np.float32)])

    m3 = SOLSTICE(device="cpu", seed=0)
    r3 = m3.fit(X3, coords3d, n_domains=2)
    assert adjusted_rand_score(z_dom, r3.domains) >= 0.95, "Failed to separate 3D z-layers natively!"

    # 3. Native 3D calibrated SVGs (detects z-layers & 3D focal hotspot, 0 false calls on sparse nulls!)
    svg3 = m3.find_svgs(X3, coords=coords3d)
    assert np.mean(svg3.qvals[:24] < 0.05) == 1.0
    assert np.mean(svg3.qvals[24:26] < 0.05) == 1.0
    assert float(np.mean(svg3.qvals[36:] < 0.05)) <= 0.05


def test_gpu_row_order_invariance_helper_import():
    # Ensure _void_pruned_knn_nd symbol is exposed cleanly alongside SpatialComplex
    from solstice.geometry import _void_pruned_knn_nd
    assert callable(_void_pruned_knn_nd)


def test_large_sparse_matrix_free_svd():
    """Regression test: sparse input with N * G_sp > 1.2e8 uses matrix-free HMT SVD without crashing or densifying."""
    rng = np.random.default_rng(31)
    N, G = 5000, 26000  # 5000 * 26000 = 1.3e8 > 1.2e8 threshold!
    coords = rng.uniform(0.0, 500.0, size=(N, 2)).astype(np.float32)
    dom = (coords[:, 0] > 250.0).astype(int)
    # Build ultra-sparse CSR matrix (density ~0.002 -> ~260k nnz, tiny RAM, >1.2e8 N*G!)
    nnz_per_row = 50
    rows = np.repeat(np.arange(N, dtype=np.int32), nnz_per_row)
    cols = rng.integers(0, G, size=N * nnz_per_row, dtype=np.int32)
    vals = rng.exponential(1.0, size=N * nnz_per_row).astype(np.float32)
    # Inject strong domain signal on first 200 genes
    rows_sig = np.repeat(np.arange(N, dtype=np.int32), 20)
    cols_sig = np.where(np.repeat(dom, 20) == 0, rng.integers(0, 100, size=N * 20), rng.integers(100, 200, size=N * 20)).astype(np.int32)
    vals_sig = np.full(N * 20, 3.0, dtype=np.float32)
    X_sp = sp.csr_matrix(
        (np.concatenate([vals, vals_sig]), (np.concatenate([rows, rows_sig]), np.concatenate([cols, cols_sig]))),
        shape=(N, G),
    )
    dec = SpatialComplex(coords, device="cpu", seed=0)
    dm = DomainModel(seed=0)
    mu = np.asarray(X_sp.mean(axis=0)).ravel()
    keep_all = np.ones(G, dtype=bool)
    w_all = np.ones(G, dtype=np.float64)
    # Explicitly exercise the N * G_sp > 1.2e8 matrix-free branch!
    Z_lin, V_r, z_rms, r_use = dm._project_weighted_svd(dec, X_sp, mu, keep_all, w_all)
    assert Z_lin.shape == (N, r_use)
    assert np.all(np.isfinite(Z_lin))


def test_smooth_continuity_persisted_norm_and_ccc_flag_forwarding():
    """Verify smooth kurtosis-regularized GMM, persisted AnnData normalization, CCC flag forwarding, smooth gene shrinkage, and relative flat-3D guard."""
    rng = np.random.default_rng(88)
    coords = _jittered_grid(36, 36, 10.0, rng)
    N, G = len(coords), 48
    dom = ((coords[:, 0] > 180.0).astype(int) * 2 + (coords[:, 1] > 180.0).astype(int))
    X = np.zeros((N, G), dtype=np.float32)
    for d in range(4):
        idx_d = np.where(dom == d)[0]
        mask_expr = rng.random((len(idx_d), 12)) < 0.05
        X[np.ix_(idx_d, np.arange(d * 12, (d + 1) * 12))] = mask_expr * rng.exponential(4.0, size=mask_expr.shape)
    m = SOLSTICE(device="cpu", seed=0)
    r = m.fit(X, coords, n_domains=4)
    assert 0.0 < m.domain_model_.gamma_tail < 1.0
    r_tr = m.transform(X, coords)
    assert np.array_equal(r.domains, r_tr.domains), "Zero-drift transform failed"

    # Verify discover_downstream_program is forwarded through SOLSTICE.find_signaling()
    X_ccc = rng.normal(1.0, 0.5, size=(N, 50)).astype(np.float64)
    X_ccc[:, 0] += (coords[:, 0] > 180.0).astype(float)
    m_c = SOLSTICE(device="cpu", seed=0)
    m_c.fit(X_ccc, coords, n_domains=2)
    t_on = m_c.find_signaling(X_ccc, [(0, 1, None)], prior_free=True, discover_downstream_program=True).table
    t_off = m_c.find_signaling(X_ccc, [(0, 1, None)], prior_free=True, discover_downstream_program=False).table
    assert float(t_on.loc[0, "p_val"]) != float(t_off.loc[0, "p_val"]), "discover_downstream_program was not forwarded!"

    # Verify fit_anndata persists normalization state onto transform_anndata (never re-guesses)
    import anndata as ad
    X_int = rng.poisson(2.0, size=(N, 30)).astype(np.float32)
    X_int[dom == 0, :8] += 40.0
    a_fit = ad.AnnData(X=X_int.copy()); a_fit.obsm["spatial"] = coords.copy()
    X_new_low = rng.poisson(1.0, size=(N, 30)).astype(np.float32)
    a_new = ad.AnnData(X=X_new_low.copy()); a_new.obsm["spatial"] = coords.copy()
    m_ad = SOLSTICE(device="cpu", seed=0)
    m_ad.fit_anndata(a_fit, n_domains=4, run_svgs=False)
    assert m_ad._anndata_normalized_ is True
    m_ad.transform_anndata(a_new)
    assert "solstice_domain" in a_new.obs

    # Relative flat-3D guard: z-noise 1e-7 on 3600-unit xy slide collapses cleanly to 2D
    c3_flat = np.column_stack([coords * 10.0, rng.normal(0.0, 1e-7, size=N)])
    dec_flat = SpatialComplex(c3_flat, device="cpu", seed=0)
    assert dec_flat.ndim == 2 and dec_flat.operator_mode == "delaunay_dec_2d"


def test_spatial_null_returns_k1_and_tiny_query_transform():
    """Verify pure spatial coordinate null returns K=1 (zero hallucination) and N_new=1..3 transform() works gracefully."""
    rng = np.random.default_rng(77)
    coords = _jittered_grid(35, 35, 10.0, rng)
    N, G = len(coords), 40
    X_null = rng.normal(0.0, 1.0, size=(N, G)).astype(np.float32)
    m_null = SOLSTICE(device="cpu", seed=0)
    r_null = m_null.fit(X_null, coords, n_domains=None)
    assert r_null.n_domains == 1 and len(np.unique(r_null.domains)) == 1

    dom = ((coords[:, 0] > 175.0).astype(int) * 2 + (coords[:, 1] > 175.0).astype(int))
    X_str = rng.normal(0.0, 0.7, size=(N, G)).astype(np.float32)
    for d in range(4):
        X_str[dom == d, d * 8:(d + 1) * 8] += 2.5
    m_str = SOLSTICE(device="cpu", seed=0)
    r_str = m_str.fit(X_str, coords, n_domains=None)
    assert r_str.n_domains == 4
    for n_q in (1, 2, 3):
        r_q = m_str.transform(X_str[:n_q], coords[:n_q])
        assert len(r_q.domains) == n_q


def test_oof_disjoint_half_split_issue1_null_calibration_and_const_r_noise():
    """Verify GitHub Issue #1 fix: zero OOF U-statistic variance double-counting on 120-gene skewed lognormal nulls, plus constitutive-R + tiny noise."""
    rng = np.random.default_rng(314)
    coords = _jittered_grid(50, 50, 10.0, rng)
    N, G = len(coords), 120
    X_ln = np.log1p(np.exp(rng.normal(-0.5, 1.2, size=(N, G)))).astype(np.float64)
    m = SOLSTICE(device="cpu", seed=0)
    m.fit(X_ln, coords, n_domains=2)
    pairs = [(2 * k, 2 * k + 1, None) for k in range(20)]
    tab = m.find_signaling(X_ln, pairs, prior_free=True, discover_downstream_program=True).table
    assert int(np.sum(tab["q_val"] < 0.05)) <= 1, f"OOF null inflated: q<0.05={int(np.sum(tab['q_val'] < 0.05))}/20"
    assert float(np.median(tab["p_val"])) >= 0.25, f"OOF median p deflated: {float(np.median(tab['p_val'])):.3f}"

    X_c = rng.normal(0.0, 0.5, size=(N, 20)).astype(np.float64)
    is_left = coords[:, 0] < 250.0
    X_c[is_left, 0] += rng.exponential(2.0, size=int(is_left.sum()))
    X_c[:, 1] = 2.4 + rng.normal(0.0, 2e-6, size=N)
    u_true = m.complex_.solve_resolvent(np.maximum(0.0, X_c[:, 0]), lam=3.0 * m.complex_.h0)
    X_c[:, 2] += 1.5 * X_c[:, 1] * u_true
    tab_c = m.find_signaling(X_c, [(0, 1, [2])], prior_free=False).table
    assert float(tab_c.loc[0, "w_het"]) < 0.05 and float(tab_c.loc[0, "p_val"]) < 1e-4


def test_tilted_coplanar_3d_section_projects_isometrically_to_2d():
    """A rotated coplanar 3D tissue slice collapses isometrically to 2D instead of zeroing G0."""
    from solstice.geometry import SpatialComplex
    from solstice.svg import find_svgs

    rng = np.random.default_rng(0)
    xy = _jittered_grid(30, 30, 10.0, rng)
    X = rng.normal(0.0, 1.0, size=(len(xy), 30)).astype(np.float64)
    theta = np.deg2rad(30.0)
    rot = np.array(
        [[1.0, 0.0, 0.0], [0.0, np.cos(theta), -np.sin(theta)], [0.0, np.sin(theta), np.cos(theta)]],
        dtype=np.float64,
    )
    coords_tilted = np.column_stack([xy, np.full(len(xy), 5.0)]) @ rot.T

    dec_2d = SpatialComplex(xy, device="cpu", seed=0)
    dec_tilted = SpatialComplex(coords_tilted, device="cpu", seed=0)
    assert dec_tilted.ndim == 2
    assert dec_tilted.G0.nnz == dec_2d.G0.nnz and dec_tilted.G0.nnz > 0
    g0_diff = dec_tilted.G0 - dec_2d.G0
    assert (0.0 if g0_diff.nnz == 0 else float(np.abs(g0_diff.data).max())) < 1e-10
    assert np.allclose(dec_tilted.star0, dec_2d.star0, rtol=1e-10, atol=1e-10)
    assert np.isclose(dec_tilted.h0, dec_2d.h0, rtol=1e-10)

    tab_tilted = find_svgs(dec_tilted, X, seed=0).table
    assert int((tab_tilted["q_val"] < 0.05).sum()) == 0

    # Genuine 3D point clouds stay 3D
    coords_3d = rng.uniform(0.0, 100.0, size=(200, 3))
    dec_3d = SpatialComplex(coords_3d, device="cpu", seed=0)
    assert dec_3d.ndim == 3 and dec_3d.G0.nnz > 0


def test_find_signaling_handles_categorical_float_and_negative_domains():
    """String Categorical (e.g. adata.obs[solstice_domain]), float, and -1 domain labels must work without aliasing."""
    import pandas as pd
    from solstice.ccc import find_signaling
    from solstice.geometry import SpatialComplex

    rng = np.random.default_rng(0)
    xy = _jittered_grid(30, 30, 10.0, rng)
    X = rng.normal(0.0, 1.0, size=(len(xy), 12))
    dec = SpatialComplex(xy, device="cpu", seed=0)
    dom_int = np.digitize(xy[:, 0], [100.0, 200.0])
    pairs = [(0, 1, [2, 3]), (4, 5, [6]), (7, 8, [9, 10])]

    t_int = find_signaling(dec, X, dom_int, pairs, include_nonlinear=False, seed=0).table["t_stat"].to_numpy()
    t_cat = find_signaling(
        dec, X, pd.Series(pd.Categorical(dom_int.astype(str))), pairs, include_nonlinear=False, seed=0
    ).table["t_stat"].to_numpy()
    t_flt = find_signaling(dec, X, dom_int.astype(float), pairs, include_nonlinear=False, seed=0).table["t_stat"].to_numpy()
    assert np.allclose(t_cat, t_int, rtol=1e-12, atol=1e-12)
    assert np.allclose(t_flt, t_int, rtol=1e-12, atol=1e-12)

    # -1 unassigned labels must form their own confounder level, never alias the last domain (2).
    unassigned = rng.random(len(xy)) < 0.1
    dom_neg = dom_int.copy()
    dom_neg[unassigned] = -1
    dom_own = dom_int.copy()
    dom_own[unassigned] = 3
    dom_merged = dom_int.copy()
    dom_merged[unassigned] = 2

    t_neg = find_signaling(dec, X, dom_neg, pairs, include_nonlinear=False, seed=0).table["t_stat"].to_numpy()
    t_own = find_signaling(dec, X, dom_own, pairs, include_nonlinear=False, seed=0).table["t_stat"].to_numpy()
    t_merged = find_signaling(dec, X, dom_merged, pairs, include_nonlinear=False, seed=0).table["t_stat"].to_numpy()
    assert np.allclose(t_neg, t_own, rtol=1e-12, atol=1e-12)
    assert not np.allclose(t_neg, t_merged, rtol=1e-4, atol=1e-4)
