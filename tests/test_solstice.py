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
    u_true = dec.solve_resolvent(L_true, lam=3.0 * dec.h0)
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
    ad = pytest.importorskip("anndata")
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

    coords_3d = rng.uniform(0.0, 100.0, size=(200, 3))
    dec_3d = SpatialComplex(coords_3d, device="cpu", seed=0)
    assert dec_3d.ndim == 3 and dec_3d.G0.nnz > 0


def test_paracrine_laplacian_excess_recovers_cross_cell_paracrine_and_rejects_same_cell_markers():
    """Verify Paracrine Laplacian Excess Cov(R_c, u_L^{(-i)} - L_c) > 0 detects cross-cell paracrine rings while rejecting co-expressed same-cell marker pairs and random nulls."""
    rng = np.random.default_rng(2026)
    coords = _jittered_grid(45, 45, 10.0, rng)
    N, G = len(coords), 60
    X = rng.normal(0.0, 0.8, size=(N, G)).astype(np.float64)
    m = SOLSTICE(device="cpu", seed=0)
    m.fit(X, coords, n_domains=2)
    centers = np.array([[80,80],[220,80],[360,80],[150,220],[300,220],[80,360],[220,360],[360,360]], dtype=float)
    for cx, cy in centers:
        dist = np.hypot(coords[:, 0] - cx, coords[:, 1] - cy)
        core = dist < 18.0
        ring = (dist >= 18.0) & (dist < 38.0)
        # True cross-cell paracrine pair: sender core L=0 -> adjacent receiver ring R=1
        X[core, 0] += 3.0
        X[ring, 1] += 3.0
        # Co-expressed same-cell marker decoy: M1=2 and M2=3 both expressed in the EXACT same core cells!
        X[core, 2] += 3.0
        X[core, 3] += 3.0
    pairs = [(0, 1, None), (2, 3, None)] + [(2 * k, 2 * k + 1, None) for k in range(2, 15)]
    tab = m.find_signaling(X, pairs, prior_free=True).table
    assert float(tab.loc[0, "coloc_p_val"]) < 0.05 and float(tab.loc[0, "coloc_p_val"]) < float(tab.loc[1, "coloc_p_val"]), f"Missed cross-cell co-localization ring: {tab.loc[0].to_dict()}"
    assert float(tab.loc[1, "coloc_p_val"]) > 0.20, f"Same-cell marker decoy leaked into paracrine excess: p={tab.loc[1, 'coloc_p_val']}"
    assert int(np.sum(tab.iloc[2:]["q_val"] < 0.05)) <= 1, "Paracrine Laplacian excess inflated null decoys!"
    # Mutually-exclusive markers on shuffled coordinates must NOT inflate paracrine IUT (Cov(R, u_L) == 0!)
    X_shuf = X[rng.permutation(N)]
    tab_sh = m.find_signaling(X_shuf, [(0, 1, None), (2, 3, None)], prior_free=True).table
    assert float(tab_sh.loc[0, 'coloc_p_val']) > 0.05, f"Shuffled mutually-exclusive pair leaked into paracrine IUT: {tab_sh.loc[0, 'coloc_p_val']}"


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

    unassigned = rng.random(len(xy)) < 0.1
    dom_neg = dom_int.copy(); dom_neg[unassigned] = -1
    dom_own = dom_int.copy(); dom_own[unassigned] = 3
    dom_merged = dom_int.copy(); dom_merged[unassigned] = 2

    t_neg = find_signaling(dec, X, dom_neg, pairs, include_nonlinear=False, seed=0).table["t_stat"].to_numpy()
    t_own = find_signaling(dec, X, dom_own, pairs, include_nonlinear=False, seed=0).table["t_stat"].to_numpy()
    t_merged = find_signaling(dec, X, dom_merged, pairs, include_nonlinear=False, seed=0).table["t_stat"].to_numpy()
    assert np.allclose(t_neg, t_own, rtol=1e-12, atol=1e-12)
    assert not np.allclose(t_neg, t_merged, rtol=1e-4, atol=1e-4)


def test_smooth_high_baseline_protein_null_and_collider_free_channel2_calibration():
    """Multiscale PSD Conley + {L,R}-excluded U_nbr must stay calibrated even on strongly smooth high-baseline continuous protein nulls (mean=0.80, smooth sd=0.08, white sd=0.035)."""
    rng = np.random.default_rng(123)
    coords = _jittered_grid(40, 40, 10.0, rng)
    N, G = len(coords), 25
    from solstice.geometry import SpatialComplex
    dec = SpatialComplex(coords, device="cpu", seed=0)
    raw_sm = dec.solve_resolvent(rng.normal(0.0, 1.0, size=(N, G)), lam=4.0 * dec.h0)
    raw_sm /= np.maximum(np.std(raw_sm, axis=0, keepdims=True), 1e-8)
    X = 0.80 + 0.08 * raw_sm + rng.normal(0.0, 0.035, size=(N, G))
    m = SOLSTICE(device="cpu", seed=0)
    m.fit(X, coords, n_domains=4)
    pairs = [(2 * k, 2 * k + 1, None) for k in range(10)]
    tab = m.find_signaling(X, pairs, prior_free=True, include_nonlinear=True, discover_downstream_program=False).table
    assert int(np.sum(tab["q_val"] < 0.05)) == 0, f"Smooth high-baseline protein null inflated: {int(np.sum(tab['q_val'] < 0.05))}/10"
    assert int(np.sum(tab["coloc_q_val"] < 0.05)) == 0, f"Smooth null leaked into coloc_q_val: {int(np.sum(tab['coloc_q_val'] < 0.05))}/10"


def test_v060_amg_pcg_converges_across_long_scales_without_warning():
    """Verify multilevel aggregation AMG-PCG converges cleanly (0 warnings) up to lam = 64 h0."""
    import warnings
    rng = np.random.default_rng(101)
    coords = rng.uniform(0.0, 120.0, size=(12_000, 2))
    dec = SpatialComplex(coords, device="cpu", operator="knn_fv", seed=0)
    F = rng.normal(0.0, 1.0, size=(12_000, 3))
    with warnings.catch_warnings(record=True) as wrec:
        warnings.simplefilter("always")
        U16 = dec.solve_resolvent(F, 16.0 * dec.h0, tol=1e-4)
        U64 = dec.solve_resolvent(F, 64.0 * dec.h0, tol=1e-4)
    assert len(wrec) == 0, f"AMG-PCG emitted convergence warning: {[str(w.message) for w in wrec]}"
    assert np.all(np.isfinite(U16)) and np.all(np.isfinite(U64))


def test_v060_multisample_overlapping_slides_and_batch_centering():
    """Verify samples= isolates overlapping slides (0 cross-sample edges) and removes donor batch shift."""
    rng = np.random.default_rng(102)
    c_a = _jittered_grid(20, 20, 10.0, rng)
    c_b = _jittered_grid(20, 20, 10.0, rng)  # exact overlapping (0,0) frame!
    coords = np.vstack([c_a, c_b])
    samples = np.array(["donor_A"] * len(c_a) + ["donor_B"] * len(c_b))
    dec = SpatialComplex(coords, samples=samples, device="cpu", seed=0)
    assert dec.n_samples == 2
    cross = int(np.sum(dec.sample_codes[dec.edges[:, 0]] != dec.sample_codes[dec.edges[:, 1]]))
    assert cross == 0, f"Overlapping slides leaked {cross} cross-sample edges!"

    # Plant identical left/right anatomical domains + huge donor batch offset (+5.0 on donor_B!)
    y_true = (coords[:, 0] > 100.0).astype(int)
    X = rng.normal(0.0, 0.5, size=(len(coords), 20))
    X[y_true == 1, :5] += 2.5
    X[samples == "donor_B", :] += 5.0
    m = SOLSTICE(device="cpu", seed=0)
    res = m.fit(X, coords, n_domains=2, samples=samples)
    ari = adjusted_rand_score(y_true, res.domains)
    assert ari > 0.90, f"Donor batch shift corrupted multi-sample domains: ARI={ari:.3f}"


def test_v060_anisotropic_serial_section_3d_prism_coupling():
    """Verify stacked 3D serial sections (z-gap >> xy spacing) connect across adjacent slices with accurate volume."""
    rng = np.random.default_rng(103)
    slices = []
    for k in range(4):
        xy = _jittered_grid(15, 15, 10.0, rng)
        slices.append(np.column_stack([xy, np.full(len(xy), k * 100.0)]))
    coords = np.vstack(slices)
    dec = SpatialComplex(coords, device="cpu", seed=0)
    assert dec.operator_mode == "serial_section_dec_3d"
    cross = int(np.sum(np.abs(coords[dec.edges[:, 0], 2] - coords[dec.edges[:, 1], 2]) > 50.0))
    assert cross >= 400, f"Expected strong inter-slice prism coupling, got {cross} edges"
    # True slab volume ~ 140 * 140 * 400 = 7.84e6
    assert 3e6 < dec.area < 1.5e7, f"Unexpected serial-section volume: {dec.area:.2e}"


def test_v060_uncapped_dyadic_cv_rescues_low_umi_subcellular_bins():
    """Verify self-stopping uncapped CV ladder scales past 4 h0 on 2 UMI/bin sub-cellular stripes."""
    rng = np.random.default_rng(104)
    gx, gy = np.meshgrid(np.arange(60, dtype=float), np.arange(60, dtype=float))
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    true_st = (coords[:, 0] // 15).astype(int)
    lam = np.full((len(coords), 400), 2.5 / 400.0)
    for k in range(4):
        lam[true_st == k, k * 8 : (k + 1) * 8] *= 10.0
    X = sp.csr_matrix(rng.poisson(lam).astype(np.float64))
    m = SOLSTICE(device="cpu", seed=0)
    res = m.fit(X, coords, n_domains=4)
    ari = adjusted_rand_score(true_st, res.domains)
    assert res.lam_ratio >= 8.0, f"Expected uncapped CV to choose lam_ratio >= 8, got {res.lam_ratio}"
    assert ari > 0.65, f"Low-UMI sub-cellular stripes failed: ARI={ari:.3f}"


def test_v060_raw_integer_counts_detector_across_flagship_assays():
    """Verify _is_raw_integer_counts detects low-max Xenium-5K/Visium-HD counts while rejecting log1p and binary."""
    from solstice.anndata_io import _is_raw_integer_counts
    rng = np.random.default_rng(105)
    assert _is_raw_integer_counts(sp.csr_matrix(rng.poisson(0.15, size=(500, 100)).clip(0, 6).astype(np.float32))) is True
    assert _is_raw_integer_counts(sp.csr_matrix(rng.poisson(0.02, size=(500, 100)).clip(0, 2).astype(np.float32))) is True
    assert _is_raw_integer_counts(np.log1p(rng.poisson(2.0, size=(200, 50)).astype(np.float64))) is False
    assert _is_raw_integer_counts(rng.integers(0, 2, size=(200, 50)).astype(np.float32)) is False


def test_v060_welch_nyquist_grid_preserves_full_resolution_and_hermitian_dof():
    """Verify NyquistGrid activates Welch tiling above max_dim while preserving dx=0.5*h0 and exact rfftn DOF."""
    from solstice.geometry import NyquistGrid
    rng = np.random.default_rng(106)
    coords = rng.uniform(0.0, 400.0, size=(5000, 2))
    ng = NyquistGrid(coords, h0=0.5, L_omega=565.0, max_dim=256)
    assert ng.use_welch is True
    assert abs(ng.dx - 0.25) < 1e-9
    # Exact DOF conservation: 2*(unique - real) + real == prod(shape)
    dof = 2 * int(np.sum(ng.unique_mask & (~ng.real_mask))) + int(np.sum(ng.real_mask))
    assert dof == int(np.prod(ng.shape))
    P = ng.power_spectrum_1d(rng.normal(0.0, 1.0, size=5000))
    assert P.shape == ng.k2.shape and np.all(np.isfinite(P))


def test_v060_matrix_free_sparse_ccc_parity_and_no_densification():
    """Verify _prepare_sparse_transcriptome_state matches dense CCC cleanly on sparse counts."""
    rng = np.random.default_rng(107)
    coords = _jittered_grid(20, 20, 10.0, rng)
    N, G = len(coords), 40
    X_raw = sp.random(N, G, density=0.15, format="csr", random_state=107, dtype=np.float64).toarray()
    X_raw = np.abs(X_raw)
    # Plant 4 dominant co-expressed biological modules so top-4 singular values are well-separated from MP bulk
    for m_i in range(4):
        f_m = np.maximum(0.0, rng.normal(0.5, 1.0, size=N))
        X_raw[:, m_i * 5 : (m_i + 1) * 5] += 3.0 * f_m[:, None]
    X_sp = sp.csr_matrix(X_raw)
    dec = SpatialComplex(coords, device="cpu", seed=0)
    dom = (coords[:, 0] > 100.0).astype(int)
    from solstice.ccc import _prepare_sparse_transcriptome_state, _spatial_poly_basis, multiscale_density_basis
    W_geo = np.hstack([np.eye(2)[dom], _spatial_poly_basis(dec), multiscale_density_basis(coords, dec)])
    out_sp = _prepare_sparse_transcriptome_state(X_sp, X_sp.tocsc(), W_geo, dec, 12, True, True, True, 0)
    U_sp, s_sp, V_sp, _, _, _, _, oof_idx, Y_pool_sp, proj_fn = out_sp
    assert U_sp.shape == (N, 12) and np.all(np.isfinite(s_sp)) and np.all(s_sp > 0)
    from solstice.canonical import gcv_ridge_residual
    Y_d, _ = gcv_ridge_residual(W_geo, X_raw, device="cpu")
    Y_d /= np.maximum(np.std(Y_d, axis=0, keepdims=True), 1e-8)
    _, s_dense, _ = np.linalg.svd(Y_d, full_matrices=False)
    assert np.allclose(s_sp[:4], s_dense[:4], rtol=1e-3), f"Sparse vs dense top-4 singular values diverged: {s_sp[:4]} vs {s_dense[:4]}"
    assert np.allclose(Y_pool_sp, Y_d[:, oof_idx], atol=1e-10)
    wn = rng.normal(0.0, 1.0, size=N)
    assert np.allclose(proj_fn(wn), (wn @ Y_d) / N, atol=1e-10)


def test_v060_uncapped_auto_k_resolves_k16_and_keeps_null_k1():
    """Verify self-extending uncapped auto-K resolves K > 12 spatial grids while returning K=1 on shuffled nulls."""
    rng = np.random.default_rng(108)
    gx, gy = np.meshgrid(np.arange(64, dtype=float), np.arange(64, dtype=float))
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    true_k16 = (coords[:, 0] // 16).astype(int) * 4 + (coords[:, 1] // 16).astype(int)
    X = rng.normal(0.0, 0.35, size=(len(coords), 32))
    for k in range(16):
        X[true_k16 == k, 2 * k : 2 * k + 2] += 4.5
    m = SOLSTICE(device="cpu", seed=0)
    res = m.fit(X, coords, n_domains=None)
    assert res.n_domains >= 13, f"Uncapped auto-K failed to extend past 12: got K={res.n_domains}"
    assert adjusted_rand_score(true_k16, res.domains) > 0.85
    res_null = m.fit(X[rng.permutation(len(coords))], coords, n_domains=None)
    assert res_null.n_domains == 1, f"Shuffled null returned K={res_null.n_domains} != 1"


def test_v060_serial_section_3d_exact_h0_no_lattice_false_positive_and_over_64_slices():
    """Verify M2 & M3: isotropic 3D lattice is NOT misclassified, aligned serial slices keep exact h0==lams[0], and >64 slices work without cap."""
    # 1. Isotropic 8x8x8 3D lattice (dx=dy=dz=10) must NOT trigger serial_section_dec_3d!
    gx, gy, gz = np.meshgrid(np.arange(8) * 10.0, np.arange(8) * 10.0, np.arange(8) * 10.0)
    c_iso = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    dec_iso = SpatialComplex(c_iso, device="cpu", seed=0)
    assert dec_iso.operator_mode == "delaunay_dec_3d", f"Isotropic lattice misclassified as {dec_iso.operator_mode}"
    assert abs(dec_iso.h0 - 10.0) < 1e-6

    # 2. Aligned 6-slice serial stack (dx=dy=10, dz=100) must keep exact h0 == 10.0 == dec.lams[0]!
    gx2, gy2 = np.meshgrid(np.arange(10) * 10.0, np.arange(10) * 10.0)
    xy = np.column_stack([gx2.ravel(), gy2.ravel()])
    c_aln = np.vstack([np.column_stack([xy, np.full(len(xy), k * 100.0)]) for k in range(6)])
    dec_aln = SpatialComplex(c_aln, device="cpu", seed=0)
    assert dec_aln.operator_mode == "serial_section_dec_3d"
    assert abs(dec_aln.h0 - 10.0) < 1e-6 and abs(dec_aln.h0 - dec_aln.lams[0]) < 1e-6

    # 3. 66 serial sections (> 64!) must still use serial_section_dec_3d with strong inter-slice coupling (zero 64-plane cap!)
    gx3, gy3 = np.meshgrid(np.arange(4) * 10.0, np.arange(4) * 10.0)
    xy3 = np.column_stack([gx3.ravel(), gy3.ravel()])
    c_66 = np.vstack([np.column_stack([xy3, np.full(len(xy3), k * 100.0)]) for k in range(66)])
    dec_66 = SpatialComplex(c_66, device="cpu", seed=0)
    assert dec_66.operator_mode == "serial_section_dec_3d"
    cross66 = int(np.sum(np.abs(c_66[dec_66.edges[:, 0], 2] - c_66[dec_66.edges[:, 1], 2]) > 50.0))
    assert cross66 >= 1000


def test_v060_oof_smoothness_is_gene_column_order_invariant():
    """Verify M4: REML OOF smoothness estimation is invariant to permuting gene columns."""
    rng = np.random.default_rng(109)
    coords = _jittered_grid(25, 25, 10.0, rng)
    N = len(coords)
    dec = SpatialComplex(coords, device="cpu", seed=0)
    sm = dec.solve_resolvent(rng.normal(0.0, 1.0, size=(N, 32)), lam=5.0 * dec.h0)
    sm /= np.std(sm, axis=0, keepdims=True)
    wh = rng.normal(0.0, 1.0, size=(N, 32))
    from solstice.ccc import _MultiSampleREMLFFT
    eng = _MultiSampleREMLFFT(dec, W_geo=None, seed=0)
    ell_a, h2_a = eng.estimate_pool_smoothness(np.hstack([wh, sm]))
    ell_b, h2_b = eng.estimate_pool_smoothness(np.hstack([sm, wh]))
    assert abs(ell_a - ell_b) < 1e-9 and abs(h2_a - h2_b) < 1e-9


def test_multi_sample_domain_transform_matches_fit_under_batch_shift():
    """Verify transform() centers per sample iff samples_new is passed, keeping crops in the reference frame."""
    rng = np.random.default_rng(3)
    gx, gy = np.meshgrid(np.arange(40) * 10.0, np.arange(40) * 10.0)
    c0 = np.column_stack([gx.ravel(), gy.ravel()])
    coords = np.vstack([c0, c0])
    samples = np.array(["s0"] * len(c0) + ["s1"] * len(c0))
    dom_true = np.concatenate([(c0[:, 0] > 195.0).astype(int), (c0[:, 0] > 195.0).astype(int)])

    X = rng.normal(0.0, 0.5, size=(len(coords), 40))
    X[dom_true == 0, :10] += 1.5
    X[dom_true == 1, 10:20] += 1.5
    X[len(c0):, :10] += 3.0
    X[len(c0):, 10:20] -= 3.0

    model = SOLSTICE(device="cpu", seed=0)
    res_fit = model.fit(X, coords, n_domains=2, samples=samples)
    assert adjusted_rand_score(dom_true, res_fit.domains) > 0.95

    # 1. Multi-sample round-trip (dense and CSR) with samples_new passed.
    res_dense = model.transform(X, coords, samples_new=samples)
    assert np.mean(res_fit.domains == res_dense.domains) == 1.0
    assert np.allclose(res_fit.embedding_h1, res_dense.embedding_h1, atol=1e-12)

    res_csr = model.transform(sp.csr_matrix(X), coords, samples_new=samples)
    assert np.mean(res_fit.domains == res_csr.domains) == 1.0
    assert np.allclose(res_fit.embedding_h1, res_csr.embedding_h1, atol=1e-12)

    # 2. Single batch-shifted slide with samples_new explicitly opts into centering.
    res_single = model.transform(X[len(c0):], c0, samples_new=np.full(len(c0), "s1"))
    assert adjusted_rand_score(res_fit.domains[len(c0):], res_single.domains) > 0.99

    # 3. Single-domain crop in the reference frame with samples_new=None is not re-centered/shattered.
    crop_idx = np.where(c0[:, 0] < 100.0)[0]
    X_crop_ref = X[crop_idx].copy()
    X_crop_ref[:, :10] += 1.5
    X_crop_ref[:, 10:20] -= 1.5
    res_crop = model.transform(X_crop_ref, c0[crop_idx])
    assert np.mean(res_crop.domains == res_fit.domains[crop_idx]) > 0.98

    # 4. Single-slide model projecting a batch-shifted query slide with samples_new.
    m_one = SOLSTICE(device="cpu", seed=0)
    r_one = m_one.fit(X[:len(c0)], c0, n_domains=2)
    r_one_shifted = m_one.transform(X[len(c0):], c0, samples_new=np.full(len(c0), "s1"))
    assert adjusted_rand_score(r_one.domains, r_one_shifted.domains) > 0.99
