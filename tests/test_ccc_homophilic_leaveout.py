import numpy as np
import scipy.sparse as sp
from scipy.spatial import cKDTree

from solstice import SpatialComplex, find_signaling


def _grid_complex(side: int):
    gx, gy = np.meshgrid(np.linspace(0.0, 1.0, side), np.linspace(0.0, 1.0, side))
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    dom = (coords[:, 0] > 0.5).astype(int)
    return coords, SpatialComplex(coords, device="cpu", seed=0), dom


def test_homophilic_leaveout_matches_duplicated_column_twin():
    """Homophilic (li == ri) leave-one-out G_el and U_nbr match removing two copies of li."""
    coords, dec, dom = _grid_complex(14)
    n = len(coords)
    rng = np.random.default_rng(17)
    l_expr = np.maximum(1.5 + rng.normal(0.0, 1.2, n) + 0.5 * np.sin(2.0 * np.pi * coords[:, 0]), 0.0)

    # Isolates target Gram G_el: G=12 vs duplicated-column twin G=13 (both k_pc=8, exact full SVD)
    X12 = rng.normal(0.0, 1.0, (n, 12))
    X12[:, 0] = l_expr
    X12_twin = np.column_stack([X12, l_expr])
    r_hom12 = find_signaling(dec, X12, dom, [(0, 0)], prior_free=True, control_neighborhood_composition=False, seed=0).table
    r_het12 = find_signaling(dec, X12_twin, dom, [(0, 12)], prior_free=True, control_neighborhood_composition=False, seed=0).table
    for col in ("p_val", "t_stat", "effect_r"):
        assert abs(float(r_hom12.loc[0, col]) - float(r_het12.loc[0, col])) < 1e-10

    # Exercises both G_el and U_nbr: G=8 vs rank-8 duplicated-column twin G=9 (both r_mp=8 exact)
    X8 = rng.normal(0.0, 1.0, (n, 8))
    X8[:, 0] = l_expr
    X8_twin = np.column_stack([X8, l_expr])
    r_hom8 = find_signaling(dec, X8, dom, [(0, 0)], prior_free=True, control_neighborhood_composition=True, seed=0).table
    r_het8 = find_signaling(dec, X8_twin, dom, [(0, 8)], prior_free=True, control_neighborhood_composition=True, seed=0).table
    for col in ("t_stat", "effect_r"):
        assert abs(float(r_hom8.loc[0, col]) - float(r_het8.loc[0, col])) < 1e-10

    # Mixed homophilic + heterophilic batch matches single-pair homophilic evaluation (cache safety)
    r_mix = find_signaling(dec, X8, dom, [(0, 1), (0, 0), (1, 0)], prior_free=True, control_neighborhood_composition=True, seed=0).table
    for col in ("p_val", "t_stat", "effect_r"):
        assert abs(float(r_mix.loc[1, col]) - float(r_hom8.loc[0, col])) < 1e-10


def test_homophilic_retains_neighborhood_confounding_control_and_signal_power():
    """Single leave-one-out subtraction avoids partner cancellation under H0 and ligand leakage under H1."""
    coords, dec, dom = _grid_complex(20)
    n = len(coords)
    _, nbrs = cKDTree(coords).query(coords, k=7)
    w_c = np.zeros((n, n), dtype=np.float64)
    for i in range(n):
        w_c[i, nbrs[i, 1:]] = 1.0 / 6.0

    # H0 bystander cell-type confounding: gene 0 co-expressed with partner gene 1; targets respond to ctA * NW(gene 1)
    rng_h0 = np.random.default_rng(302)
    X_h0 = rng_h0.normal(0.0, 1.0, (n, 30))
    ct_a = rng_h0.normal(0.0, 1.0, n)
    X_h0[:, 0] = np.maximum(1.5 + 1.5 * ct_a + 0.2 * rng_h0.normal(0.0, 1.0, n), 0.0)
    X_h0[:, 1] = 1.5 * ct_a + 0.2 * rng_h0.normal(0.0, 1.0, n)
    ct_b = rng_h0.normal(0.0, 1.0, n)
    X_h0[:, 10:15] += 1.5 * ct_b[:, None]
    n1 = w_c @ X_h0[:, 1]
    conf = (ct_a - ct_a.mean()) * (n1 - n1.mean())
    conf /= np.std(conf)
    X_h0[:, 5:10] += 1.5 * conf[:, None]
    p_h0 = float(find_signaling(dec, X_h0, dom, [(0, 0)], prior_free=True, seed=0).table.loc[0, "p_val"])
    assert p_h0 > 0.05, f"Homophilic H0 bystander confounding inflated: p_val={p_h0}"

    # H1 true homophilic contact signaling on isolated adhesion receptor
    rng_h1 = np.random.default_rng(42)
    X_h1 = rng_h1.normal(0.0, 1.0, (n, 25))
    l_s = np.maximum(np.sin(2.0 * np.pi * coords[:, 0]) + rng_h1.normal(0.0, 1.5, n) + 2.0, 0.0)
    X_h1[:, 0] = l_s
    nl = w_c @ l_s
    sig = (l_s - l_s.mean()) * (nl - nl.mean())
    sig /= np.std(sig)
    X_h1[:, 2:6] += sig[:, None]
    tab_h1 = find_signaling(dec, X_h1, dom, [(0, 0)], prior_free=True, seed=0).table
    p_h1 = float(tab_h1.loc[0, "p_val"])
    assert p_h1 < 0.01, f"Homophilic true signal attenuated: p_val={p_h1}"

    # Sparse parity and row-permutation invariance on homophilic pair
    tab_sp = find_signaling(dec, sp.csr_matrix(X_h1), dom, [(0, 0)], prior_free=True, seed=0).table
    perm = np.random.default_rng(99).permutation(n)
    dec_p = SpatialComplex(coords[perm], device="cpu", seed=0)
    tab_perm = find_signaling(dec_p, X_h1[perm], dom[perm], [(0, 0)], prior_free=True, seed=0).table
    for col in ("p_val", "t_stat", "effect_r"):
        assert abs(float(tab_h1.loc[0, col]) - float(tab_sp.loc[0, col])) < 1e-10
        assert abs(float(tab_h1.loc[0, col]) - float(tab_perm.loc[0, col])) < 1e-9
