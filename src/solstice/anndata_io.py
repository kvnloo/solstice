"""
High-level SOLSTICE estimator and seamless AnnData / Scanpy interface (v0.6.0, multi-sample & flagship-scale ready).
"""
from __future__ import annotations
import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from .geometry import SpatialComplex
from .domains import DomainModel, DomainResult
from .svg import find_svgs, SVGResult
from .ccc import find_signaling, CCCResult


def _is_raw_integer_counts(X: np.ndarray | sp.spmatrix) -> bool:
    """Detect non-negative integer raw counts across all entries (no prefix bias, no max > 30 assay failure)."""
    vals = X.data if sp.issparse(X) else np.asarray(X).ravel()
    if len(vals) == 0:
        return False
    min_val = float(np.min(vals))
    if min_val < 0.0:
        return False
    max_val = float(np.max(vals))
    if max_val < 2.0:
        # Exclude 0/1 binary masks and all-zero matrices; log1p(k>=1) is fractional while raw counts have max >= 2
        return False
    if np.issubdtype(vals.dtype, np.integer):
        return True
    return bool(np.all(np.abs(vals - np.rint(vals)) <= 1e-6))


def _normalize_cp10k_log1p(X: np.ndarray | sp.spmatrix) -> np.ndarray | sp.spmatrix:
    """Zero-AnnData-copy CP10k + log1p normalization directly on sparse or dense X (no scanpy import overhead)."""
    if sp.issparse(X):
        X_csr = X.tocsr().astype(np.float64, copy=True)
        rs = np.asarray(X_csr.sum(axis=1)).ravel()
        scale = np.where(rs > 0.0, 1e4 / np.maximum(rs, 1e-12), 0.0)
        X_csr = sp.diags(scale) @ X_csr
        X_csr.data = np.log1p(np.maximum(X_csr.data, 0.0))
        return X_csr
    Xd = np.asarray(X, dtype=np.float64)
    rs = np.sum(Xd, axis=1)
    scale = np.where(rs > 0.0, 1e4 / np.maximum(rs, 1e-12), 0.0)
    return np.log1p(np.maximum(Xd * scale[:, None], 0.0))


class SOLSTICE:
    """Unified zero-tuning spatial transcriptomics framework (domains, SVGs, causal CCC; 2D, 3D & multi-sample)."""

    def __init__(self, device: str = "auto", operator: str = "auto", seed: int = 0):
        self.device = device
        self.operator = operator
        self.seed = seed
        self.complex_: SpatialComplex | None = None
        self.domain_model_: DomainModel | None = None
        self.domain_result_: DomainResult | None = None
        self.gene_names_: np.ndarray | None = None
        self._anndata_normalized_: bool = False

    def fit(
        self,
        X: np.ndarray | sp.spmatrix,
        coords: np.ndarray,
        n_domains: int | None = None,
        gene_names: list[str] | np.ndarray | None = None,
        samples: np.ndarray | None = None,
    ) -> DomainResult:
        self.complex_ = SpatialComplex(coords, device=self.device, operator=self.operator, samples=samples, seed=self.seed)
        self.domain_model_ = DomainModel(seed=self.seed)
        self.domain_result_ = self.domain_model_.fit(self.complex_, X, n_domains=n_domains)
        self.gene_names_ = np.asarray(gene_names) if gene_names is not None else None
        return self.domain_result_

    def transform(
        self,
        X_new: np.ndarray | sp.spmatrix,
        coords_new: np.ndarray,
        samples_new: np.ndarray | None = None,
    ) -> DomainResult:
        if self.domain_model_ is None or not self.domain_model_.fitted:
            raise RuntimeError("Call fit() before transform().")
        c_arr = np.asarray(coords_new, dtype=np.float64)
        min_pts = 5 if (c_arr.ndim == 2 and c_arr.shape[1] >= 3) else 4
        dec_new = (
            SpatialComplex(c_arr, device=self.device, operator=self.operator, samples=samples_new, seed=self.seed)
            if len(c_arr) >= min_pts else None
        )
        return self.domain_model_.transform(dec_new, X_new, center_samples=samples_new is not None)

    def find_svgs(
        self,
        X: np.ndarray | sp.spmatrix,
        coords: np.ndarray | None = None,
        gene_names: list[str] | np.ndarray | None = None,
        samples: np.ndarray | None = None,
        n_probes: int = 96,
        batch_genes: int | None = None,
    ) -> SVGResult:
        if coords is not None:
            dec = SpatialComplex(coords, device=self.device, operator=self.operator, samples=samples, seed=self.seed)
            self.complex_ = dec
        elif self.complex_ is not None:
            dec = self.complex_
        else:
            raise ValueError("Provide coords or call fit() first.")
        edge_int = self.domain_result_.edge_integrity if (self.domain_result_ is not None and coords is None) else None
        gnames = gene_names if gene_names is not None else self.gene_names_
        return find_svgs(
            dec, X, gene_names=gnames, edge_integrity=edge_int,
            n_probes=n_probes, batch_genes=batch_genes, seed=self.seed,
        )

    def find_signaling(
        self,
        X: np.ndarray | sp.spmatrix,
        lr_pairs: list[dict | tuple],
        coords: np.ndarray | None = None,
        domains: np.ndarray | None = None,
        gene_names: list[str] | np.ndarray | None = None,
        samples: np.ndarray | None = None,
        prior_free: bool = False,
        include_nonlinear: bool = True,
        discover_downstream_program: bool = True,
        test_born_shadowing: bool = False,
    ) -> CCCResult:
        if self.complex_ is None:
            if coords is None:
                raise ValueError("Provide coords or call fit() first.")
            self.fit(X, coords, gene_names=gene_names, samples=samples)
        dom = domains if domains is not None else self.domain_result_.domains
        gnames = gene_names if gene_names is not None else self.gene_names_
        return find_signaling(
            self.complex_, X, dom, lr_pairs,
            gene_names=gnames,
            prior_free=prior_free,
            include_nonlinear=include_nonlinear,
            discover_downstream_program=discover_downstream_program,
            test_born_shadowing=test_born_shadowing,
            seed=self.seed,
        )

    def fit_anndata(
        self,
        adata,
        spatial_key: str = "spatial",
        sample_key: str | None = None,
        n_domains: int | None = None,
        run_svgs: bool = True,
        lr_pairs: list[dict | tuple] | None = None,
        prior_free: bool = True,
        include_nonlinear: bool = True,
        discover_downstream_program: bool = True,
        normalize: bool | None = None,
        auto_normalize: bool | None = None,
        batch_genes: int | None = None,
    ):
        """Fit SOLSTICE end-to-end on an AnnData object without copying adata metadata (persists exact normalization)."""
        if spatial_key not in adata.obsm:
            raise KeyError(f"adata.obsm[{spatial_key!r}] not found.")
        coords = np.asarray(adata.obsm[spatial_key], dtype=np.float64)
        samples = None
        if sample_key is not None:
            if sample_key not in adata.obs:
                raise KeyError(f"adata.obs[{sample_key!r}] not found.")
            samples = np.asarray(adata.obs[sample_key])

        X = adata.X
        norm_opt = normalize if normalize is not None else auto_normalize
        if norm_opt is True:
            do_norm = True
        elif norm_opt is False:
            do_norm = False
        else:
            do_norm = _is_raw_integer_counts(X)
        self._anndata_normalized_ = bool(do_norm)

        if do_norm:
            X = _normalize_cp10k_log1p(X)

        gene_names = np.asarray(adata.var_names)
        dom_res = self.fit(X, coords, n_domains=n_domains, gene_names=gene_names, samples=samples)
        adata.obs["solstice_domain"] = pd.Categorical(dom_res.domains.astype(str))
        adata.obs["solstice_niche_score"] = dom_res.niche_score.astype(np.float32)
        adata.obsm["X_solstice"] = dom_res.embedding_bv.astype(np.float32)
        adata.obsm["X_solstice_h1"] = dom_res.embedding_h1.astype(np.float32)
        adata.uns["solstice_meta"] = {
            "h0": float(self.complex_.h0),
            "operator_mode": self.complex_.operator_mode,
            "n_samples": int(self.complex_.n_samples),
            "lam_ratio": float(dom_res.lam_ratio),
            "lag1_coherence": float(dom_res.lag1_coherence),
            "n_spatial_genes": int(dom_res.n_spatial_genes),
            "normalized": bool(self._anndata_normalized_),
        }

        if run_svgs:
            svg_res = self.find_svgs(X, gene_names=gene_names, batch_genes=batch_genes)
            adata.var["solstice_svg_pval"] = svg_res.pvals
            adata.var["solstice_svg_qval"] = svg_res.qvals
            adata.var["solstice_svg_category"] = svg_res.categories

        if lr_pairs is not None and len(lr_pairs) > 0:
            ccc = self.find_signaling(
                X, lr_pairs,
                gene_names=gene_names,
                prior_free=prior_free,
                include_nonlinear=include_nonlinear,
                discover_downstream_program=discover_downstream_program,
            )
            adata.uns["solstice_ccc"] = ccc.table
            if ccc.downstream_matrix is not None:
                adata.uns["solstice_ccc_downstream"] = ccc.downstream_matrix
        return adata

    def transform_anndata(
        self,
        adata_new,
        spatial_key: str = "spatial",
        sample_key: str | None = None,
        fill_missing_genes: bool = False,
    ):
        """Exact zero-drift out-of-sample projection onto a new AnnData slide using persisted fit normalization."""
        if self.gene_names_ is None:
            raise RuntimeError("Call fit_anndata() before transform_anndata().")
        samples_new = None
        if sample_key is not None:
            if sample_key not in adata_new.obs:
                raise KeyError(f"adata_new.obs[{sample_key!r}] not found.")
            samples_new = np.asarray(adata_new.obs[sample_key])

        var_new = pd.Index(adata_new.var_names)
        missing = [g for g in self.gene_names_ if g not in var_new]
        if missing and not fill_missing_genes:
            raise KeyError(
                f"{len(missing)} fit genes missing from adata_new (first 5: {missing[:5]}). "
                "Pass fill_missing_genes=True to zero-fill missing genes."
            )
        if not missing:
            X = adata_new[:, self.gene_names_].X
        else:
            warnings.warn(
                f"Zero-filling {len(missing)}/{len(self.gene_names_)} missing genes in transform_anndata().",
                UserWarning,
                stacklevel=2,
            )
            X_src = adata_new.X
            N_new = adata_new.shape[0]
            G_fit = len(self.gene_names_)
            present_idx = [i for i, g in enumerate(self.gene_names_) if g in var_new]
            src_idx = [int(var_new.get_loc(self.gene_names_[i])) for i in present_idx]
            if sp.issparse(X_src):
                X_sub = X_src.tocsc()[:, src_idx]
                coo = X_sub.tocoo()
                col_map = np.asarray(present_idx, dtype=np.int64)
                X = sp.csr_matrix((coo.data, (coo.row, col_map[coo.col])), shape=(N_new, G_fit))
            else:
                X = np.zeros((N_new, G_fit), dtype=np.float64)
                X[:, present_idx] = np.asarray(X_src[:, src_idx], dtype=np.float64)

        if self._anndata_normalized_:
            X = _normalize_cp10k_log1p(X)

        coords = np.asarray(adata_new.obsm[spatial_key], dtype=np.float64)
        res = self.transform(X, coords, samples_new=samples_new)
        adata_new.obs["solstice_domain"] = pd.Categorical(res.domains.astype(str))
        adata_new.obs["solstice_niche_score"] = res.niche_score.astype(np.float32)
        adata_new.obsm["X_solstice"] = res.embedding_bv.astype(np.float32)
        adata_new.obsm["X_solstice_h1"] = res.embedding_h1.astype(np.float32)
        return res
