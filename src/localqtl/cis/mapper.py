import torch
import numpy as np
import pandas as pd
from typing import Mapping, Optional, Sequence, Union

from ..utils import SimpleLogger, pick_device
from ..stats import calculate_qvalues as _calculate_qvalues
from .nominal import map_nominal as _map_nominal, map_nominal_loci as _map_nominal_loci
from .permutations import map_permutations as _map_permutations
from .independent import map_independent as _map_independent
from .conditional import map_conditional_dosage as _map_conditional_dosage
from .postproc import get_significant_pairs as _get_significant_pairs, pair_pval_column_of

__all__ = [
    "CisMapper",
]

class CisMapper:
    """
    Thin convenience wrapper that delegates to the functional APIs:
      - map_nominal
      - map_permutations
      - map_independent
      - map_conditional_dosage
    """

    def __init__(
            self,
            genotype_df: pd.DataFrame,
            variant_df: pd.DataFrame,
            phenotype_df: pd.DataFrame,
            phenotype_pos_df: pd.DataFrame,
            covariates_df: Optional[pd.DataFrame] = None,
            group_s: Optional[pd.Series] = None,
            haplotypes: Optional[object] = None,
            loci_df: Optional[pd.DataFrame] = None,
            device: str = "auto",
            window: int = 1_000_000,
            maf_threshold: float = 0.0,
            out_dir: str = "./",
            out_prefix: str = "cis_nominal",
            compression: str = "snappy",
            return_df: bool = False,
            tensorqtl_flavor: bool = False,
            logger: Optional[SimpleLogger] = None,
            verbose: bool = True,
    ):
        # Store inputs (no IG construction or residualization here)
        self.genotype_df = genotype_df
        self.variant_df = variant_df
        self.phenotype_df = phenotype_df
        self.phenotype_pos_df = phenotype_pos_df
        self.covariates_df = covariates_df
        self.group_s = group_s
        self.haplotypes = haplotypes
        self.loci_df = loci_df

        self.device = pick_device(device)
        self.window = window
        self.maf_threshold = maf_threshold
        self.out_dir = out_dir
        self.out_prefix = out_prefix
        self.compression = compression
        self.return_df = return_df
        self.tensorqtl_flavor = tensorqtl_flavor

        self.logger = logger or SimpleLogger(verbose=verbose, timestamps=True)

    # ----------------------------
    # Delegating methods
    # ----------------------------
    def map_nominal(self, nperm: Optional[int] = None,
                    maf_threshold: Optional[float] = None,
                    ancestry_model: str = "main",
                    interaction_covariate: Optional[object] = None,
                    min_ancestry_ac: float = 0.0) -> pd.DataFrame:
        mt = self.maf_threshold if maf_threshold is None else maf_threshold
        return _map_nominal(
            genotype_df=self.genotype_df,
            variant_df=self.variant_df,
            phenotype_df=self.phenotype_df,
            phenotype_pos_df=self.phenotype_pos_df,
            covariates_df=self.covariates_df,
            haplotypes=self.haplotypes,
            loci_df=self.loci_df,
            group_s=self.group_s,
            maf_threshold=mt,
            window=self.window,
            nperm=nperm,
            device=self.device,
            out_dir=self.out_dir,
            out_prefix=self.out_prefix,
            compression=self.compression,
            return_df=self.return_df,
            logger=self.logger,
            tensorqtl_flavor=self.tensorqtl_flavor,
            verbose=getattr(self.logger, "verbose", True),
            ancestry_model=ancestry_model,
            interaction_covariate=interaction_covariate,
            min_ancestry_ac=min_ancestry_ac,
        )

    def map_nominal_loci(self, locus_df: pd.DataFrame, **kwargs) -> pd.DataFrame:
        """Nominal scan restricted to the loci in ``locus_df`` (see :func:`map_nominal_loci`)."""
        kwargs.setdefault("maf_threshold", self.maf_threshold)
        kwargs.setdefault("window", self.window)
        kwargs.setdefault("device", self.device)
        kwargs.setdefault("logger", self.logger)
        kwargs.setdefault("tensorqtl_flavor", self.tensorqtl_flavor)
        kwargs.setdefault("haplotypes", self.haplotypes)
        kwargs.setdefault("loci_df", self.loci_df)
        return _map_nominal_loci(
            locus_df,
            genotype_df=self.genotype_df,
            variant_df=self.variant_df,
            phenotype_df=self.phenotype_df,
            covariates_df=self.covariates_df,
            **kwargs,
        )

    def map_permutations(
            self, nperm: int = 10_000, beta_approx: bool = True,
            perm_chunk: int = 4096, maf_threshold: Optional[float] = None,
            seed: Optional[int] = None,
            ancestry_model: str = "main",
            interaction_covariate: Optional[object] = None,
            paired_covariate_df: Optional[pd.DataFrame] = None,
            min_ancestry_ac: float = 0.0,
            ld_aware: bool = False,
            ld_aware_opts: Optional[dict] = None,
            lead_selection: str = "joint",
            pval_fit_method: Optional[str] = None,
            return_null_summary: bool = False,
            perm_indices_mode: str | None = "shared",
    ) -> pd.DataFrame:
        mt = self.maf_threshold if maf_threshold is None else maf_threshold
        return _map_permutations(
            genotype_df=self.genotype_df,
            variant_df=self.variant_df,
            phenotype_df=self.phenotype_df,
            phenotype_pos_df=self.phenotype_pos_df,
            covariates_df=self.covariates_df,
            haplotypes=self.haplotypes,
            loci_df=self.loci_df,
            group_s=self.group_s,
            maf_threshold=mt,
            window=self.window,
            nperm=nperm,
            device=self.device,
            beta_approx=beta_approx,
            perm_chunk=perm_chunk,
            seed=seed,
            logger=self.logger,
            tensorqtl_flavor=self.tensorqtl_flavor,
            verbose=getattr(self.logger, "verbose", True),
            ancestry_model=ancestry_model,
            interaction_covariate=interaction_covariate,
            paired_covariate_df=paired_covariate_df,
            min_ancestry_ac=min_ancestry_ac,
            ld_aware=ld_aware,
            ld_aware_opts=ld_aware_opts,
            lead_selection=lead_selection,
            pval_fit_method=pval_fit_method,
            return_null_summary=return_null_summary,
            perm_indices_mode=perm_indices_mode,
        )

    def map_independent(
            self, cis_df: pd.DataFrame, fdr: float = 0.05, fdr_col: str = "qval",
            nperm: int = 10_000, perm_chunk: int = 4096,
            random_tiebreak: bool = False, missing_val: float = -9.0,
            beta_approx: bool = True, seed: Optional[int] = None,
            maf_threshold: Optional[float] = None,
            ancestry_model: str = "main",
            interaction_covariate: Optional[object] = None,
            paired_covariate_df: Optional[pd.DataFrame] = None,
            perm_indices_mode: str | None = "shared",
    ) -> pd.DataFrame:
        mt = self.maf_threshold if maf_threshold is None else maf_threshold
        return _map_independent(
            genotype_df=self.genotype_df,
            variant_df=self.variant_df,
            cis_df=cis_df,
            phenotype_df=self.phenotype_df, # independent expects RAW
            phenotype_pos_df=self.phenotype_pos_df,
            covariates_df=self.covariates_df,
            haplotypes=self.haplotypes,
            loci_df=self.loci_df,
            group_s=self.group_s,
            maf_threshold=mt,
            fdr=fdr,
            fdr_col=fdr_col,
            nperm=nperm,
            window=self.window,
            missing=missing_val,
            random_tiebreak=random_tiebreak,
            device=self.device,
            beta_approx=beta_approx,
            perm_chunk=perm_chunk,
            seed=seed,
            logger=self.logger,
            tensorqtl_flavor=self.tensorqtl_flavor,
            verbose=getattr(self.logger, "verbose", True),
            ancestry_model=ancestry_model,
            interaction_covariate=interaction_covariate,
            paired_covariate_df=paired_covariate_df,
            perm_indices_mode=perm_indices_mode,
        )

    def map_conditional_dosage(
            self, signals_df: pd.DataFrame, *,
            condition_on: str = "genotype",
            min_ancestry_ac: float = 0.0,
    ) -> pd.DataFrame:
        """Ancestry-specific effects at already-selected signals; see
        :func:`localqtl.cis.map_conditional_dosage`."""
        return _map_conditional_dosage(
            genotype_df=self.genotype_df,
            variant_df=self.variant_df,
            phenotype_df=self.phenotype_df,
            phenotype_pos_df=self.phenotype_pos_df,
            signals_df=signals_df,
            haplotypes=self.haplotypes,
            covariates_df=self.covariates_df,
            loci_df=self.loci_df,
            condition_on=condition_on,
            min_ancestry_ac=min_ancestry_ac,
            device=self.device,
            tensorqtl_flavor=self.tensorqtl_flavor,
            logger=self.logger,
            verbose=getattr(self.logger, "verbose", True),
        )

    def calculate_qvalues(
            self, perm_df: pd.DataFrame, fdr: float = 0.05,
            qvalue_lambda: Optional[float] = None,
            null_summary: Optional[pd.DataFrame] = None,
    ) -> pd.DataFrame:
        """Annotate permutation results with q-values via :func:`calculate_qvalues`; ``null_summary`` (the second
        element of ``map_permutations(..., return_null_summary=True)``) gives the empirical nominal thresholds."""
        return _calculate_qvalues(
            perm_df, fdr=fdr,
            qvalue_lambda=qvalue_lambda,
            logger=self.logger,
            null_summary=null_summary,
        )

    def get_significant_pairs(
            self,
            res_df: pd.DataFrame,
            nominal_files: Optional[Union[str, Mapping[str, str]]] = None,
            group_s: Optional[pd.Series] = None,
            fdr: float = 0.05,
            columns: Optional[Sequence[str]] = None,
            pair_pval_col: Optional[str] = None,
    ) -> pd.DataFrame:
        """Thin wrapper around :func:`get_significant_pairs` using stored configuration.  ``pair_pval_col``
        defaults to the statistic the permutation table was derived from: ``pval_joint`` for a dosage
        scan (rows carrying ``fstat_joint``), else ``pval_nominal``."""
        gs = self.group_s if group_s is None else group_s
        if pair_pval_col is None:
            pair_pval_col = pair_pval_column_of(res_df)
        if nominal_files is None:
            out_dir = self.out_dir.rstrip("/")
            if not out_dir:
                out_dir = "."
            nominal_files = f"{out_dir}/{self.out_prefix}*.parquet"
        return _get_significant_pairs(
            res_df=res_df,
            nominal_files=nominal_files,
            group_s=gs,
            fdr=fdr,
            columns=columns,
            logger=self.logger,
            pair_pval_col=pair_pval_col,
        )
