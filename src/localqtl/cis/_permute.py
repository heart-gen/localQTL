from __future__ import annotations

from dataclasses import dataclass
from typing import Generator, Iterable

import torch

from ..utils import subseed
from ..regression_kernels import (
    run_batch_regression_with_permutations,
    prep_ctx_for_perm,
    perm_chunk_r2,
)

__all__ = [
    "PermutationStream",
    "SharedPermutations",
    "PERM_INDICES_MODES",
    "DEFAULT_PERM_INDICES_MODE",
    "resolve_perm_indices_mode",
    "perm_chunk_generator",
    "compute_perm_r2_max",
]

# per-phenotype streams ("generator", "cpu_pinned", "gpu") and the run-wide set ("shared")
PERM_INDICES_MODES = ("generator", "cpu_pinned", "gpu", "shared")
# what map_permutations / map_independent use when the caller names no mode
DEFAULT_PERM_INDICES_MODE = "shared"


def _combine_seed(seed: int | None, key: str | int | None) -> int | None:
    if seed is None:
        return None
    if key is None:
        return int(seed)
    return subseed(int(seed), key)


class SharedPermutations:
    """
    One set of sample permutations for a whole run (``perm_indices_mode="shared"``).

    Every phenotype (and every group) is permuted with the same index matrix, row ``i`` being
    permutation ``i``, which is tensorQTL's design: the permutations are drawn once instead of
    once per phenotype, so their cost no longer scales with the number of phenotypes.  Each
    phenotype's permutation p-value is as valid as with its own stream; what changes is that
    the Monte Carlo error of the p-values is shared across phenotypes instead of independent.
    The rows are drawn on the host from one seeded generator, in order, so they do not depend
    on the device, on the chunk size, or on how many are asked for at a time.
    """

    def __init__(self, n_samples: int, seed: int | None, device: torch.device | str, nperm: int = 0):
        self.n_samples = int(n_samples)
        self.seed = None if seed is None else int(seed)
        self.device = torch.device(device)
        self._gen = torch.Generator(device="cpu")
        if self.seed is not None:
            self._gen.manual_seed(self.seed)
        self._idx = torch.empty((0, self.n_samples), dtype=torch.long, device=self.device)
        self.take(0, int(nperm))

    def __len__(self) -> int:
        return int(self._idx.shape[0])

    def take(self, start: int, count: int) -> torch.Tensor:
        """Rows ``start .. start + count`` of the set, ``(count, n_samples)`` on the device (a view: not to be written)."""
        need = int(start) + int(count)
        have = int(self._idx.shape[0])
        if need > have:
            rows = torch.stack([torch.randperm(self.n_samples, generator=self._gen) for _ in range(need - have)], dim=0)
            self._idx = torch.cat([self._idx, rows.to(self.device)], dim=0)
        return self._idx[int(start):need]


def resolve_perm_indices_mode(mode, n_samples: int | None = None, nperm: int = 0, seed: int | None = None,
                              device: torch.device | str = "cpu"):
    """
    Normalise ``perm_indices_mode``.  The per-phenotype modes come back as their name (an
    unknown name as ``"generator"``, as before).  ``"shared"`` comes back as the run's
    :class:`SharedPermutations`, built here from ``n_samples``, ``seed`` and ``device``; it is
    passed wherever a mode is and :class:`PermutationStream` reads its rows.  A
    :class:`SharedPermutations` is returned as it is.

    ``None`` is the default: :data:`DEFAULT_PERM_INDICES_MODE` (``"shared"``) where the run is
    known (``n_samples`` given, as map_permutations / map_independent call this), and a
    per-phenotype stream (``"generator"``) where it is not, since a shared set belongs to a run.
    """
    if isinstance(mode, SharedPermutations):
        return mode
    if mode is None or mode == "":
        mode = DEFAULT_PERM_INDICES_MODE if n_samples is not None else "generator"
    mode = mode.lower()
    if mode == "shared":
        if n_samples is None:
            raise ValueError("perm_indices_mode='shared' is resolved by map_permutations / map_independent, "
                             "which know the samples; pass a SharedPermutations here.")
        return SharedPermutations(n_samples, seed, device, nperm=nperm)
    return mode if mode in PERM_INDICES_MODES else "generator"


@dataclass
class PermutationStream:
    """
    Stateful permutation chunk generator living on the requested device.

    ``mode`` names how a phenotype's own permutations are drawn (``"generator"``,
    ``"cpu_pinned"``, ``"gpu"``; seeded by ``seed``) or is the run's
    :class:`SharedPermutations`, whose rows the stream then hands out in order (``seed`` is
    not used: every stream of the run sees the same permutations).
    """

    n_samples: int
    nperm: int
    device: torch.device
    chunk_size: int
    seed: int | None = None
    mode: object = "generator"

    def __post_init__(self) -> None:
        self.n_samples = int(self.n_samples)
        self.nperm = int(self.nperm)
        self.chunk_size = max(1, int(self.chunk_size))
        self._shared: SharedPermutations | None = None
        if isinstance(self.mode, SharedPermutations):
            self._shared = self.mode
            if self._shared.n_samples != self.n_samples:
                raise ValueError(f"shared permutations are of {self._shared.n_samples} samples, the stream of {self.n_samples}")
            self.mode = "shared"
        self.mode = (self.mode or "generator").lower()
        if self.mode == "shared" and self._shared is None:
            raise ValueError("mode='shared' needs the run's SharedPermutations (resolve_perm_indices_mode).")
        if self.mode not in PERM_INDICES_MODES:
            self.mode = "generator"

        self._generated = 0
        self._cpu_gen = torch.Generator(device="cpu")
        if self.seed is not None:
            self._cpu_gen.manual_seed(self.seed)

        self._gpu_gen: torch.Generator | None = None
        if self.mode == "gpu" and self.device.type == "cuda":
            self._gpu_gen = torch.Generator(device=self.device)
            if self.seed is not None:
                self._gpu_gen.manual_seed(self.seed)

    @property
    def generated(self) -> int:
        return self._generated

    @property
    def remaining(self) -> int:
        return max(self.nperm - self._generated, 0)

    def reset(self) -> None:
        """Reset the internal generator to the initial seed."""
        self._generated = 0
        if self.seed is not None:
            self._cpu_gen.manual_seed(self.seed)
            if self._gpu_gen is not None:
                self._gpu_gen.manual_seed(self.seed)

    def _generate_cpu_chunk(self, count: int) -> torch.Tensor:
        rows = [torch.randperm(self.n_samples, generator=self._cpu_gen) for _ in range(count)]
        chunk = torch.stack(rows, dim=0)
        if self.mode == "cpu_pinned":
            chunk = chunk.pin_memory()
        if self.device.type != "cpu":
            chunk = chunk.to(self.device, non_blocking=True)
        return chunk

    def _generate_gpu_chunk(self, count: int) -> torch.Tensor:
        if self._gpu_gen is None:
            return self._generate_cpu_chunk(count)
        rows = [
            torch.randperm(self.n_samples, generator=self._gpu_gen, device=self.device)
            for _ in range(count)
        ]
        return torch.stack(rows, dim=0)

    def next_chunk(self, limit: int | None = None) -> torch.Tensor | None:
        if self._generated >= self.nperm:
            return None

        target = self.nperm - self._generated
        if limit is not None:
            target = min(target, int(limit))
        count = min(self.chunk_size, target)
        if count <= 0:
            return None

        if self._shared is not None:
            chunk = self._shared.take(self._generated, count)
            if chunk.device != torch.device(self.device):
                chunk = chunk.to(self.device)
        elif self.mode == "gpu" and self.device.type == "cuda":
            chunk = self._generate_gpu_chunk(count)
        else:
            chunk = self._generate_cpu_chunk(count)

        self._generated += int(chunk.shape[0])
        return chunk

    def iter_chunks(self, limit: int | None = None) -> Iterable[torch.Tensor]:
        produced = 0
        while True:
            if limit is not None and produced >= limit:
                break
            remaining = None if limit is None else limit - produced
            chunk = self.next_chunk(remaining)
            if chunk is None:
                break
            produced += int(chunk.shape[0])
            yield chunk


def perm_chunk_generator(
        n_samples: int, nperm: int, chunk_size: int, seed: int | None, key: str | None,
        device: torch.device, mode: str = "generator") -> Generator[torch.Tensor, None, None]:
    """Convenience generator yielding permutation index chunks on demand."""
    stream = PermutationStream(
        n_samples=n_samples,
        nperm=nperm,
        device=device,
        chunk_size=chunk_size,
        seed=_combine_seed(seed, key),
        mode=mode,
    )
    for chunk in stream.iter_chunks():
        yield chunk


def projectors_of(*rezs) -> list[torch.Tensor]:
    """The orthonormal covariate bases (``Residualizer.Q_t``) of the residualizers in scope, skipping
    empty ones; passed to :func:`freedman_lane` so permuted phenotypes are re-residualised."""
    out = []
    for rez in rezs:
        Q = getattr(rez, "Q_t", None)
        if Q is not None and Q.numel() > 0:
            out.append(Q)
    return out


def perm_source(y_raw: torch.Tensor | None, tensorqtl_flavor: bool) -> torch.Tensor | None:
    """
    What a permutation scan permutes.  ``None`` (the default, Freedman & Lane 1983): the caller
    permutes the covariate residual and :func:`freedman_lane` re-residualises it, ``M P M y``.
    With ``tensorqtl_flavor`` the centred *raw* phenotype is returned: it is permuted and
    residualised once, ``M P y``, which is what tensorQTL's ``map_cis`` / ``map_independent`` do
    (``calculate_cis_permutations`` permutes ``phenotype_t`` and ``calculate_corr`` residualises
    the permuted copies).  The two schemes are both valid under exchangeability but give
    different null maxima (about 5% more eGenes under ``M P M y`` with 24 covariates and 207
    samples), so drop-in parity with tensorQTL needs its scheme.  ``y_raw`` is ``(n,)`` or
    ``(m, n)``; centring commutes with permutation and the bases in ``projectors`` are
    orthogonal to the constant vector, so centring once here is exact.
    """
    if not tensorqtl_flavor or y_raw is None:
        return None
    return y_raw - y_raw.mean(dim=-1, keepdim=True)


@torch.no_grad()
def freedman_lane(y_perm: torch.Tensor, projectors) -> torch.Tensor:
    """
    Re-residualise permuted phenotypes (Freedman & Lane 1983): ``y_perm`` holds covariate
    residuals whose sample order was permuted, which moves them out of the covariate-orthogonal
    subspace; projecting them back (``M P M y``) keeps the null statistic on the ``n - k - 1``
    residual degrees of freedom the observed statistic has.  Permuting residuals without this
    step makes the permutation p-values anti-conservative in proportion to the number of
    covariates (localQTL <= 0.4.0).  ``y_perm`` is ``(n, chunk)``; ``projectors`` are ``(n, k)``
    orthonormal bases, applied in order.
    """
    if not projectors:
        return y_perm
    for Q in projectors:
        Q = Q.to(device=y_perm.device, dtype=y_perm.dtype)
        y_perm = y_perm - Q @ (Q.transpose(0, 1) @ y_perm)
    return y_perm


@torch.no_grad()
def compute_perm_r2_max(
        y_resid: torch.Tensor,
        G_resid: torch.Tensor,
        H_resid: torch.Tensor | None,
        k_eff: int,
        perm_stream: PermutationStream,
        max_permutations: int | None = None,
        return_nominal: bool = False,
        mixed_precision: str | None = None,
        projectors=None,
        y_source: torch.Tensor | None = None,
) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
    ]:
    """Run chunked permutations from a stream, optionally returning nominal stats and r².

    ``projectors`` (the covariate bases of the residualizers in scope) re-residualise every
    permuted phenotype chunk (:func:`freedman_lane`).  ``y_source`` is the vector whose sample
    order is permuted: ``None`` permutes ``y_resid`` (Freedman-Lane, ``M P M y``); the centred raw
    phenotype from :func:`perm_source` gives tensorQTL's ``M P y``.  The nominal statistics
    always come from ``y_resid``.

    With ``H_resid``, ``G_resid`` may be ``(m, n, q)``: ``q`` columns tested one at a time
    against the same nuisance columns in a single pass over the permutations (the ancestries of
    the interaction model).  The nominal statistics and ``r2_nominal`` are then ``(m, q)`` and
    each permutation's value is the maximum over variants and columns."""
    device = y_resid.device
    device_str = device.type if isinstance(device, torch.device) else str(device)
    y_resid = y_resid.contiguous()
    src = y_resid if y_source is None else y_source.to(device=device, dtype=y_resid.dtype).contiguous()
    if src.shape != y_resid.shape:
        raise ValueError(f"y_source shape {tuple(src.shape)} does not match y_resid {tuple(y_resid.shape)}")
    G_resid = G_resid.contiguous()
    if H_resid is not None:
        H_resid = H_resid.contiguous()

    remaining = perm_stream.remaining
    if remaining == 0:
        empty = torch.empty((0,), device=device, dtype=torch.float32)
        return (None, None, None, None, empty)

    target = remaining if max_permutations is None else min(remaining, int(max_permutations))
    if target <= 0:
        empty = torch.empty((0,), device=device, dtype=torch.float32)
        return (None, None, None, None, empty)

    n_samples = y_resid.shape[0]
    r2_perm_max = torch.empty((target,), device=device, dtype=torch.float32)
    offset = 0

    nominal_b = nominal_s = nominal_t = r2_nominal = None

    if H_resid is None:
        if return_nominal:
            nominal_b, nominal_s, nominal_t, _ = run_batch_regression_with_permutations(
                y=y_resid, G=G_resid, H=None, y_perm=None, k_eff=k_eff,
                device=device_str,
                mixed_precision=mixed_precision,
            )
            tvals = nominal_t[:, 0].double()
            t2 = tvals.pow(2)
            dof = max(n_samples - 1 - int(k_eff), 1)
            r2_nominal = (t2 / (t2 + float(dof))).to(torch.float32)

        for sel in perm_stream.iter_chunks(target):
            chunk = sel.shape[0]
            flat = sel.reshape(-1)
            y_perm = freedman_lane(src.index_select(0, flat).view(chunk, n_samples).transpose(0, 1), projectors)
            _, _, _, r2_block = run_batch_regression_with_permutations(
                y=y_resid, G=G_resid, H=None, y_perm=y_perm, k_eff=k_eff,
                device=device_str,
                mixed_precision=mixed_precision,
            )
            r2_perm_max[offset:offset + chunk] = r2_block.to(torch.float32)
            offset += chunk

    else:
        ctx, b_nom, s_nom, t_nom = prep_ctx_for_perm(
            y_resid, G_resid, H_resid, k_eff, mixed_precision=mixed_precision,
        )
        if return_nominal:
            nominal_b, nominal_s, nominal_t = b_nom, s_nom, t_nom
            tvals = (nominal_t if G_resid.dim() == 3 else nominal_t[:, 0]).double()
            t2 = tvals.pow(2)
            dof = ctx.get("dof", max(n_samples - 1 - int(k_eff), 1))
            r2_nominal = (t2 / (t2 + float(dof))).to(torch.float32)

        for sel in perm_stream.iter_chunks(target):
            chunk = sel.shape[0]
            flat = sel.reshape(-1)
            y_perm = freedman_lane(src.index_select(0, flat).view(chunk, n_samples).transpose(0, 1), projectors)
            r2_block = perm_chunk_r2(
                ctx, H_resid, G_resid, y_perm, mixed_precision=mixed_precision
            )
            r2_perm_max[offset:offset + chunk] = r2_block.to(torch.float32)
            offset += chunk

    if offset < target:
        r2_perm_max = r2_perm_max[:offset]

    return nominal_b, nominal_s, nominal_t, r2_nominal, r2_perm_max
