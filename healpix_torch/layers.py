"""
HEALPix layers with per-sample pixel indices.

All four modules — HealpixConv2d, HealpixPool, HealpixUnpool, HealpixPatchEmbed —
take their pixel index arrays as part of the forward pass rather than at
construction time. This supports the use case where every dataset sample has
a different set of observed pixels (but always the same number of pixels).

Conventions
-----------
* NESTED ordering everywhere. Pool, unpool, and patch use the
  parent_id == child_id // 4 relationship, which only holds in NESTED.
* Pixel index arrays follow the input vector order:
      x.shape == (B, C, n_pix)
      x[b, c, i] is the value at HEALPix pixel pixel_indices[b, i]
  for batched (B, n_pix) index tensors, or pixel_indices[i] for a single
  (n_pix,) tensor that's broadcast across the batch.
* Index helpers (`coarsen_indices`, `refine_indices`) are batched too.

Memory note for HealpixConv2d
-----------------------------
The convolution requires HEALPix neighbor geometry, which isn't derivable
from index arithmetic alone. To avoid calling healpy per forward pass,
the module precomputes a full-sky neighbor table of shape (npix, 8) at
construction. Memory cost: 64 * npix bytes. At nside=1024 this is ~800 MB;
at nside=2048 it's 3.2 GB. For higher resolutions, see the
`precompute_neighbors=False` option which falls back to a CPU healpy call
per batch.
"""

from __future__ import annotations
import numpy as np
import torch
import torch.nn as nn
import healpy as hp


# ---------------------------------------------------------------------------
# Index helpers (batched, pure tensor)
# ---------------------------------------------------------------------------
def coarsen_indices(fine_pixel_indices: torch.Tensor) -> torch.Tensor:
    """
    Compute coarse-nside pixel indices from fine ones (NESTED).

    A coarse pixel is included iff at least one of its 4 children is present.
    Result is sorted ascending along the last dim.

    Per the design contract, all samples in the batch must produce the same
    number of coarse indices. This holds when the input has the same number
    of distinct parents per sample, which is the responsibility of the caller
    (typically by construction of the dataset).

    Parameters
    ----------
    fine_pixel_indices : (..., n_fine) int tensor

    Returns
    -------
    (..., n_coarse) int tensor
    """
    parents = fine_pixel_indices // 4
    if parents.dim() == 1:
        return torch.unique(parents, sorted=True)
    # Batched: torch.unique with dim=-1 returns sorted unique per row.
    # We sort + dedupe manually since `torch.unique(..., dim=-1)` doesn't
    # operate row-wise the way we want.
    sorted_parents, _ = torch.sort(parents, dim=-1)
    diff = torch.ones_like(sorted_parents, dtype=torch.bool)
    diff[..., 1:] = sorted_parents[..., 1:] != sorted_parents[..., :-1]
    counts = diff.sum(dim=-1)
    if not torch.all(counts == counts[0]):
        raise ValueError(
            "coarsen_indices: samples in batch have different numbers of unique "
            f"parents (counts: {counts.tolist()}). All samples must produce the "
            "same n_coarse for batched processing."
        )
    n_coarse = int(counts[0].item())
    # Gather the deduped values: for each row, take entries where diff=True,
    # in order. Use cumsum trick.
    # cumsum gives 1, 1, 2, 2, 3 etc. — we want positions 0..n_coarse-1.
    # Easier: since all rows have same count, just stack the masked values.
    out_shape = sorted_parents.shape[:-1] + (n_coarse,)
    out = sorted_parents[diff].view(*out_shape)
    return out


def refine_indices(coarse_pixel_indices: torch.Tensor) -> torch.Tensor:
    """
    Compute fine-nside pixel indices from coarse ones (NESTED).

    Returns all 4 children of every coarse pixel, sorted ascending if the
    input is sorted ascending.

    Parameters
    ----------
    coarse_pixel_indices : (..., n_coarse) int tensor
    """
    children = (coarse_pixel_indices.unsqueeze(-1) * 4
                + torch.arange(4, device=coarse_pixel_indices.device,
                               dtype=coarse_pixel_indices.dtype))
    out = children.flatten(-2, -1)
    # If input was sorted, output is too. Sort defensively otherwise.
    if coarse_pixel_indices.dim() >= 1:
        first = coarse_pixel_indices.flatten(0, -2) if coarse_pixel_indices.dim() > 1 \
                else coarse_pixel_indices
        if not torch.all(first[..., 1:] >= first[..., :-1]):
            out, _ = torch.sort(out, dim=-1)
    return out


# ---------------------------------------------------------------------------
# Internal: batched lookup of full-sky pixel ids -> positions in pixel_indices
# ---------------------------------------------------------------------------
def _batched_lookup(
    queries: torch.Tensor,         # (B, ..., M) full-sky ids; -1 = sentinel
    sorted_keys: torch.Tensor,     # (B, n_pix) sorted pixel_indices per sample
    sort_perm: torch.Tensor,       # (B, n_pix) inverse permutation: position
                                   # in original pixel_indices of sorted_keys[b, i]
) -> torch.Tensor:
    """
    For each query id in `queries`, return its position in the original
    (unsorted) pixel_indices array. Returns -1 if the id is missing or if
    the query was -1 (sentinel for non-existent neighbor).

    Implementation: torch.searchsorted on the per-batch sorted keys, then
    verify the hit and translate sorted-position back to original-position
    via `sort_perm`.
    """
    B = sorted_keys.shape[0]
    n_pix = sorted_keys.shape[-1]
    orig_shape = queries.shape          # (B, ..., M)
    flat = queries.reshape(B, -1)        # (B, Q)
    # searchsorted requires non-negative; clamp -1 sentinels temporarily.
    safe_q = flat.clamp(min=0)
    pos = torch.searchsorted(sorted_keys, safe_q)
    pos = pos.clamp(max=n_pix - 1)
    # Hit check.
    found = torch.gather(sorted_keys, 1, pos)
    hit = (found == flat) & (flat >= 0)
    # Translate to original positions.
    local = torch.gather(sort_perm, 1, pos)
    out = torch.where(hit, local, torch.full_like(local, -1))
    return out.reshape(orig_shape)


def _sort_indices(pixel_indices: torch.Tensor):
    """Sort pixel_indices along last dim and return (sorted, inverse-perm)."""
    if pixel_indices.dim() == 1:
        pixel_indices = pixel_indices.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False
    sorted_keys, sort_perm = torch.sort(pixel_indices, dim=-1)
    if squeeze:
        return sorted_keys.squeeze(0), sort_perm.squeeze(0)
    return sorted_keys, sort_perm


def _check_pixel_index_dtype(t: torch.Tensor, name: str) -> None:
    """
    HEALPix pixel ids are integers. Float tensors silently lose precision
    above 2^24 (~16M) for float32 — at nside >= 1024 (npix >= 12M) this
    causes wrong floor-divides, sort orders, and neighbor lookups.
    Reject floats explicitly so users get a clear message instead of
    nonsense outputs.
    """
    if not (t.dtype == torch.long or t.dtype == torch.int32 or t.dtype == torch.int64):
        raise TypeError(
            f"{name} must be an integer tensor (got dtype {t.dtype}). "
            "HEALPix pixel ids are integers; float dtypes silently lose "
            "precision at high nside. Use torch.from_numpy(arr).long() or "
            "torch.tensor(arr, dtype=torch.long) — NOT torch.Tensor(arr), "
            "which casts to float."
        )


# ---------------------------------------------------------------------------
# Convolution
# ---------------------------------------------------------------------------
class HealpixConv2d(nn.Module):
    """
    Conv2d-equivalent for HEALPix maps with per-sample pixel indices.

    Parameters
    ----------
    in_channels, out_channels : int
    nside : int
        HEALPix nside. Power of 2.
    n_pix : int
        Number of pixels per sample. Must be the same across the batch.
    kernel_size : {1, 2}
        1 -> 9-tap kernel, 2 -> 25-tap kernel.
    nest : bool
        Must be True for now (other modules in this file assume it).
    bias : bool
    renormalize : bool
        If True (default), boundary pixels with missing neighbors are
        renormalized so they aren't attenuated.
    precompute_neighbors : {True, False, "auto"}
        Strategy for the (npix, 8) neighbor lookup:
          * True  : always materialize the full-sky neighbor table on the
                    module's device. Memory cost: 64 * npix bytes per ring
                    (so ~64 * npix for k=1, ~192 * npix for k=2). Fast on
                    GPU; slow on CPU because cache misses dominate.
          * False : never materialize; call healpy on CPU per forward pass.
                    No fixed memory. Fast on CPU, slow on GPU (CPU<->GPU
                    roundtrip on every step).
          * "auto" (default): pick at first forward pass based on the
                    module's device and the table's memory cost. CPU ->
                    False. GPU with table <= `precompute_max_bytes` -> True.
                    GPU with table too large -> False (warns once).
        kernel_size=2 is only supported when precomputation is on (the
        outer ring needs a build step that's prohibitively expensive to
        do per-batch).
    precompute_max_bytes : int
        Memory cap for "auto" mode on GPU. Default 1 GiB.

    Forward signature
    -----------------
    conv(x, pixel_indices)
        x : (B, in_channels, n_pix)
        pixel_indices : (B, n_pix) or (n_pix,) int tensor of HEALPix ids
    Returns: (B, out_channels, n_pix)
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        nside: int,
        n_pix: int,
        kernel_size: int = 1,
        nest: bool = True,
        bias: bool = True,
        renormalize: bool = True,
        precompute_neighbors: bool | str = "auto",
        precompute_max_bytes: int = 1 << 30,   # 1 GiB
    ):
        super().__init__()
        if not nest:
            raise NotImplementedError("Only NESTED ordering is supported.")
        if kernel_size not in (1, 2):
            raise ValueError("kernel_size must be 1 or 2")
        if precompute_neighbors not in (True, False, "auto"):
            raise ValueError(
                "precompute_neighbors must be True, False, or 'auto'"
            )
        if precompute_neighbors is False and kernel_size == 2:
            raise NotImplementedError(
                "kernel_size=2 requires precompute_neighbors != False"
            )

        self.in_channels = in_channels
        self.out_channels = out_channels
        self.nside = nside
        self.n_pix = n_pix
        self.kernel_size = kernel_size
        self.renormalize = renormalize
        self.precompute_neighbors = precompute_neighbors
        self.precompute_max_bytes = int(precompute_max_bytes)
        self.K = 9 if kernel_size == 1 else 25

        # Strategy is resolved lazily on first forward pass — at construction
        # time we don't yet know the device.
        self._strategy_resolved = False
        self._use_precomputed = False
        self._full_inner: torch.Tensor | None = None
        self._full_outer: torch.Tensor | None = None

        self.weight = nn.Parameter(torch.empty(out_channels, in_channels, self.K))
        self.bias = nn.Parameter(torch.zeros(out_channels)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    @staticmethod
    def _build_outer_ring(nside, inner):
        """
        Build the deduplicated 16-pixel outer ring per full-sky pixel.

        Vectorized: one bulk healpy call for all grand-neighbors, then
        dedupe via NumPy ops rather than a Python per-pixel loop.
        """
        npix = hp.nside2npix(nside)
        # inner: (npix, 8). Bulk-look-up neighbors of each inner pixel.
        flat_inner = inner.reshape(-1)                          # (npix * 8,)
        # healpy returns -1 for invalid input ids; we feed it -1s for the
        # missing-neighbor slots and propagate them through.
        # To avoid passing -1 to healpy, mask + use 0 as a placeholder, then
        # zero out those rows afterward.
        valid_in = flat_inner >= 0
        safe = np.where(valid_in, flat_inner, 0)
        gn = hp.get_all_neighbours(nside, safe, nest=True).T    # (npix*8, 8)
        gn = gn.reshape(npix, 8, 8)
        # Mark rows where the inner pixel itself was -1: their grand-neighbors
        # are bogus, so set to -1.
        invalid_rows = ~valid_in.reshape(npix, 8)
        gn[invalid_rows] = -1

        # Now we have (npix, 64) candidate grand-neighbors. We need to remove
        # duplicates: the center pixel itself, the 8 inner pixels, and any
        # repeats among the grand-neighbors. The dedup must be PER ROW.
        # Strategy: stack [center, inner, grand_neighbors] -> (npix, 1+8+64)=73,
        # then for each row mark duplicates of an earlier slot as -1, sort
        # so -1s go to the end, and take the first 16 of the remaining ring.

        center = np.arange(npix, dtype=np.int64)[:, None]       # (npix, 1)
        all_cands = np.concatenate(
            [center, inner, gn.reshape(npix, 64)], axis=1
        )                                                       # (npix, 73)

        # Per-row duplicate detection. For each entry, mark it as -1 if it
        # appears at an earlier position in the same row.
        # Sort each row (preserving -1 positions), then any value equal to
        # the previous row entry is a duplicate.
        # We do this on a copy so we don't lose the original ordering.
        cand_for_dedup = all_cands.copy()
        # Sort each row.
        order = np.argsort(cand_for_dedup, axis=1, kind="stable")
        sorted_cands = np.take_along_axis(cand_for_dedup, order, axis=1)
        # Find duplicates: sorted_cands[i] == sorted_cands[i-1].
        is_dup = np.zeros_like(sorted_cands, dtype=bool)
        is_dup[:, 1:] = sorted_cands[:, 1:] == sorted_cands[:, :-1]
        # Scatter the duplicate flags back to original positions.
        dup_flag = np.zeros_like(cand_for_dedup, dtype=bool)
        np.put_along_axis(dup_flag, order, is_dup, axis=1)
        # Mark all duplicates and -1 sentinels as -1 in the candidate array.
        all_cands = np.where(dup_flag | (all_cands < 0), -1, all_cands)

        # Drop the first 9 slots (center + inner) — those aren't part of the
        # outer ring. From the remaining 64 slots, keep the first 16 valid
        # entries per row, padded with -1.
        outer_cands = all_cands[:, 9:]                          # (npix, 64)
        # Push -1s to the end per row by sorting descending (since valid
        # ids are >= 0 and -1 < 0).
        outer_sorted = -np.sort(-outer_cands, axis=1)           # (npix, 64)
        outer = outer_sorted[:, :16].astype(np.int64)
        # Any row with fewer than 16 valid entries already has -1 in the tail.
        return outer

    def _resolve_strategy(self, device: torch.device) -> None:
        """
        Decide on first use whether to precompute the neighbor table.

        - precompute_neighbors=True   -> always precompute.
        - precompute_neighbors=False  -> never precompute (per-batch healpy).
        - precompute_neighbors='auto' -> precompute only on GPU when the
          table fits within precompute_max_bytes.

        If precomputation is chosen, materialize the table(s) here on the
        chosen device. Otherwise leave them as None and the per-batch
        healpy fallback runs on every forward pass.
        """
        if self._strategy_resolved:
            return

        npix = hp.nside2npix(self.nside)
        # 8 inner ring slots per pixel, plus 16 outer slots if k=2, all int64.
        bytes_inner = 8 * 8 * npix
        bytes_outer = 16 * 8 * npix if self.kernel_size == 2 else 0
        total_bytes = bytes_inner + bytes_outer

        is_gpu = device.type == "cuda"
        # kernel_size=2 requires precomputation regardless of device — the
        # outer ring's bulk grand-neighbor build is too expensive to do
        # per batch. We already rejected explicit precompute=False for k=2
        # at construction; here we upgrade 'auto' to True for k=2.
        if self.kernel_size == 2:
            use_precomputed = True
        elif self.precompute_neighbors is True:
            use_precomputed = True
        elif self.precompute_neighbors is False:
            use_precomputed = False
        else:  # auto, kernel_size == 1
            if not is_gpu:
                use_precomputed = False
            elif total_bytes > self.precompute_max_bytes:
                import warnings
                warnings.warn(
                    f"HealpixConv2d on GPU with nside={self.nside} would need "
                    f"{total_bytes/1e9:.2f} GB for the precomputed neighbor "
                    f"table (limit: {self.precompute_max_bytes/1e9:.2f} GB). "
                    "Falling back to per-batch healpy calls — every forward "
                    "pass will incur a CPU<->GPU roundtrip. Increase "
                    "precompute_max_bytes if you have the memory.",
                    RuntimeWarning,
                )
                use_precomputed = False
            else:
                use_precomputed = True

        if use_precomputed:
            inner = hp.get_all_neighbours(
                self.nside, np.arange(npix), nest=True
            ).T.astype(np.int64)
            self._full_inner = torch.from_numpy(inner).to(device)
            if self.kernel_size == 2:
                outer = self._build_outer_ring(self.nside, inner).astype(np.int64)
                self._full_outer = torch.from_numpy(outer).to(device)

        self._use_precomputed = use_precomputed
        self._strategy_resolved = True

    def _get_neighbors(self, pixel_indices: torch.Tensor) -> torch.Tensor:
        """
        For a batch of full-sky pixel ids (B, n_pix), return their full-sky
        neighbor ids of shape (B, n_pix, K). Slot 0 is the center.
        """
        self._resolve_strategy(pixel_indices.device)

        if self._use_precomputed:
            inner = self._full_inner[pixel_indices]   # (B, n_pix, 8)
            center = pixel_indices.unsqueeze(-1)
            if self.kernel_size == 1:
                return torch.cat([center, inner], dim=-1)
            outer = self._full_outer[pixel_indices]   # (B, n_pix, 16)
            return torch.cat([center, inner, outer], dim=-1)

        # Per-batch healpy fallback. kernel_size==2 was rejected at __init__
        # for this path, so we only need the inner ring.
        B, N = pixel_indices.shape
        flat = pixel_indices.detach().cpu().numpy().reshape(-1)
        inner_np = hp.get_all_neighbours(self.nside, flat, nest=True).T  # (B*N, 8)
        inner = torch.from_numpy(inner_np.astype(np.int64)).to(pixel_indices.device)
        inner = inner.reshape(B, N, 8)
        center = pixel_indices.unsqueeze(-1)
        return torch.cat([center, inner], dim=-1)

    def forward(self, x: torch.Tensor, pixel_indices: torch.Tensor) -> torch.Tensor:
        _check_pixel_index_dtype(pixel_indices, "pixel_indices")
        # x: (B, C_in, n_pix); pixel_indices: (B, n_pix) or (n_pix,)
        B, C_in, N = x.shape
        if C_in != self.in_channels or N != self.n_pix:
            raise ValueError(
                f"expected (B, {self.in_channels}, {self.n_pix}), got {tuple(x.shape)}"
            )
        if pixel_indices.dim() == 1:
            pixel_indices = pixel_indices.unsqueeze(0).expand(B, -1).contiguous()
        elif pixel_indices.shape != (B, N):
            raise ValueError(
                f"pixel_indices shape {tuple(pixel_indices.shape)} doesn't match "
                f"x's batch and spatial dims (B={B}, n_pix={N})"
            )

        # Look up the K full-sky neighbor ids for each pixel in the batch.
        full_neigh = self._get_neighbors(pixel_indices)  # (B, n_pix, K)

        # Build per-sample sorted index for fast lookup.
        sorted_keys, sort_perm = _sort_indices(pixel_indices)  # both (B, n_pix)

        # Map full-sky neighbor ids to positions in the input vector.
        local_idx = _batched_lookup(full_neigh, sorted_keys, sort_perm)  # (B, n_pix, K)
        weight_mask = (local_idx >= 0).to(x.dtype)
        safe_idx = local_idx.clamp(min=0)

        # Gather: (B, C_in, n_pix, K)
        idx = safe_idx.unsqueeze(1).expand(B, C_in, -1, -1)
        neighbors = torch.gather(
            x.unsqueeze(-1).expand(-1, -1, -1, self.K), 2, idx
        )
        neighbors = neighbors * weight_mask.unsqueeze(1)

        out = torch.einsum("bcnk,ock->bon", neighbors, self.weight)

        if self.renormalize:
            valid_frac = weight_mask.mean(dim=-1).clamp(min=1e-6)  # (B, n_pix)
            out = out / valid_frac.unsqueeze(1)

        if self.bias is not None:
            out = out + self.bias.view(1, -1, 1)
        return out

    def extra_repr(self) -> str:
        return (
            f"in={self.in_channels}, out={self.out_channels}, nside={self.nside}, "
            f"n_pix={self.n_pix}, K={self.K}, renormalize={self.renormalize}"
        )


# ---------------------------------------------------------------------------
# Pooling
# ---------------------------------------------------------------------------
class HealpixPool(nn.Module):
    """
    Pool from nside -> nside/2 (NESTED). No learnable parameters.

    Forward signature
    -----------------
    pool(x, fine_pixel_indices, coarse_pixel_indices)
        x : (B, C, n_fine)
        fine_pixel_indices : (B, n_fine) or (n_fine,)
        coarse_pixel_indices : (B, n_coarse) or (n_coarse,)
    Returns: (B, C, n_coarse)

    Use coarsen_indices(fine_pixel_indices) to derive coarse indices.
    """

    def __init__(self, n_fine: int, n_coarse: int, mode: str = "mean"):
        super().__init__()
        if mode not in ("mean", "max"):
            raise ValueError("mode must be 'mean' or 'max'")
        self.mode = mode
        self.n_fine = n_fine
        self.n_coarse = n_coarse

    def forward(
        self,
        x: torch.Tensor,
        fine_pixel_indices: torch.Tensor,
        coarse_pixel_indices: torch.Tensor,
    ) -> torch.Tensor:
        _check_pixel_index_dtype(fine_pixel_indices, "fine_pixel_indices")
        _check_pixel_index_dtype(coarse_pixel_indices, "coarse_pixel_indices")
        B, C, N = x.shape
        if N != self.n_fine:
            raise ValueError(f"expected n_fine={self.n_fine}, got {N}")
        if fine_pixel_indices.dim() == 1:
            fine_pixel_indices = fine_pixel_indices.unsqueeze(0).expand(B, -1).contiguous()
        if coarse_pixel_indices.dim() == 1:
            coarse_pixel_indices = coarse_pixel_indices.unsqueeze(0).expand(B, -1).contiguous()
        if coarse_pixel_indices.shape != (B, self.n_coarse):
            raise ValueError(
                f"coarse_pixel_indices shape {tuple(coarse_pixel_indices.shape)} "
                f"!= expected (B={B}, n_coarse={self.n_coarse})"
            )

        # Children of each coarse pixel: (B, n_coarse, 4) full-sky ids.
        children = (coarse_pixel_indices.unsqueeze(-1) * 4
                    + torch.arange(4, device=x.device, dtype=coarse_pixel_indices.dtype))

        # Look up positions in fine_pixel_indices.
        sorted_keys, sort_perm = _sort_indices(fine_pixel_indices)
        child_idx = _batched_lookup(children, sorted_keys, sort_perm)  # (B, n_coarse, 4)
        child_mask = (child_idx >= 0).to(x.dtype)
        safe_idx = child_idx.clamp(min=0)

        # Gather: (B, C, n_coarse, 4)
        idx = safe_idx.unsqueeze(1).expand(B, C, -1, -1)
        children_vals = torch.gather(
            x.unsqueeze(-1).expand(-1, -1, -1, 4), 2, idx
        )

        if self.mode == "mean":
            children_vals = children_vals * child_mask.unsqueeze(1)
            denom = child_mask.sum(dim=-1).clamp(min=1.0).unsqueeze(1)  # (B, 1, n_coarse)
            return children_vals.sum(dim=-1) / denom
        else:  # max
            very_neg = torch.finfo(children_vals.dtype).min
            children_vals = torch.where(
                child_mask.unsqueeze(1).bool(),
                children_vals,
                torch.full_like(children_vals, very_neg),
            )
            return children_vals.max(dim=-1).values

    def extra_repr(self) -> str:
        return f"mode={self.mode}, n_fine={self.n_fine}, n_coarse={self.n_coarse}"


# ---------------------------------------------------------------------------
# Unpooling
# ---------------------------------------------------------------------------
class HealpixUnpool(nn.Module):
    """
    Upsample from nside -> 2*nside (NESTED) by nearest-neighbor.

    Forward signature
    -----------------
    unpool(x, coarse_pixel_indices, fine_pixel_indices)
        x : (B, C, n_coarse)
        coarse_pixel_indices : (B, n_coarse) or (n_coarse,)
        fine_pixel_indices : (B, n_fine) or (n_fine,)
    Returns: (B, C, n_fine)

    Fine pixels with no parent in `coarse_pixel_indices` receive 0.
    """

    def __init__(self, n_coarse: int, n_fine: int):
        super().__init__()
        self.n_coarse = n_coarse
        self.n_fine = n_fine

    def forward(
        self,
        x: torch.Tensor,
        coarse_pixel_indices: torch.Tensor,
        fine_pixel_indices: torch.Tensor,
    ) -> torch.Tensor:
        _check_pixel_index_dtype(coarse_pixel_indices, "coarse_pixel_indices")
        _check_pixel_index_dtype(fine_pixel_indices, "fine_pixel_indices")
        B, C, N = x.shape
        if N != self.n_coarse:
            raise ValueError(f"expected n_coarse={self.n_coarse}, got {N}")
        if coarse_pixel_indices.dim() == 1:
            coarse_pixel_indices = coarse_pixel_indices.unsqueeze(0).expand(B, -1).contiguous()
        if fine_pixel_indices.dim() == 1:
            fine_pixel_indices = fine_pixel_indices.unsqueeze(0).expand(B, -1).contiguous()
        if fine_pixel_indices.shape != (B, self.n_fine):
            raise ValueError(
                f"fine_pixel_indices shape {tuple(fine_pixel_indices.shape)} "
                f"!= expected (B={B}, n_fine={self.n_fine})"
            )

        # For each fine pixel, look up its parent in coarse_pixel_indices.
        parent_full = fine_pixel_indices // 4   # (B, n_fine)
        sorted_keys, sort_perm = _sort_indices(coarse_pixel_indices)
        parent_idx = _batched_lookup(parent_full, sorted_keys, sort_perm)  # (B, n_fine)
        orphan_mask = (parent_idx >= 0).to(x.dtype)
        safe_idx = parent_idx.clamp(min=0)

        # Gather along spatial dim.
        idx = safe_idx.unsqueeze(1).expand(B, C, -1)
        out = torch.gather(x, 2, idx)
        out = out * orphan_mask.unsqueeze(1)
        return out

    def extra_repr(self) -> str:
        return f"n_coarse={self.n_coarse}, n_fine={self.n_fine}"


# ---------------------------------------------------------------------------
# Patch embedding
# ---------------------------------------------------------------------------
class HealpixPatchEmbed(nn.Module):
    """
    Patch-embed a HEALPix map: each coarse pixel becomes a d_model token.

    Parameters
    ----------
    in_channels, d_model : int
    nside_fine : int
    nside_coarse : int
        Must satisfy nside_fine = 2^k * nside_coarse for some k >= 0.
    n_fine, n_patches : int
        Per-sample sizes of the input and output sequences.
    bias : bool
    renormalize : bool

    Forward signature
    -----------------
    embed(x, fine_pixel_indices)
        x : (B, in_channels, n_fine)
        fine_pixel_indices : (B, n_fine) or (n_fine,)
    Returns: (B, n_patches, d_model)

    Coarse pixel indices are derived internally as
        coarsen_indices applied k times to fine_pixel_indices,
    where k = log2(nside_fine / nside_coarse). All samples in the batch
    must yield the same `n_patches`.

    `n_patches` resolution
    ----------------------
    * If passed at construction: validated on every forward pass.
    * If `n_fine` is divisible by `patch_size` and `n_patches` is omitted:
      derived as `n_fine // patch_size` immediately.
    * Otherwise (partial-sky with boundary patches): `n_patches` is locked
      in on the FIRST forward pass to whatever count the data yields, and
      subsequent calls must produce the same count. The locked value is
      stored as a buffer so it survives state_dict save/load.
    """

    def __init__(
        self,
        in_channels: int,
        d_model: int,
        nside_fine: int,
        nside_coarse: int,
        n_fine: int,
        n_patches: int | None = None,
        bias: bool = True,
        renormalize: bool = True,
    ):
        super().__init__()
        if nside_coarse > nside_fine:
            raise ValueError("nside_coarse must be <= nside_fine")
        ratio = nside_fine // nside_coarse
        if ratio * nside_coarse != nside_fine or (ratio & (ratio - 1)) != 0:
            raise ValueError("nside_fine / nside_coarse must be a power of 2")

        self.in_channels = in_channels
        self.d_model = d_model
        self.nside_fine = nside_fine
        self.nside_coarse = nside_coarse
        self.n_fine = n_fine
        self.k = int(np.log2(ratio))
        self.patch_size = 4 ** self.k
        self.renormalize = renormalize

        # Resolve n_patches. Three cases:
        #   1. User passed it -> use as-is, validate on each forward.
        #   2. n_fine is divisible by patch_size -> derive as n_fine // patch_size.
        #   3. Otherwise -> defer to first forward pass.
        # In all cases the resolved value is stored as a buffer (long tensor)
        # so it survives state_dict save/load, and -1 means "not yet locked".
        if n_patches is None and (n_fine % self.patch_size == 0):
            n_patches = n_fine // self.patch_size
        self.register_buffer(
            "_n_patches_buf",
            torch.tensor(-1 if n_patches is None else int(n_patches),
                         dtype=torch.long),
        )

        self.weight = nn.Parameter(
            torch.empty(d_model, in_channels, self.patch_size)
        )
        self.bias = nn.Parameter(torch.zeros(d_model)) if bias else None
        nn.init.kaiming_uniform_(self.weight, a=5 ** 0.5)

    @property
    def n_patches(self) -> int | None:
        """Resolved n_patches, or None if still pending first forward pass."""
        v = int(self._n_patches_buf.item())
        return None if v < 0 else v

    def forward(
        self,
        x: torch.Tensor,
        fine_pixel_indices: torch.Tensor,
    ) -> torch.Tensor:
        _check_pixel_index_dtype(fine_pixel_indices, "fine_pixel_indices")
        B, C, N = x.shape
        if C != self.in_channels or N != self.n_fine:
            raise ValueError(
                f"expected (B, {self.in_channels}, {self.n_fine}), got {tuple(x.shape)}"
            )
        if fine_pixel_indices.dim() == 1:
            fine_pixel_indices = fine_pixel_indices.unsqueeze(0).expand(B, -1).contiguous()

        # Derive coarse_pixel_indices: parent_id = fine_id // patch_size,
        # deduplicated and sorted per sample.
        parents = fine_pixel_indices // self.patch_size            # (B, n_fine)
        sorted_parents, _ = torch.sort(parents, dim=-1)
        diff = torch.ones_like(sorted_parents, dtype=torch.bool)
        diff[..., 1:] = sorted_parents[..., 1:] != sorted_parents[..., :-1]
        counts = diff.sum(dim=-1)

        # All samples in the batch must yield the same count. If they don't,
        # we can't form a rectangular (B, n_patches) coarse index tensor.
        if not torch.all(counts == counts[0]):
            raise ValueError(
                f"samples in batch yield different patch counts: "
                f"{counts.tolist()}. All samples must produce the same "
                "number of patches."
            )
        batch_n_patches = int(counts[0].item())

        # Resolve / validate against the locked value.
        locked = int(self._n_patches_buf.item())
        if locked < 0:
            # First forward pass: lock in.
            self._n_patches_buf.fill_(batch_n_patches)
        elif locked != batch_n_patches:
            raise ValueError(
                f"this batch yields {batch_n_patches} patches, but the "
                f"module is locked to {locked} (from construction or a "
                "previous forward pass). All inputs to this module must "
                "produce the same number of patches."
            )
        n_patches = batch_n_patches
        coarse_pixel_indices = sorted_parents[diff].view(B, n_patches)

        # For each patch p, the patch_size full-sky fine ids are
        # [coarse[b,p] * patch_size, ..., coarse[b,p] * patch_size + patch_size - 1].
        slot_offsets = torch.arange(self.patch_size, device=x.device,
                                    dtype=coarse_pixel_indices.dtype)
        wanted = (coarse_pixel_indices.unsqueeze(-1) * self.patch_size
                  + slot_offsets)   # (B, P, S)

        sorted_keys, sort_perm = _sort_indices(fine_pixel_indices)
        gather_idx = _batched_lookup(wanted, sorted_keys, sort_perm)  # (B, P, S)
        present = (gather_idx >= 0).to(x.dtype)
        safe_idx = gather_idx.clamp(min=0)

        # Gather: (B, C, P, S)
        idx = safe_idx.unsqueeze(1).expand(B, C, -1, -1)
        gathered = torch.gather(
            x.unsqueeze(-1).expand(-1, -1, -1, self.patch_size), 2, idx
        )
        gathered = gathered * present.unsqueeze(1)

        # Project: (B, P, d_model)
        out = torch.einsum("bcps,dcs->bpd", gathered, self.weight)

        if self.renormalize:
            frac = present.mean(dim=-1)            # (B, P)
            scale = torch.where(frac > 0, 1.0 / frac, torch.zeros_like(frac))
            out = out * scale.unsqueeze(-1)

        if self.bias is not None:
            out = out + self.bias.view(1, 1, -1)
        return out

    def extra_repr(self) -> str:
        n_p = self.n_patches
        n_p_str = "pending" if n_p is None else str(n_p)
        return (
            f"in={self.in_channels}, d_model={self.d_model}, "
            f"nside_fine={self.nside_fine}, nside_coarse={self.nside_coarse}, "
            f"k={self.k}, patch_size={self.patch_size}, "
            f"n_fine={self.n_fine}, n_patches={n_p_str}"
        )
