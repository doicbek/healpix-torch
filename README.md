# healpix-torch

PyTorch layers for HEALPix maps with **per-sample pixel indices**. Built for the case where every dataset sample observes a different subset of pixels (but always the same number).

Provides four `nn.Module`s plus two index helpers:

- `HealpixConv2d` — 9-tap (k=1) or 25-tap (k=2) convolution on NESTED HEALPix
- `HealpixPool` — mean/max pool from `nside` → `nside/2`
- `HealpixUnpool` — nearest-neighbor upsample from `nside` → `2*nside`
- `HealpixPatchEmbed` — patch embedding (each coarse pixel → `d_model` token)
- `coarsen_indices`, `refine_indices` — batched index helpers

All layers take pixel indices as forward-pass arguments, not constructor arguments.

## Install

```bash
pip install -e .
```

Requires `torch`, `numpy`, and `healpy`.

## Usage

```python
import torch
from healpix_torch import HealpixConv2d, HealpixPool, coarsen_indices

B, C, nside, n_pix = 4, 16, 64, 1024
x = torch.randn(B, C, n_pix)
pixel_indices = torch.randint(0, 12 * nside * nside, (B, n_pix)).long()

conv = HealpixConv2d(in_channels=C, out_channels=32, nside=nside,
                     n_pix=n_pix, kernel_size=1)
y = conv(x, pixel_indices)            # (B, 32, n_pix)

coarse_idx = coarsen_indices(pixel_indices)
pool = HealpixPool(n_fine=n_pix, n_coarse=coarse_idx.shape[-1], mode="mean")
y_coarse = pool(y, pixel_indices, coarse_idx)
```

## Conventions

- **NESTED ordering** everywhere. Pool / unpool / patch use the `parent == child // 4` relationship, which only holds in NESTED.
- Input shape: `(B, C, n_pix)`. `x[b, c, i]` is the value at HEALPix pixel `pixel_indices[b, i]`.
- Pixel index tensors must be **integer** (`int32` or `int64`). Floats are rejected — at `nside >= 1024` float32 silently loses precision.

## License

MIT
