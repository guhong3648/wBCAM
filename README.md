# wBCAM

This repository provides the network architecture implementation of **wBCAM**, proposed in our MICCAI 2026 paper:

**wBCAM: Windowed Bi-directional Cross-Attention with Mamba for Enhanced 3D Vascular Reconstruction in Free-Hand Photoacoustic and Ultrasound Imaging**

Included files:

```text
wBCAM/
├── networks/
│   └── network_wBCAM.py
└── README.md
```

## Model
The implementation includes:

- paired frame encoder
- windowed local tokens
- global learnable tokens
- bidirectional cross attention between local and global tokens
- Mamba based global token update
- relative, absolute, and final motion prediction heads

## Input and output
Input tensor shape:

```text
B x S x C x H x W
```

For grayscale ultrasound or photoacoustic images, `C=1`.

Forward output:

```python
y_rel, y_abs, y_fin, tokens_G_steps = model(x)
```

Output shapes:

```text
y_rel          : B x (S - 1) x 6
y_abs          : B x Wn x 6
y_fin          : B x 1 x 6
tokens_G_steps : B x Wn x K x D
```

## Minimal usage

```python
import torch
from networks.network_wBCAM import wBCAM

model = wBCAM(shape=True).cuda()
x = torch.randn(1, 65, 1, 256, 256).cuda()
with torch.inference_mode(): res = model(x)
```

## Dependencies

Main dependencies:

```text
torch
timm
mamba_ssm
```

```bash
docker pull guhong3648/guhong:v0
docker pull guhong3648/guhong:cu128
```


## Citation
The BibTeX entry will be added after the MICCAI 2026 proceedings are available.