<h1 align="center">wBCAM</h1>

<p align="center">
  <strong>Windowed Bi-directional Cross-Attention with Mamba for Enhanced 3D Vascular Reconstruction in Free-Hand Photoacoustic and Ultrasound Imaging</strong>
</p>

<p align="center">
  <a href="https://doi.org/10.1007/978-3-032-38179-8_61"><img src="https://img.shields.io/badge/Paper-MICCAI%202026-97BC43?style=flat-square" alt="Paper: MICCAI 2026"></a>
  <a href="https://citation-needed.springer.com/v2/references/10.1007/978-3-032-38179-8_61?flavour=citation&amp;format=bibtex"><img src="https://img.shields.io/badge/Citation-BibTeX-307BB5?style=flat-square" alt="Citation: BibTeX"></a>
</p>

<p align="center">
  <strong>SiYeoul Lee<sup>1</sup> · SeongKyu Park<sup>1</sup> · MinKyung Seo<sup>1</sup> · EonSeung Seong<sup>1</sup> · DongEon Lee<sup>1</sup> · Doyun Kim<sup>1</sup> · Sehoon Kim<sup>1</sup> · DoYeon Kim<sup>1</sup> · MinJu Jin<sup>1</sup> · Hyeyun Lee<sup>2</sup> · GyuBin Kim<sup>1</sup> · MinWoo Kim<sup>3,4,*</sup></strong>
</p>

<p align="center">
  <sup>1</sup> Department of Information Convergence Engineering, College of Information and Biomedical Convergence Engineering, Pusan National University, Yangsan, Korea<br>
  <sup>2</sup> Department of Radiology, Pusan National University, Yangsan, Korea<br>
  <sup>3</sup> School of Biomedical Convergence Engineering, College of Information and Biomedical Engineering, Pusan National University, Yangsan, Korea<br>
  <sup>4</sup> Center for Artificial Intelligence Research, Pusan National University, Busan, Korea
</p>

<p align="center">* Corresponding author</p>

This repository provides the network architecture implementation of **wBCAM**, proposed in our MICCAI 2026 paper.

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