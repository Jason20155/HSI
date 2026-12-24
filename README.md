# HSI · Hyperspectral Image Classification

Explore **14 PyTorch models** for classifying hyperspectral images. Compare how they select spectral bands, use spatial context and combine information across scales.

[Attention](#attention) · [Spectral and spatial modeling](#spectral-and-spatial-modeling) · [Multiscale models](#multiscale-models) · [Contrastive learning](#contrastive-learning) · [Quick start](#quick-start) · [Citation](#citation)

## Architecture gallery

| [BACA-Net](BACA-Net/README.md#network-architecture) | [SpecSpatMamba](SpecSpatMamba/README.md#network-architecture) | [HiMamba2](HiMamba2/README.md#network-architecture) |
| :---: | :---: | :---: |
| [![BACA-Net architecture](BACA-Net/assets/architecture.png)](BACA-Net/assets/architecture.png) | [![SpecSpatMamba architecture](SpecSpatMamba/assets/architecture.png)](SpecSpatMamba/assets/architecture.png) | [![HiMamba2 architecture](HiMamba2/assets/architecture.png)](HiMamba2/assets/architecture.png) |
| Band-adaptive attention | Spectral and spatial fusion | Two-resolution Mamba2 |

Select a diagram to enlarge it. For examples of predictions, see [Indian Pines](BACA-Net/README.md#classification-maps), [WHU-Hi-HongHu](SSA-Mamba/README.md#classification-maps) and [Houston2013](DisentangledMamba/README.md#classification-maps).

## Model directory

Select a model for setup and examples, or a journal for the paper. **Results** links to the published metrics and sampling protocol. Training shares and splits vary across papers, so compare scores only under matching conditions.

### Attention

| Model | Main idea | Publication | Explore |
| :--- | :--- | :--- | :--- |
| [MECCAM](MECCAM/) | Cascaded channel, spatial and spectral attention | [Measurement, 2026](https://doi.org/10.1016/j.measurement.2025.119777) | [Code](MECCAM/MECCAM.py) · [Results](MECCAM/README.md#published-results) |
| [BACA-Net](BACA-Net/) | Band statistics guide local and global attention | [All Earth, 2025](https://doi.org/10.1080/27669645.2025.2593196) | [Code](BACA-Net/BACANet.py) · [Results](BACA-Net/README.md#published-results) |
| [MSDANet](MSDANet/) | Dual attention with five spatial scales | [CJRS, 2025](https://doi.org/10.1080/07038992.2025.2551533) | [Code](MSDANet/MSDANet.py) · [Results](MSDANet/README.md#published-results) |
| [ATN-Hybrid](ATN-Hybrid/) | Mix sigmoid and softmax attention maps | [Geo-Spatial Information Science, 2026](https://doi.org/10.1080/10095020.2025.2541876) | [Code](ATN-Hybrid/ATNHybrid.py) · [Results](ATN-Hybrid/README.md#published-results) |
| [HDP-Net](HDP-Net/) | Reweight two branches after feature extraction | [Annals of GIS, 2026](https://doi.org/10.1080/19475683.2026.2613159) | [Code](HDP-Net/HDPNet.py) · [Results](HDP-Net/README.md#published-results) |

### Spectral and spatial modeling

| Model | Main idea | Publication | Explore |
| :--- | :--- | :--- | :--- |
| [DualPathMamba](DualPathMamba/) | Gate local convolution and token-wise state projections | [IJRS, 2025](https://doi.org/10.1080/01431161.2025.2551289) | [Code](DualPathMamba/DualPathMamba.py) · [Results](DualPathMamba/README.md#published-results) |
| [HyperspectralMamba](HyperspectralMamba/) | Recalibrate state features before convolutional fusion | [Remote Sensing, 2025](https://doi.org/10.3390/rs17152577) | [Code](HyperspectralMamba/HyperspectralMamba.py) · [Results](HyperspectralMamba/README.md#published-results) |
| [SpecSpatMamba](SpecSpatMamba/) | Fuse spectral and spatial features before sequence modeling | [EJRS, 2025](https://doi.org/10.1016/j.ejrs.2025.10.001) | [Code](SpecSpatMamba/SpecSpatMamba.py) · [Results](SpecSpatMamba/README.md#published-results) |
| [SSA-Mamba](SSA-Mamba/) | Use spatial queries to retrieve spectral features | [IEEE JSTARS, 2026](https://doi.org/10.1109/JSTARS.2026.3654346) | [Code](SSA-Mamba/SSAMamba.py) · [Results](SSA-Mamba/README.md#published-results) |
| [DisentangledMamba](DisentangledMamba/) | Exchange information between separate recurrent streams | [IEEE JSTARS, 2026](https://doi.org/10.1109/JSTARS.2026.3711103) | [Code](DisentangledMamba/DisentangledMamba.py) · [Results](DisentangledMamba/README.md#published-results) |

### Multiscale models

| Model | Main idea | Publication | Explore |
| :--- | :--- | :--- | :--- |
| [HierarchicalMamba](HierarchicalMamba/) | Reuse a transition matrix twice per token | [IEEE TGRS, 2026](https://doi.org/10.1109/TGRS.2026.3658667) | [Code](HierarchicalMamba/HierarchicalMamba.py) · [Results](HierarchicalMamba/README.md#published-results) |
| [DepthwiseMamba](DepthwiseMamba/) | Combine grouped depthwise filters at two scales | [Measurement, 2026](https://doi.org/10.1016/j.measurement.2026.121238) | [Code](DepthwiseMamba/DepthwiseMamba.py) · [Results](DepthwiseMamba/README.md#published-results) |
| [HiMamba2](HiMamba2/) | Fuse two resolutions with Mamba2 blocks | [IEEE JSTARS, 2026](https://doi.org/10.1109/JSTARS.2026.3677226) | [Code](HiMamba2/HiMamba2.py) · [Results](HiMamba2/README.md#published-results) |

### Contrastive learning

| Model | Main idea | Publication | Explore |
| :--- | :--- | :--- | :--- |
| [ContrastiveMamba](ContrastiveMamba/) | Align paired views with a contrastive loss | [Applied Soft Computing, 2027](https://doi.org/10.1016/j.asoc.2026.116983) | [Code](ContrastiveMamba/ContrastiveMamba.py) · [Results](ContrastiveMamba/README.md#published-results) |

## Quick start

For a first run on Linux with an NVIDIA GPU and a CUDA 11.8-compatible driver, try [HierarchicalMamba](HierarchicalMamba/README.md#quick-start). The example uses synthetic input and needs no dataset.

```bash
git clone https://github.com/Jason20155/HSI.git
cd HSI/HierarchicalMamba
conda create -n hierarchicalmamba python=3.10 pip -y
conda activate hierarchicalmamba
python -m pip install --index-url https://download.pytorch.org/whl/cu118 -r requirements.txt
python HierarchicalMamba.py
```

HierarchicalMamba can also run on CPU. Other models have their own installation instructions. [HiMamba2](HiMamba2/README.md#linux-installation) requires Linux, CUDA and the official Mamba2 implementation.

The examples check model interfaces. The repository does not include training pipelines, datasets or pretrained weights.

## Citation

Please cite the paper for the model you use. Each model README includes a BibTeX entry under **Citation**.

## License and figure credits

The [MIT License](LICENSE) covers the code. Published diagrams and classification maps are separate from the code license. See each model README for the source and attribution.

Gallery: Figure 1 (cropped) from [BACA-Net](BACA-Net/README.md#network-architecture) by J. Liao, L. Wang & Y. Han (© 2025 The Authors), [SpecSpatMamba](SpecSpatMamba/README.md#network-architecture) by J. Liao & L. Wang (© 2025 The Authors) and [HiMamba2](HiMamba2/README.md#network-architecture) by J. Liao & L. Wang (© 2026 The Authors). All three figures are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
