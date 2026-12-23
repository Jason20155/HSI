# HSI: Hyperspectral Image Classification

PyTorch models for hyperspectral image classification. Each model directory contains an independent implementation, installation instructions, and a runnable example.

## Published models

| Model | Publication | Paper | Implementation |
| --- | --- | --- | --- |
| HierarchicalMamba | IEEE Transactions on Geoscience and Remote Sensing, 2026 | [DOI](https://doi.org/10.1109/TGRS.2026.3658667) | [Code and documentation](HierarchicalMamba/) |
| HiMamba2 | IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2026 | [DOI](https://doi.org/10.1109/JSTARS.2026.3677226) | [Code and documentation](HiMamba2/) |
| DepthwiseMamba | Measurement, 2026 | [DOI](https://doi.org/10.1016/j.measurement.2026.121238) | [Code and documentation](DepthwiseMamba/) |
| DisentangledMamba | IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2026 | [DOI](https://doi.org/10.1109/JSTARS.2026.3711103) | [Code and documentation](DisentangledMamba/) |
| MECCAM | Measurement, 2026 | [DOI](https://doi.org/10.1016/j.measurement.2025.119777) | [Code and documentation](MECCAM/) |
| BACA-Net | All Earth, 2025 | [DOI](https://doi.org/10.1080/27669645.2025.2593196) | [Code and documentation](BACA-Net/) |
| MSDANet | Canadian Journal of Remote Sensing, 2025 | [DOI](https://doi.org/10.1080/07038992.2025.2551533) | [Code and documentation](MSDANet/) |
| ATN-Hybrid | Geo-Spatial Information Science, 2026 | [DOI](https://doi.org/10.1080/10095020.2025.2541876) | [Code and documentation](ATN-Hybrid/) |
| HDP-Net | Annals of GIS, 2026 | [DOI](https://doi.org/10.1080/19475683.2026.2613159) | [Code and documentation](HDP-Net/) |
| DualPathMamba | International Journal of Remote Sensing, 2025 | [DOI](https://doi.org/10.1080/01431161.2025.2551289) | [Code and documentation](DualPathMamba/) |
| HyperspectralMamba | Remote Sensing, 2025 | [DOI](https://doi.org/10.3390/rs17152577) | [Code and documentation](HyperspectralMamba/) |
| SpecSpatMamba | The Egyptian Journal of Remote Sensing and Space Sciences, 2025 | [DOI](https://doi.org/10.1016/j.ejrs.2025.10.001) | [Code and documentation](SpecSpatMamba/) |
| SSA-Mamba | IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2026 | [DOI](https://doi.org/10.1109/JSTARS.2026.3654346) | [Code and documentation](SSA-Mamba/) |
| ContrastiveMamba | Applied Soft Computing, 2027 | [DOI](https://doi.org/10.1016/j.asoc.2026.116983) | [Code and documentation](ContrastiveMamba/) |

## Quick start

Run the [Linux installation steps](HierarchicalMamba/README.md#linux-installation) from the model directory. To verify the model with synthetic input:

```bash
cd HierarchicalMamba
python HierarchicalMamba.py
```

The HierarchicalMamba example uses CUDA if available and otherwise runs on CPU. [HiMamba2](HiMamba2/README.md#linux-installation) requires Linux, CUDA and the official Mamba2 implementation. These examples check model interfaces, not paper accuracy. No datasets or trained weights are distributed.

## Citation

If you use a model in your research, please cite the corresponding paper. Each model README includes a BibTeX entry.

## License

The code is available under the [MIT License](LICENSE).
