# HSI: Hyperspectral Image Classification

PyTorch models for hyperspectral image classification. Each model directory contains an independent implementation, installation instructions, and a runnable example.

## Published models

| Model | Publication | Paper | Implementation |
| --- | --- | --- | --- |
| HierarchicalMamba | IEEE Transactions on Geoscience and Remote Sensing, 2026 | [DOI](https://doi.org/10.1109/TGRS.2026.3658667) | [Code and documentation](HierarchicalMamba/) |
| DepthwiseMamba | Measurement, 2026 | [DOI](https://doi.org/10.1016/j.measurement.2026.121238) | [Code and documentation](DepthwiseMamba/) |
| DisentangledMamba | IEEE Journal of Selected Topics in Applied Earth Observations and Remote Sensing, 2026 | [DOI](https://doi.org/10.1109/JSTARS.2026.3711103) | [Code and documentation](DisentangledMamba/) |

## Quick start

Run the [Linux installation steps](HierarchicalMamba/README.md#linux-installation) from the model directory. To verify the model with synthetic input:

```bash
cd HierarchicalMamba
python HierarchicalMamba.py
```

The example uses CUDA if available and otherwise runs on CPU. This is a model interface check, not a paper accuracy benchmark. No datasets or trained weights are distributed.

## Citation

If you use a model in your research, please cite the corresponding paper. Each model README includes a BibTeX entry.

## License

The code is available under the [MIT License](LICENSE).
