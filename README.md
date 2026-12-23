# HSI: Hyperspectral Image Classification

PyTorch models for hyperspectral image classification. Each model directory contains an independent implementation, installation instructions, and a runnable example.

## Published models

| Model | Publication | Paper | Implementation |
| --- | --- | --- | --- |
| HierarchicalMamba | IEEE Transactions on Geoscience and Remote Sensing, 2026 | [DOI](https://doi.org/10.1109/TGRS.2026.3658667) | [Code and documentation](HierarchicalMamba/) |

## Quick start

Run the [Linux installation steps](HierarchicalMamba/README.md#linux-installation) from the model directory. To verify the model with synthetic input:

```bash
cd HierarchicalMamba
python HierarchicalMamba.py
```

The example uses CUDA if available and otherwise runs on CPU. This is a model interface check, not a paper accuracy benchmark. No datasets or trained weights are distributed.

## Citation

If you use a model in your research, please cite the corresponding paper. See the [HierarchicalMamba BibTeX entry](HierarchicalMamba/README.md#citation).

## License

The code is available under the [MIT License](LICENSE).
