# cnn-tumor-detector-example

Experimental PyTorch code for a CNN-based tumor detection pipeline with utilities for data loading, training, visualization, and distributed initialization experiments.

## What’s inside

- `training.py` — training loop and experiment entry point.
- `model.py` — CNN model definition.
- `dsets.py` — dataset loading utilities.
- `vis.py` — visualization helpers.
- `prepcache.py` — dataset preparation/caching helper.
- `device_mesh.py`, `tensor_parallel.py` — distributed/parallel experiments.
- `distributed_init.py` — distributed initialization demo (renamed from `init.py`).

## Requirements

- Python 3.10+
- PyTorch
- Common ML utilities (`numpy`, `pandas`, `matplotlib` as needed)

## Quick start

1. Create and activate a virtual environment.
2. Install dependencies:

```bash
pip install -r requirements.txt
```

3. Start training:

```bash
python training.py
```

## Notes

- This repo focuses on experimentation and demonstration purposes.
- Some scripts assume GPU availability; CPU should still work for small runs.
