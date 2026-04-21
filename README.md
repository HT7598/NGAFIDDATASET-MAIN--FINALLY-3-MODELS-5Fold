# NGAFID Before/After Reproduction

This project reproduces the binary maintenance-event detection task described in `renwu.txt`: classify flights as maintenance `before` vs `after` using the NGAFID benchmark subset (`2days`).

## Environment
Create and activate a project-local virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## Dataset
This repository expects the benchmark subset to already exist locally in:

- `2days/flight_data.pkl`
- `2days/flight_header.csv`
- `2days/stats.csv`

The loader has been adjusted to prefer local datasets and skip downloading when these files already exist.

## Run one formal fold
This is the recommended first run to verify the script in a clean environment.

```bash
python train_before_after_cv.py --model-name inception --only-fold 0 --epochs 10 --steps-per-epoch 100
```

Outputs will be written to:

- `outputs/inception/before_after_cv/fold_0/history.csv`
- `outputs/inception/before_after_cv/fold_0/predictions.csv`
- `outputs/inception/before_after_cv/fold_0/metrics.json`
- `outputs/inception/before_after_cv/fold_0/best_before_after.weights.h5`

## Run 5-fold cross validation

```bash
python train_before_after_cv.py --model-name inception --epochs 10 --steps-per-epoch 100
```

Cross-validation outputs:

- `outputs/inception/before_after_cv/cv_results.csv`
- `outputs/inception/before_after_cv/summary.json`
- `outputs/inception/before_after_cv/fold_*/...`

## Run MiniRocket
MiniRocket uses the local implementation in `minirocket-main/code` and writes all outputs into the `outputs/minirocket/` directory.

### One fold

```bash
python minirocket_train_before_after_cv.py --only-fold 0
```

### Full 5-fold CV

```bash
python minirocket_train_before_after_cv.py
```

MiniRocket outputs:

- `outputs/minirocket/before_after_cv/fold_0/metrics.json`
- `outputs/minirocket/before_after_cv/fold_1/metrics.json`
- `outputs/minirocket/before_after_cv/fold_2/metrics.json`
- `outputs/minirocket/before_after_cv/fold_3/metrics.json`
- `outputs/minirocket/before_after_cv/fold_4/metrics.json`
- `outputs/minirocket/before_after_cv/cv_results.csv`
- `outputs/minirocket/before_after_cv/summary.json`

## Run ConvMHSA
ConvMHSA uses a convolution stem plus multi-head self-attention blocks for the before/after task and writes outputs into `outputs/convmhsa/`.

### One fold

```bash
python convmhsa_before_after_cv.py --only-fold 0
```

### Full 5-fold CV

```bash
python convmhsa_before_after_cv.py
```

ConvMHSA outputs:

- `outputs/convmhsa/before_after_cv/fold_0/metrics.json`
- `outputs/convmhsa/before_after_cv/fold_1/metrics.json`
- `outputs/convmhsa/before_after_cv/fold_2/metrics.json`
- `outputs/convmhsa/before_after_cv/fold_3/metrics.json`
- `outputs/convmhsa/before_after_cv/fold_4/metrics.json`
- `outputs/convmhsa/before_after_cv/cv_results.csv`
- `outputs/convmhsa/before_after_cv/summary.json`

## Metrics
The script reports and saves three metrics for each fold:

- Accuracy
- F1
- ROC-AUC

These were selected to satisfy the task requirement in `renwu.txt` and to provide a more reliable evaluation than accuracy alone.

## Notes
- The script is extracted from the TensorFlow notebook and no longer depends on Colab- or TPU-specific cells.
- The current script uses the Inception-style baseline model for the `before_after` task.
- For reproducibility, fold-level predictions and metrics are saved to disk.
