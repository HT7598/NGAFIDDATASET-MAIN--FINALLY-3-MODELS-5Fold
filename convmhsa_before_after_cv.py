import argparse
import json
import math
import os
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

from ngafiddataset.dataset.dataset import NGAFID_Dataset_Manager
from ngafiddataset.dataset.utils import (
    get_dict_mod,
    get_scaler,
    get_slice,
    replace_nan_w_zero,
    to_dict_of_list,
)


class ConvMHSABlock(tf.keras.layers.Layer):
    def __init__(self, filters: int, num_heads: int, key_dim: int, dropout: float = 0.1):
        super().__init__()
        self.conv = tf.keras.layers.Conv1D(filters, kernel_size=3, padding="same", activation="relu")
        self.norm1 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.attn = tf.keras.layers.MultiHeadAttention(
            num_heads=num_heads,
            key_dim=key_dim,
            dropout=dropout,
        )
        self.dropout1 = tf.keras.layers.Dropout(dropout)
        self.norm2 = tf.keras.layers.LayerNormalization(epsilon=1e-6)
        self.ffn = tf.keras.Sequential(
            [
                tf.keras.layers.Dense(filters * 2, activation="relu"),
                tf.keras.layers.Dropout(dropout),
                tf.keras.layers.Dense(filters),
            ]
        )
        self.dropout2 = tf.keras.layers.Dropout(dropout)

    def call(self, x, training=False):
        x = self.conv(x)
        attn_input = self.norm1(x)
        attn_output = self.attn(attn_input, attn_input, training=training)
        x = x + self.dropout1(attn_output, training=training)
        ffn_input = self.norm2(x)
        ffn_output = self.ffn(ffn_input, training=training)
        return x + self.dropout2(ffn_output, training=training)


class ConvMHSAModel:
    def __init__(
        self,
        input_shape,
        dropout=0.1,
        stem_filters=32,
        block_filters=(64, 128),
        num_heads=4,
        key_dim=16,
    ):
        self.model = self.build_model(
            input_shape=input_shape,
            dropout=dropout,
            stem_filters=stem_filters,
            block_filters=block_filters,
            num_heads=num_heads,
            key_dim=key_dim,
        )

    def build_model(self, input_shape, dropout, stem_filters, block_filters, num_heads, key_dim):
        inputs = tf.keras.layers.Input(shape=input_shape, name="data")
        x = tf.keras.layers.Conv1D(stem_filters, kernel_size=7, padding="same", activation="relu")(inputs)
        x = tf.keras.layers.BatchNormalization()(x)
        x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)

        for filters in block_filters:
            x = ConvMHSABlock(filters=filters, num_heads=num_heads, key_dim=key_dim, dropout=dropout)(x)
            x = tf.keras.layers.MaxPooling1D(pool_size=2)(x)

        x = tf.keras.layers.GlobalAveragePooling1D()(x)
        x = tf.keras.layers.Dropout(dropout)(x)
        outputs = tf.keras.layers.Dense(1, activation="sigmoid", name="before_after")(x)
        return tf.keras.Model(inputs=inputs, outputs=outputs, name="convmhsa")



def build_dataset(dm, examples, batch_size, shuffle, repeat, drop_remainder):
    ds = tf.data.Dataset.from_tensor_slices(to_dict_of_list(examples))
    if repeat:
        ds = ds.repeat()
    if shuffle:
        ds = ds.shuffle(shuffle, seed=42, reshuffle_each_iteration=True)

    ds = ds.map(get_dict_mod("data", get_scaler(dm.maxs, dm.mins)))
    ds = ds.map(get_dict_mod("data", replace_nan_w_zero))
    ds = ds.map(get_dict_mod("data", lambda x: tf.cast(x, tf.float32)))
    ds = ds.map(lambda x: (x["data"], x["before_after"]))
    ds = ds.batch(batch_size, drop_remainder=drop_remainder)
    ds = ds.prefetch(tf.data.AUTOTUNE)
    return ds



def evaluate_fold(model, val_ds, y_true):
    y_prob = model.predict(val_ds, verbose=0).reshape(-1)
    y_pred = (y_prob >= 0.5).astype(np.int32)
    y_true = np.asarray(y_true).astype(np.int32)

    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float("nan"),
    }

    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_prob))

    return metrics, y_prob, y_pred



def run_fold(dm, fold, args, output_dir):
    train_examples = get_slice(dm.data_dict, fold=fold, reverse=True)
    val_examples = get_slice(dm.data_dict, fold=fold, reverse=False)

    train_ds = build_dataset(
        dm,
        train_examples,
        batch_size=args.batch_size,
        shuffle=args.shuffle,
        repeat=True,
        drop_remainder=False,
    )
    val_ds = build_dataset(
        dm,
        val_examples,
        batch_size=args.batch_size,
        shuffle=0,
        repeat=False,
        drop_remainder=False,
    )
    eval_ds = build_dataset(
        dm,
        val_examples,
        batch_size=args.eval_batch_size,
        shuffle=0,
        repeat=False,
        drop_remainder=False,
    )

    steps_per_epoch = args.steps_per_epoch or math.ceil(len(train_examples) / args.batch_size)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(args.seed + fold)

    model = ConvMHSAModel(
        input_shape=(4096, 23),
        dropout=args.dropout,
        stem_filters=args.stem_filters,
        block_filters=(args.block_filters_1, args.block_filters_2),
        num_heads=args.num_heads,
        key_dim=args.key_dim,
    ).model

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=args.learning_rate),
        loss=tf.keras.losses.BinaryCrossentropy(from_logits=False),
        metrics=[tf.keras.metrics.BinaryAccuracy(name="binary_acc")],
    )

    fold_dir = output_dir / f"fold_{fold}"
    fold_dir.mkdir(parents=True, exist_ok=True)
    weights_path = fold_dir / "best_before_after.weights.h5"
    history_path = fold_dir / "history.csv"

    callbacks = [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=str(weights_path),
            save_best_only=True,
            monitor="val_loss",
            verbose=1,
            save_weights_only=True,
        ),
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=args.patience,
            restore_best_weights=True,
        ),
    ]

    history = model.fit(
        train_ds,
        steps_per_epoch=steps_per_epoch,
        epochs=args.epochs,
        validation_data=val_ds,
        callbacks=callbacks,
        verbose=1,
    )

    history_df = pd.DataFrame(history.history)
    history_df["epoch"] = history_df.index
    history_df.to_csv(history_path, index=False)

    if weights_path.exists():
        model.load_weights(weights_path)

    y_true = [example["before_after"] for example in val_examples]
    metrics, y_prob, y_pred = evaluate_fold(model, eval_ds, y_true)
    metrics["fold"] = fold
    metrics["n_train"] = len(train_examples)
    metrics["n_val"] = len(val_examples)

    pred_df = pd.DataFrame(
        {
            "id": [example["id"] for example in val_examples],
            "y_true": y_true,
            "y_prob": y_prob,
            "y_pred": y_pred,
        }
    )
    pred_df.to_csv(fold_dir / "predictions.csv", index=False)

    with open(fold_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)

    return metrics



def parse_args():
    parser = argparse.ArgumentParser(description="NGAFID ConvMHSA before/after 5-fold cross validation")
    parser.add_argument("--dataset-name", default="2days")
    parser.add_argument("--dataset-dir", default=".")
    parser.add_argument("--output-root", default="outputs")
    parser.add_argument("--model-name", default="convmhsa")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--shuffle", type=int, default=1000)
    parser.add_argument("--steps-per-epoch", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--stem-filters", type=int, default=32)
    parser.add_argument("--block-filters-1", type=int, default=64)
    parser.add_argument("--block-filters-2", type=int, default=128)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--key-dim", type=int, default=16)
    parser.add_argument("--only-fold", type=int, default=None, choices=[0, 1, 2, 3, 4])
    return parser.parse_args()



def main():
    args = parse_args()
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    tf.keras.utils.set_random_seed(args.seed)

    output_dir = Path(args.output_root) / args.model_name / "before_after_cv"
    output_dir.mkdir(parents=True, exist_ok=True)

    dm = NGAFID_Dataset_Manager(args.dataset_name, destination=args.dataset_dir)
    dm.data_dict = dm.construct_data_dictionary()

    folds = [args.only_fold] if args.only_fold is not None else list(range(5))
    results = []

    for fold in folds:
        print(f"\n===== Running ConvMHSA fold {fold} =====")
        metrics = run_fold(dm, fold, args, output_dir)
        print(
            "Fold {fold}: accuracy={accuracy:.4f}, f1={f1:.4f}, roc_auc={roc_auc:.4f}".format(
                **metrics
            )
        )
        results.append(metrics)

    results_df = pd.DataFrame(results).sort_values("fold")
    results_df.to_csv(output_dir / "cv_results.csv", index=False)

    summary = {
        "model_name": args.model_name,
        "accuracy_mean": float(results_df["accuracy"].mean()),
        "accuracy_std": float(results_df["accuracy"].std(ddof=1)) if len(results_df) > 1 else 0.0,
        "f1_mean": float(results_df["f1"].mean()),
        "f1_std": float(results_df["f1"].std(ddof=1)) if len(results_df) > 1 else 0.0,
        "roc_auc_mean": float(results_df["roc_auc"].mean()),
        "roc_auc_std": float(results_df["roc_auc"].std(ddof=1)) if len(results_df) > 1 else 0.0,
        "folds": folds,
    }

    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)

    print("\n===== ConvMHSA cross-validation summary =====")
    print(results_df[["fold", "accuracy", "f1", "roc_auc"]])
    print(
        "accuracy = {accuracy_mean:.4f} ± {accuracy_std:.4f}\n"
        "f1       = {f1_mean:.4f} ± {f1_std:.4f}\n"
        "roc_auc  = {roc_auc_mean:.4f} ± {roc_auc_std:.4f}".format(**summary)
    )


if __name__ == "__main__":
    main()
