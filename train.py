"""Train and evaluate the CNN-LSTM model on CIC-IDS2017.

    python train.py                  full training (SMOTE balancing)
    python train.py --augment gan    use the GAN for rare classes instead
"""
import argparse
import json
import os
import pickle
import time

import numpy as np
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix,
                             f1_score, precision_score, recall_score, roc_auc_score)

import preprocessing as pp
from augmentation import balanced_sample, oversample

# Traffic mix replayed by the web app's simulation.
SIMULATION_PER_CLASS = {"BENIGN": 1600, "PortScan": 600, "DoS Hulk": 600, "DDoS": 400}
SIMULATION_DEFAULT = 200


def prepare(folder):
    """Return the scaled data and train/val/test window positions."""
    print("Loading CIC-IDS2017...", flush=True)
    frame, labels, file_ids = pp.load_dataset(folder)
    blocks, split = pp.split_blocks(labels, file_ids)
    prep = pp.Preprocessor().fit(frame, labels, np.flatnonzero(np.isin(blocks, split["train"])))
    x = prep.transform(frame)
    y = prep.encoder.transform(labels).astype("int32")
    ends = {name: pp.window_ends(blocks, ids) for name, ids in split.items()}
    return prep, x, y, ends


def training_windows(prep, x, y, ends, args, rng):
    benign = int(prep.encoder.transform(["BENIGN"])[0])
    picked = balanced_sample(ends["train"], y[ends["train"]], benign, args.benign, args.per_class, rng)
    return oversample(pp.make_windows(x, picked), y[picked], args.minimum, rng, args.augment)


def predict(model, x, ends, batch=4096):
    return np.concatenate([model.predict_on_batch(pp.make_windows(x, ends[i:i + batch]))
                           for i in range(0, len(ends), batch)])


def scores(true, pred, benign):
    """Overall and attack-vs-normal metrics, in percent."""
    t, p = true != benign, pred != benign
    pct = lambda v: round(float(v) * 100, 2)
    return {
        "accuracy": pct(accuracy_score(true, pred)),
        "macro_precision": pct(precision_score(true, pred, average="macro", zero_division=0)),
        "macro_recall": pct(recall_score(true, pred, average="macro", zero_division=0)),
        "macro_f1": pct(f1_score(true, pred, average="macro", zero_division=0)),
        "attack_precision": pct(precision_score(t, p)),
        "attack_recall": pct(recall_score(t, p)),
        "attack_f1": pct(f1_score(t, p)),
        "false_positive_rate": pct((p & ~t).sum() / (~t).sum()),
        "normal_vs_attack_matrix": confusion_matrix(t, p).tolist(),
    }


def save_plots(matrix, names, history):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    share = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(11, 9.5))
    ax.imshow(share, cmap="Greens", vmin=0, vmax=1)
    for i, j in np.argwhere(matrix > 0):
        ax.text(j, i, f"{matrix[i, j]:,}", ha="center", va="center", fontsize=7,
                color="white" if share[i, j] > 0.5 else "black")
    ax.set_xticks(range(len(names)), names, rotation=60, ha="right")
    ax.set_yticks(range(len(names)), names)
    ax.set(xlabel="Predicted", ylabel="Actual", title="CNN-LSTM confusion matrix (test set, number of flows)")
    fig.tight_layout()
    fig.savefig("models/confusion_matrix.png", dpi=130)

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, key in zip(axes, ("accuracy", "loss")):
        epochs = range(1, len(history[key]) + 1)
        ax.plot(epochs, history[key], label="training", color="#839958")
        ax.plot(epochs, history["val_" + key], label="validation", color="#105666")
        ax.set(xlabel="Epoch", ylabel=key.capitalize())
        ax.legend()
    fig.tight_layout()
    fig.savefig("models/training_history.png", dpi=130)


def save_simulation(prep, x, y, test_ends, rng):
    """Keep some test-set windows so the web app runs without the 860 MB dataset."""
    picked = []
    for c, name in enumerate(prep.encoder.classes_):
        ids = test_ends[y[test_ends] == c]
        n = min(len(ids), SIMULATION_PER_CLASS.get(name, SIMULATION_DEFAULT))
        picked.append(rng.choice(ids, n, replace=False))
    picked = np.concatenate(picked)
    np.savez_compressed("models/simulation_data.npz",
                        x=pp.make_windows(x, picked).astype("float16"), y=y[picked])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--augment", choices=["smote", "gan"], default="smote")
    parser.add_argument("--benign", type=int, default=80_000, help="most BENIGN windows used")
    parser.add_argument("--per-class", type=int, default=15_000, help="most windows used per attack class")
    parser.add_argument("--minimum", type=int, default=2_000, help="rare classes are oversampled to this")
    args = parser.parse_args()

    from tensorflow import keras
    from model import build_cnn_lstm

    keras.utils.set_random_seed(pp.SEED)
    rng = np.random.default_rng(pp.SEED)
    prep, x, y, ends = prepare(args.dataset)
    names = list(prep.encoder.classes_)
    benign = names.index("BENIGN")
    train_x, train_y = training_windows(prep, x, y, ends, args, rng)
    val = rng.choice(ends["val"], min(60_000, len(ends["val"])), replace=False)
    print(f"Training on {len(train_y):,} windows of {train_x.shape[1]} flows x {train_x.shape[2]} features")

    model = build_cnn_lstm(pp.WINDOW, x.shape[1], len(names))
    model.summary()
    history = model.fit(
        train_x, train_y, epochs=args.epochs, batch_size=args.batch, verbose=2,
        validation_data=(pp.make_windows(x, val), y[val]),
        callbacks=[keras.callbacks.EarlyStopping("val_loss", patience=4, restore_best_weights=True),
                   keras.callbacks.ReduceLROnPlateau("val_loss", factor=0.3, patience=2)]).history

    test = ends["test"]
    print(f"Testing on {len(test):,} unseen windows (natural class balance)...", flush=True)
    start = time.time()
    probability = predict(model, x, test)
    seconds = time.time() - start
    pred, true = probability.argmax(1), y[test]
    metrics = scores(true, pred, benign)
    metrics["attack_roc_auc"] = round(float(roc_auc_score(true != benign, 1 - probability[:, benign])) * 100, 2)
    metrics["microseconds_per_flow"] = round(seconds / len(test) * 1e6, 1)
    metrics["test_windows"] = len(test)
    metrics["classes"] = names
    metrics["per_class"] = {k: v for k, v in classification_report(
        true, pred, labels=range(len(names)), target_names=names, output_dict=True, zero_division=0).items()
        if k in names}

    os.makedirs("models", exist_ok=True)
    model.save("models/cnn_lstm_model.keras")
    with open("models/scaler.pkl", "wb") as f:
        pickle.dump({"scaler": prep.scaler, "columns": prep.columns}, f)
    with open("models/label_encoder.pkl", "wb") as f:
        pickle.dump(prep.encoder, f)
    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    save_simulation(prep, x, y, test, rng)
    save_plots(confusion_matrix(true, pred, labels=range(len(names))), names, history)

    print(classification_report(true, pred, labels=range(len(names)), target_names=names, digits=4, zero_division=0))
    for key in ("accuracy", "macro_f1", "attack_precision", "attack_recall", "attack_f1",
                "false_positive_rate", "attack_roc_auc", "microseconds_per_flow"):
        print(f"{key:24s} {metrics[key]}")


if __name__ == "__main__":
    main()
