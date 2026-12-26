"""Compare CNN-LSTM with Decision Tree, SVM, ANN and CNN-only (report table 5.3).

Every model gets the same training windows and is scored on the same test flows.
Decision Tree, SVM and ANN see only the current flow; they have no notion of time.
Run train.py first.
"""
import argparse
import json

import numpy as np
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

import preprocessing as pp
from train import predict, prepare, scores, training_windows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="dataset")
    parser.add_argument("--epochs", type=int, default=8)
    args = parser.parse_args()
    args.benign, args.per_class, args.minimum, args.augment = 80_000, 15_000, 2_000, "smote"

    from tensorflow import keras
    from model import build_cnn

    keras.utils.set_random_seed(pp.SEED)
    rng = np.random.default_rng(pp.SEED)
    prep, x, y, ends = prepare(args.dataset)
    names = list(prep.encoder.classes_)
    benign = names.index("BENIGN")
    train_x, train_y = training_windows(prep, x, y, ends, args, rng)
    flow_x, test = train_x[:, -1], ends["test"]
    val = rng.choice(ends["val"], min(60_000, len(ends["val"])), replace=False)
    stop = lambda: keras.callbacks.EarlyStopping("val_loss", patience=3, restore_best_weights=True)
    results = {}

    def record(name, pred):
        results[name] = scores(y[test], pred, benign)
        r = results[name]
        print(f"{name:14s} accuracy {r['accuracy']:6.2f}  macro F1 {r['macro_f1']:6.2f}  "
              f"attack precision {r['attack_precision']:6.2f}  recall {r['attack_recall']:6.2f}", flush=True)

    record("Decision Tree", DecisionTreeClassifier(random_state=pp.SEED).fit(flow_x, train_y).predict(x[test]))
    record("SVM", LinearSVC(random_state=pp.SEED).fit(flow_x, train_y).predict(x[test]))

    ann = keras.Sequential([keras.Input((x.shape[1],)), keras.layers.Dense(128, activation="relu"),
                            keras.layers.Dense(64, activation="relu"),
                            keras.layers.Dense(len(names), activation="softmax")])
    ann.compile("adam", "sparse_categorical_crossentropy")
    ann.fit(flow_x, train_y, epochs=args.epochs, batch_size=256, verbose=0,
            validation_data=(x[val], y[val]), callbacks=[stop()])
    record("ANN", ann.predict(x[test], batch_size=8192, verbose=0).argmax(1))

    cnn = build_cnn(pp.WINDOW, x.shape[1], len(names))
    cnn.fit(train_x, train_y, epochs=args.epochs, batch_size=256, verbose=0,
            validation_data=(pp.make_windows(x, val), y[val]), callbacks=[stop()])
    record("CNN (only)", predict(cnn, x, test).argmax(1))

    record("CNN-LSTM", predict(keras.models.load_model("models/cnn_lstm_model.keras"), x, test).argmax(1))
    with open("models/comparison.json", "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
