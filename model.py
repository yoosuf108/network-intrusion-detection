"""The hybrid CNN-LSTM network and the CNN-only version used for comparison."""
from tensorflow import keras
from tensorflow.keras import layers


def _cnn(inputs):
    """Spatial features: convolutions slide over the features INSIDE each flow.

    The (1, 3) kernels never mix flows, so time is left entirely to the LSTM.
    """
    x = layers.Reshape((*inputs.shape[1:], 1))(inputs)
    x = layers.Conv2D(32, (1, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((1, 2))(x)
    x = layers.Conv2D(64, (1, 3), padding="same", activation="relu")(x)
    x = layers.MaxPooling2D((1, 2))(x)
    return layers.Reshape((x.shape[1], x.shape[2] * x.shape[3]))(x)


def build_cnn_lstm(window, features, classes):
    inputs = keras.Input((window, features))
    x = _cnn(inputs)
    x = layers.Dense(64, activation="relu")(x)
    x = layers.LSTM(64)(x)                          # temporal pattern across flows
    x = layers.Dropout(0.3)(x)
    x = layers.Dense(64, activation="relu")(x)
    outputs = layers.Dense(classes, activation="softmax")(x)
    return _compile(keras.Model(inputs, outputs, name="cnn_lstm"))


def build_cnn(window, features, classes):
    inputs = keras.Input((window, features))
    x = layers.Flatten()(_cnn(inputs)[:, -1:, :])   # current flow only, no history
    x = layers.Dense(64, activation="relu")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(classes, activation="softmax")(x)
    return _compile(keras.Model(inputs, outputs, name="cnn"))


def _compile(model):
    model.compile(keras.optimizers.Adam(1e-3), "sparse_categorical_crossentropy", metrics=["accuracy"])
    return model
