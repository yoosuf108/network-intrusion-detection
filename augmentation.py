"""Modules 2 and 3: class balancing and synthetic traffic generation.

balanced_sample  limits the very large classes
smote            interpolates between real samples of a rare class
jitter           small scaling and noise applied to synthetic samples
gan_samples      a small GAN that learns to generate windows of one class
"""
import numpy as np
from sklearn.neighbors import NearestNeighbors


def balanced_sample(ends, y, benign_id, benign_cap, attack_cap, rng):
    """Pick at most `cap` windows per class; returns the chosen window ends."""
    chosen = []
    for c in np.unique(y):
        ids = ends[y == c]
        cap = benign_cap if c == benign_id else attack_cap
        chosen.append(rng.choice(ids, cap, replace=False) if len(ids) > cap else ids)
    return rng.permutation(np.concatenate(chosen))


def smote(x, n_new, rng, k=5):
    """Synthetic Minority Over-sampling on whole windows of one class."""
    flat = x.reshape(len(x), -1)
    if len(x) < 2:
        return np.repeat(x, n_new, axis=0)
    k = min(k, len(x) - 1)
    neighbours = NearestNeighbors(n_neighbors=k + 1).fit(flat).kneighbors(flat, return_distance=False)
    base = rng.integers(0, len(x), n_new)
    other = neighbours[base, rng.integers(1, k + 1, n_new)]
    step = rng.random((n_new, 1), dtype="float32")
    return (flat[base] + step * (flat[other] - flat[base])).reshape(n_new, *x.shape[1:])


def jitter(x, rng, scale=0.02, noise=0.005):
    factor = rng.normal(1, scale, (len(x), 1, 1)).astype("float32")
    return np.clip(x * factor + rng.normal(0, noise, x.shape).astype("float32"), 0, 1)


def gan_samples(x, n_new, steps=6000, latent=32, batch=64, seed=42):
    """Train a small GAN on windows of one class and return generated windows."""
    import tensorflow as tf
    from tensorflow.keras import layers

    tf.keras.utils.set_random_seed(seed)
    size = int(np.prod(x.shape[1:]))
    generator = tf.keras.Sequential([
        layers.Input((latent,)), layers.Dense(128, activation="relu"),
        layers.Dense(256, activation="relu"), layers.Dense(size, activation="sigmoid")])
    critic = tf.keras.Sequential([
        layers.Input((size,)), layers.Dense(256), layers.LeakyReLU(0.2), layers.Dropout(0.3),
        layers.Dense(128), layers.LeakyReLU(0.2), layers.Dense(1)])
    loss = tf.keras.losses.BinaryCrossentropy(from_logits=True)
    g_opt, d_opt = tf.keras.optimizers.Adam(2e-4, 0.5), tf.keras.optimizers.Adam(2e-4, 0.5)
    g_opt.build(generator.trainable_variables)
    d_opt.build(critic.trainable_variables)

    @tf.function
    def step(real):
        n = tf.shape(real)[0]
        with tf.GradientTape() as g_tape, tf.GradientTape() as d_tape:
            fake = generator(tf.random.normal((n, latent)), training=True)
            real_out, fake_out = critic(real, training=True), critic(fake, training=True)
            g_loss = loss(tf.ones_like(fake_out), fake_out)
            d_loss = loss(0.9 * tf.ones_like(real_out), real_out) + loss(tf.zeros_like(fake_out), fake_out)
        g_opt.apply_gradients(zip(g_tape.gradient(g_loss, generator.trainable_variables), generator.trainable_variables))
        d_opt.apply_gradients(zip(d_tape.gradient(d_loss, critic.trainable_variables), critic.trainable_variables))

    data = tf.data.Dataset.from_tensor_slices(x.reshape(len(x), size).astype("float32"))
    for real in data.shuffle(len(x)).repeat().batch(batch).take(steps):
        step(real)
    return generator(tf.random.normal((n_new, latent)), training=False).numpy().reshape(n_new, *x.shape[1:])


def oversample(x, y, minimum, rng, method="smote"):
    """Raise every class to at least `minimum` windows with synthetic samples."""
    xs, ys = [x], [y]
    for c, n in zip(*np.unique(y, return_counts=True)):
        if n >= minimum:
            continue
        real, need = x[y == c], minimum - n
        new = gan_samples(real, need) if method == "gan" and n >= 30 else smote(real, need, rng)
        xs.append(jitter(new, rng))
        ys.append(np.full(need, c, y.dtype))
    x, y = np.concatenate(xs), np.concatenate(ys)
    order = rng.permutation(len(y))
    return x[order], y[order]
