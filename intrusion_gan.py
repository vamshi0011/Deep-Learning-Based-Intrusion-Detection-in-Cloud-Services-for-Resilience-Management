"""Balance the training set with samples from a minority-class GAN."""

import numpy as np
import tensorflow as tf
from sklearn.linear_model import LogisticRegression
from tensorflow import keras

from experiment import attack_scores, evaluate


def network(width, outputs):
    return keras.Sequential([
        keras.Input(shape=(width,)),
        keras.layers.Dense(16, activation="relu"),
        keras.layers.Dense(outputs, activation="sigmoid"),
    ])


def train_gan(generator, discriminator, samples, steps=10, batch_size=32):
    """Alternate updates with separate optimizers and variable lists."""
    g_opt = keras.optimizers.Adam(learning_rate=0.0001)
    d_opt = keras.optimizers.Adam(learning_rate=0.0001)
    loss = keras.losses.BinaryCrossentropy()
    samples = tf.convert_to_tensor(samples, dtype=tf.float32)
    shape = (batch_size, samples.shape[1])
    for _ in range(steps):
        indices = tf.random.uniform((batch_size,), maxval=len(samples), dtype=tf.int32)
        real = tf.gather(samples, indices)
        fake = generator(tf.random.normal(shape))
        with tf.GradientTape() as tape:
            positive = discriminator(real)
            negative = discriminator(fake)
            d_loss = (loss(tf.ones_like(positive), positive)
                      + loss(tf.zeros_like(negative), negative)) / 2
        variables = discriminator.trainable_variables
        d_opt.apply_gradients(zip(tape.gradient(d_loss, variables), variables))

        with tf.GradientTape() as tape:
            scores = discriminator(generator(tf.random.normal(shape)))
            g_loss = loss(tf.ones_like(scores), scores)
        variables = generator.trainable_variables
        g_opt.apply_gradients(zip(tape.gradient(g_loss, variables), variables))


def augment(x, labels):
    classes, counts = np.unique(labels, return_counts=True)
    extra = int(counts.max() - counts.min())
    if not extra:
        return x, labels
    minority = classes[counts.argmin()]
    width = x.shape[1]
    generator = network(width, width)
    train_gan(generator, network(width, 1), x[np.asarray(labels) == minority])
    generated = generator(tf.random.normal((extra, width))).numpy()
    return np.vstack([x, generated]), np.concatenate([labels, np.repeat(minority, extra)])


def fit_model(x, labels):
    keras.utils.set_random_seed(42)
    features, targets = augment(x, labels)
    return LogisticRegression(max_iter=500).fit(features, targets)


def predict(x, labels, holdout):
    return fit_model(x, labels).predict(holdout)


def score(x, labels, holdout):
    return attack_scores(fit_model(x, labels), holdout)


if __name__ == "__main__":
    evaluate("gan", score, scores=True)
