import tensorflow as tf
from transformers import create_optimizer
import time


def train(model, train_ds, epochs=3, lr=2e-5):
    num_steps = len(train_ds) * epochs
    warmup_steps = num_steps // 10

    optimizer, _ = create_optimizer(
        init_lr=lr,
        num_warmup_steps=warmup_steps,
        num_train_steps=num_steps,
        weight_decay_rate=0.01,
    )

    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    model.compile(optimizer=optimizer, loss=loss_fn, metrics=["accuracy"])

    start = time.time()
    model.fit(train_ds, epochs=epochs)
    elapsed = time.time() - start
    return elapsed
