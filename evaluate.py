import numpy as np
from sklearn.metrics import accuracy_score, f1_score, classification_report


def evaluate(model, test_ds):
    logits = model.predict(test_ds)
    pred_labels = np.argmax(logits, axis=1)

    true_labels = np.concatenate([y.numpy() for _, y in test_ds], axis=0)

    acc = accuracy_score(true_labels, pred_labels)
    f1 = f1_score(true_labels, pred_labels, average="weighted")
    report = classification_report(
        true_labels, pred_labels, target_names=["negative", "positive"]
    )
    return acc, f1, report


def count_params(model):
    return model.hf.num_parameters() / 1e6
