import numpy as np
from datasets import load_dataset
from collections import Counter


def dataset_stats(split):
    texts = split["text"]
    labels = split["label"]

    lengths = [len(t.split()) for t in texts]
    label_counts = Counter(labels)
    total = len(texts)

    words = set()
    for t in texts[:5000]:  #vocab from first 5k to keep it fast
        words.update(t.lower().split())

    return {
        "total": total,
        "label_dist": {k: round(v / total, 3) for k, v in label_counts.items()},
        "avg_len": round(np.mean(lengths), 1),
        "median_len": round(np.median(lengths), 1),
        "max_len": max(lengths),
        "min_len": min(lengths),
        "vocab_size": len(words),
    }


def load_sst2():
    ds = load_dataset("sst2")
    #sst2 uses "sentence" not "text", normalize it
    def rename(batch):
        return {"text": batch["sentence"], "label": batch["label"]}
    train = ds["train"].map(rename, batched=True, remove_columns=["sentence", "idx"])
    val = ds["validation"].map(rename, batched=True, remove_columns=["sentence", "idx"])
    return {"train": train, "test": val}


datasets_to_compare = {
    "imdb": lambda: load_dataset("imdb"),
    "sst2": load_sst2,
    "yelp_polarity": lambda: load_dataset("yelp_polarity"),
}

label_names = {
    0: "neg",
    1: "pos",
}

print(f"{'dataset':<18} {'split':<8} {'total':>8} {'neg%':>6} {'pos%':>6} {'avg_len':>8} {'median':>7} {'max':>6} {'vocab':>7}")
print("-" * 82)

all_vocabs = {}

for name, loader in datasets_to_compare.items():
    try:
        ds = loader()
    except Exception as e:
        print(f"{name}: failed to load — {e}")
        continue

    for split_name in ["train", "test"]:
        if split_name not in ds:
            continue
        s = dataset_stats(ds[split_name])
        neg = s["label_dist"].get(0, 0)
        pos = s["label_dist"].get(1, 0)
        print(
            f"{name:<18} {split_name:<8} {s['total']:>8,} {neg:>6.1%} {pos:>6.1%}"
            f" {s['avg_len']:>8.1f} {s['median_len']:>7.1f} {s['max_len']:>6} {s['vocab_size']:>7,}"
        )

        if split_name == "train":
            all_vocabs[name] = set()
            for t in ds["train"]["text"][:5000]:
                all_vocabs[name].update(t.lower().split())

print()

#pairwise vocab overlap
names = list(all_vocabs.keys())
if len(names) >= 2:
    print("vocab overlap (jaccard, train sets, first 5k samples):")
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = all_vocabs[names[i]], all_vocabs[names[j]]
            jaccard = len(a & b) / len(a | b)
            print(f"  {names[i]} vs {names[j]}: {jaccard:.3f}")
