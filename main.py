from model import load_bert, load_distilbert
from data import get_datasets
from train import train
from evaluate import evaluate, count_params


results = {}

for name, loader_fn in [("BERT", load_bert), ("DistilBERT", load_distilbert)]:
    print(f"\n--- {name} ---")
    model, tokenizer = loader_fn()
    train_ds, test_ds = get_datasets(tokenizer, batch_size=16, max_len=256)

    train_time = train(model, train_ds, epochs=3)
    acc, f1, report = evaluate(model, test_ds)
    params = count_params(model)

    results[name] = {
        "accuracy": acc,
        "f1": f1,
        "train_time_sec": train_time,
        "params_M": params,
    }

    print(f"\n{name} results:")
    print(report)
    print(f"accuracy:   {acc:.4f}")
    print(f"f1:         {f1:.4f}")
    print(f"parameters: {params:.1f}M")
    print(f"train time: {train_time / 60:.1f} min")

    model.save_weights(f"{name.lower()}_imdb.weights.h5")
    print(f"saved {name.lower()}_imdb.weights.h5")

print("\n--- comparison ---")
for name, r in results.items():
    print(
        f"{name:12} acc={r['accuracy']:.4f}  f1={r['f1']:.4f}"
        f"  params={r['params_M']:.1f}M  time={r['train_time_sec']/60:.1f}min"
    )
