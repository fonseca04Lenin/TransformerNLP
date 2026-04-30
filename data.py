from datasets import load_dataset


def get_datasets(tokenizer, batch_size=16, max_len=256):
    raw = load_dataset("imdb")

    def tokenize_fn(batch):
        return tokenizer(
            batch["text"],
            truncation=True,
            padding="max_length",
            max_length=max_len,
        )

    tokenized = raw.map(tokenize_fn, batched=True, remove_columns=["text"])

    train_ds = tokenized["train"].to_tf_dataset(
        columns=["input_ids", "attention_mask"],
        label_cols=["label"],
        shuffle=True,
        batch_size=batch_size,
    )
    test_ds = tokenized["test"].to_tf_dataset(
        columns=["input_ids", "attention_mask"],
        label_cols=["label"],
        shuffle=False,
        batch_size=batch_size,
    )
    return train_ds, test_ds
