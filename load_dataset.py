import os
import pandas as pd


def load_conll_file(path):
    """Load a CoNLL-style file into a DataFrame of token and label sequences."""
    samples = []
    tokens = []
    labels = []

    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if tokens:
                    samples.append({"tokens": tokens, "labels": labels})
                tokens = []
                labels = []
                continue
            try:
                token, label = line.rsplit(maxsplit=1)
            except ValueError:
                continue
            tokens.append(token)
            labels.append(label)

    if tokens:
        samples.append({"tokens": tokens, "labels": labels})

    df = pd.DataFrame(samples)
    df["sentence_idx"] = df.index
    return df


def load_dataset(path):
    """Load train, valid, and test splits from a dataset directory."""
    return {
        split: load_conll_file(os.path.join(path, f"{split}.txt"))
        for split in ("train", "valid", "test")
    }
