import json
import numpy as np
import pandas as pd
from pathlib import Path

from transformers import AutoTokenizer
import torch
from torch.utils.data import Dataset, DataLoader

from config import SEED, DATA_DIR, TEXT_COLS, TOKENIZER_NAME, RUNS

class RecallDataset(Dataset):
    def __init__(self, ids, labels):
        self.ids = ids
        self.labels = labels

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], int(self.labels[i])


def load_label_map():
    label_map = json.loads((Path(DATA_DIR) / "label_map.json").read_text(encoding="utf-8"))
    return label_map, sorted(label_map, key=label_map.get)

def load_split(name, label_map):
    """Read <name>.parquet; return the DataFrame and integer labels y."""
    df = pd.read_parquet(Path(DATA_DIR) / f"{name}.parquet")
    y = df['LABEL'].map(label_map).to_numpy()
    
    return df, y

def make_text(df, text_cols):
    """Join the chosen text columns with a space (this is what makes field ablations a config change)."""
    return df[text_cols].astype(str).agg(" ".join, axis=1).str.strip()

def load_tokenizer():
    return AutoTokenizer.from_pretrained("distilbert-base-uncased")

def tokenize_texts(texts, tok, max_len):
    return tok(texts.to_list(), truncation=True, max_length = max_len)['input_ids']

def make_collate(pad_id):
    """Return the function a DataLoader calls to turn a list of examples into one padded batch."""
    def collate(batch):
        ids, labels = zip(*batch)
        longest = max(len(x) for x in ids)
        input_ids = torch.full((len(ids), longest), pad_id, dtype=torch.long)
        attention_mask = torch.zeros((len(ids), longest), dtype=torch.bool)
        for i, x in enumerate(ids):
            input_ids[i, :len(x)] = torch.tensor(x, dtype=torch.long)
            attention_mask[i, :len(x)] = True
        return {"input_ids": input_ids,
                "attention_mask": attention_mask,
                "labels": torch.tensor(labels, dtype=torch.long)}
    return collate

def build_loaders(run_cfg, tok):
    pad_id = tok.pad_token_id
    vocab_size = len(tok)
    label_map, class_names = load_label_map()
    collate = make_collate(pad_id)

    def loader_for(name, batch_size, shuffle):
        df, y = load_split(name, label_map)
        ids = tokenize_texts(make_text(df, run_cfg["text_cols"]), tok, run_cfg['max_len'])
        generator = torch.Generator().manual_seed(SEED) if shuffle else None
        return DataLoader(RecallDataset(ids, y), batch_size=batch_size, shuffle=shuffle,
                          collate_fn=collate, num_workers=0, generator=generator)

    train_loader = loader_for("train", run_cfg["batch_size"], shuffle=True)
    val_loader = loader_for("val", run_cfg["eval_batch_size"], shuffle=False)
    test_loader = loader_for("test", run_cfg["eval_batch_size"], shuffle=False)   

    return train_loader, val_loader, test_loader, pad_id, vocab_size, class_names

def main():
    run_cfg = RUNS['tf_base']
    tok = load_tokenizer()
    label_map, class_names = load_label_map()

    train, _ = load_split("train", label_map)
    print(f"--- token lengths of the training texts (max_len = {run_cfg['max_len']}) ---")
    
    train_loader, val_loader, test_loader, pad_id, vocab_size, class_names = build_loaders(run_cfg, tok)
    print(f"--- tokenizer: pad id {pad_id}, vocab size {vocab_size}, {len(class_names)} classes ---")
    print(f"batches per epoch: train {len(train_loader)}, val {len(val_loader)}, test {len(test_loader)}")
    
    batch = next(iter(train_loader))
    for key, value in batch.items():
        print(f"{key}: shape {tuple(value.shape)}, dtype {value.dtype}")
    print("first row, first 12 ids:", batch["input_ids"][0][:12].tolist())


if __name__ == '__main__':
    main()