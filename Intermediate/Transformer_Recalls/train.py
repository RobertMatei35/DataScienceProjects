import time
import argparse, json, time
from pathlib import Path
import matplotlib.pyplot as plt

from config import SEED, RUNS, TOKENIZER_NAME
from data import load_tokenizer, build_loaders
from engine import set_seed, get_device, fit, evaluate_transf
from baselines import evaluate, save_outputs

from transformer import TransformerClassifier
from transformers import AutoModelForSequenceClassification
import torch
import torch.nn as nn
import torch.optim as optim

def build_scheduler(optimizer, warmup_steps, total_steps):
    def factor(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        else:
            return max(0.0, (total_steps - step) / max(1, total_steps - warmup_steps))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

def save_curves(out_dir, run_name, history):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4))

    left.plot(epochs, history["train_loss"], label="train")
    left.plot(epochs, history["val_loss"], label="val")
    left.set_title("loss")

    right.plot(epochs, history["train_acc"], label="train accuracy")
    right.plot(epochs, history["val_acc"], label="val accuracy")
    right.plot(epochs, history["macro_f1"], label="val macro-F1")
    right.set_title("accuracy and macro-F1")

    for ax in (left, right):
        ax.set_xlabel("epoch")
        ax.legend()

    fig.suptitle(run_name)
    fig.tight_layout()
    fig.savefig(out_dir / "learning_curves.png", dpi=150)
    plt.close(fig)

class DistilBertClassifier(nn.Module):
    """Pretrained DistilBERT with the same call and output as TransformerClassifier."""
    def __init__(self, n_classes):
        super().__init__()
        self.model = AutoModelForSequenceClassification.from_pretrained(TOKENIZER_NAME, num_labels=n_classes)

    def forward(self, input_ids, attention_mask):
        return self.model(input_ids=input_ids, attention_mask=attention_mask).logits

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run_name = args.run
    cfg = RUNS[run_name]
    

    out_dir = Path(__file__).resolve().parent / "outputs" / run_name
    if out_dir.exists():
        raise SystemExit(f"{out_dir} already exists: choose another run")
    out_dir.mkdir(parents=True)

    checkpoint_path = out_dir / "best_model.pt" 

    set_seed(SEED)
    device = get_device()

    tok = load_tokenizer()
    train_loader, val_loader, test_loader, pad_id, vocab_size, class_names = build_loaders(run_cfg=cfg, tok=tok)

    if cfg.get('model_type') == 'distilbert':
        model = DistilBertClassifier(len(class_names))
    else:    
        model = TransformerClassifier(vocab_size, pad_id, len(class_names), cfg['d_model'], cfg['n_layers'], cfg['n_heads'], cfg['d_ff'], cfg['dropout'], cfg['max_len'], cfg['pos_type'], cfg['pool'])
    model = model.to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=cfg['lr'], weight_decay=cfg['weight_decay'])

    total_steps = cfg['epochs'] * len(train_loader)
    scheduler = build_scheduler(optimizer, cfg['warmup_steps'], total_steps)

    t0 = time.time()
    history, best_macro_f1 = fit(model, train_loader, val_loader, criterion, optimizer, scheduler, device, epochs=cfg['epochs'], clip_norm=cfg['clip_norm'], patience=cfg['patience'], checkpoint_path=checkpoint_path)
    fit_seconds = round(time.time() - t0)

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    _, _, _, y_val, y_pred = evaluate_transf(model, val_loader, criterion, device)

    metrics = evaluate(y_val, y_pred, class_names)

    extras = {
        "best_epoch": history["macro_f1"].index(best_macro_f1) + 1,
        "epochs_run": len(history["macro_f1"]),
        "n_params": sum(p.numel() for p in model.parameters()),
        "n_train": len(train_loader.dataset),
        "n_val": len(y_val),
        "fit_seconds": fit_seconds,
    }

    save_outputs(out_dir, run_name, cfg, metrics, extras)
    print(extras, f"| val accuracy {metrics['accuracy']:.3f}, macro-F1 {metrics['macro_f1']:.3f}")

    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    save_curves(out_dir, run_name, history)


if __name__ == "__main__":
    main()