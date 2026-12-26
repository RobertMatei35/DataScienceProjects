import json
from pathlib import Path

import torch
import torch.nn as nn

from config import BASELINES, RUNS
from data import load_tokenizer, build_loaders, load_label_map, load_split, make_text
from baselines import evaluate, run_tfidf, top_confusions
from engine import get_device, evaluate_transf
from transformer import TransformerClassifier
from train import DistilBertClassifier

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs" / "test"

def report(name, y_true, y_pred, class_names, results):
    metrics = evaluate(y_true, y_pred, class_names)
    results[name] = {
        key: metrics[key] for key in ("accuracy", "macro_f1", "weighted_f1")
    }
    (OUT / f"{name}_report.txt").write_text(metrics['report'], encoding="utf-8")
    lines = [f"{c:5d}  {t}  ->  {p}" for t, p, c in top_confusions(metrics["conf_matrix"], class_names)]
    (OUT / f"{name}_confusions.txt").write_text("\n".join(lines), encoding="utf-8")
    print(f"{name:15s} accuracy {metrics['accuracy']:.3f} | macro-F1 {metrics['macro_f1']:.3f}")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    results = {}
    label_map, class_names = load_label_map()

    # TF-IDF was not saved to disk, so fit it again on the training set (same settings as before)
    cfg = BASELINES["baseline_tfidf"]
    train, y_train = load_split("train", label_map)
    test, y_test = load_split("test", label_map)
    y_pred, _ = run_tfidf(cfg, make_text(train, cfg["text_cols"]), y_train, make_text(test, cfg["text_cols"]))
    report("tfidf", y_test, y_pred, class_names, results)

    # the neural models are loaded from their saved checkpoints
    device = get_device()
    tok = load_tokenizer()
    criterion = nn.CrossEntropyLoss()
    for run_name in ("tf_base", "distilbert_ft"):
        cfg = RUNS[run_name]
        _, _, test_loader, pad_id, vocab_size, class_names = build_loaders(run_cfg=cfg, tok=tok)
        if cfg.get("model_type") == "distilbert":
            model = DistilBertClassifier(len(class_names))
        else:
            model = TransformerClassifier(vocab_size, pad_id, len(class_names), cfg["d_model"], cfg["n_layers"],
                                          cfg["n_heads"], cfg["d_ff"], cfg["dropout"], cfg["max_len"],
                                          cfg["pos_type"], cfg["pool"])
        checkpoint = ROOT / "outputs" / run_name / "best_model.pt"
        model.load_state_dict(torch.load(checkpoint, map_location=device))
        model.to(device)
        _, _, _, y_true, y_pred = evaluate_transf(model, test_loader, criterion, device)
        report(run_name, y_true, y_pred, class_names, results)

    (OUT / "test_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

if __name__ == "__main__":
    main()