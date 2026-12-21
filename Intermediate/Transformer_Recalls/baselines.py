import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from config import SEED, DATA_DIR, BASELINES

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

def evaluate(y_true, y_pred, class_names):
    """Return a dict: accuracy, macro_f1, weighted_f1, plus the report text and confusion matrix."""

    evaluation_dict = {}
    labels = list(range(len(class_names)))

    accuracy = accuracy_score(y_true, y_pred)
    evaluation_dict['accuracy'] =  accuracy
    macro_f1 = f1_score(y_true, y_pred, labels=labels, average='macro', zero_division=0)
    evaluation_dict['macro_f1'] =  macro_f1
    weighted_f1 = f1_score(y_true, y_pred, labels=labels, average='weighted' ,zero_division=0)
    evaluation_dict['weighted_f1'] = weighted_f1
    report = classification_report(y_true, y_pred, labels=labels, target_names=class_names, digits=3, zero_division=0)
    evaluation_dict['report'] = report
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    evaluation_dict['conf_matrix'] =  cm
    evaluation_dict['class_names'] = class_names

    return evaluation_dict
    
def top_confusions(cm, class_names, k=10):
    """The k largest off-diagonal cells as (true, predicted, count)."""
    pairs = [(class_names[i], class_names[j], int(cm[i, j]))
             for i in range(len(cm)) for j in range(len(cm)) if i != j and cm[i, j] > 0]
    return sorted(pairs, key=lambda p: p[2], reverse=True)[:k]


# def top_words(cm, class_names, k=10):


def run_majority(y_train, y_val, class_names):
    """Predict the most frequent training class for every validation example."""
    
    majority = np.bincount(y_train).argmax()
    y_pred = np.full(len(y_val), majority)
    extras = {"majority_class": class_names[majority], "n_features": 0}

    return y_pred, extras

def run_tfidf(cfg, train_text, y_train, val_text):
    vec = TfidfVectorizer(ngram_range=cfg['ngram_range'], min_df=cfg['min_df'], sublinear_tf=True)
    X_train = vec.fit_transform(train_text)
    X_val = vec.transform(val_text)
    clf = LogisticRegression(C=cfg['C'], class_weight='balanced', max_iter=1000)
    clf.fit(X_train, y_train)

    return clf.predict(X_val), {"n_features": X_train.shape[1]}


def save_outputs(out_dir, run_name, cfg, metrics, extras):
    """results.json, classification_report.txt, confusion_matrix.png, top_confusions.txt (+ top_words.txt)."""
    class_names = metrics["class_names"]
    scalars = {k: v for k, v in extras.items() if k != "top_words"}
    results = {"run": run_name, "params": cfg, "n_classes": len(class_names),
               "val_accuracy": metrics["accuracy"], "val_macro_f1": metrics["macro_f1"],
               "val_weighted_f1": metrics["weighted_f1"], **scalars}
    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    (out_dir / "classification_report.txt").write_text(metrics["report"], encoding="utf-8")

    cm = metrics["conf_matrix"]
    lines = [f"{c:5d}  {t}  ->  {p}" for t, p, c in top_confusions(cm, class_names)]
    (out_dir / "top_confusions.txt").write_text("\n".join(lines), encoding="utf-8")

    if "top_words" in extras:                      # dict: class name -> list of words
        lines = [f"{c}: {', '.join(w)}" for c, w in extras["top_words"].items()]
        (out_dir / "top_words.txt").write_text("\n".join(lines), encoding="utf-8")

    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(12, 10))
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0, vmax=1)
    ticks = range(len(class_names))
    ax.set_xticks(ticks); ax.set_xticklabels(class_names, rotation=90)
    ax.set_yticks(ticks); ax.set_yticklabels(class_names)
    ax.set_xlabel("predicted"); ax.set_ylabel("true")
    ax.set_title(f"{run_name}: validation, each row sums to 1")
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    fig.savefig(out_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    print("saved to", out_dir)

    

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run_name = args.run
    cfg = BASELINES[run_name]

    out_dir = Path(__file__).resolve().parent / "outputs" / run_name
    if out_dir.exists():
        raise SystemExit(f"{out_dir} already exists: choose a new run name")
    out_dir.mkdir(parents=True)

    label_map, class_names = load_label_map()
    train, y_train = load_split('train', label_map)
    val, y_val = load_split('val', label_map)

    t0 = time.time()
    if cfg["kind"] == "majority":
        y_pred, extras = run_majority(y_train, y_val, class_names)
    elif cfg["kind"] == "tfidf":
        train_text = make_text(train, cfg['text_cols'])
        val_text = make_text(val, cfg['text_cols'])
        y_pred, extras = run_tfidf(cfg, train_text, y_train, val_text)
    else:
        raise ValueError(f"unknown kind: {cfg['kind']}")
    extras["fit_seconds"] = round(time.time() - t0, 1)
    extras["n_train"] = int(len(y_train))
    extras["n_val"] = int(len(y_val))

    metrics = evaluate(y_val, y_pred, class_names)
    save_outputs(out_dir, run_name, cfg, metrics, extras)
    print(extras, f"| val accuracy {metrics['accuracy']:.3f}, macro-F1 {metrics['macro_f1']:.3f}")

if __name__ == "__main__":
    main()
