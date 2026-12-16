from pathlib import Path
import argparse
import time

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import classification_report

from config import DATASETS, RUNS, BATCH_SIZE, EVAL_BATCH_SIZE, VAL_FRACTION, SEED, NUM_WORKERS, OUTPUT_DIR
from utils import set_seed, get_device, count_parameters, save_json
from data import build_loaders
from model import MODELS
from engine import fit, evaluate
from plots import plot_history, plot_confusion_matrix




def main():
    parser = argparse.ArgumentParser(description='Train a CNN on an image dataset')
    parser.add_argument('--dataset', choices=list(DATASETS), required=True)
    parser.add_argument('--run', choices=list(RUNS), required=True)
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True

    set_seed(SEED)
    device = get_device() 
    cfg, run = DATASETS[args.dataset], RUNS[args.run]
    epochs=cfg[f'{args.run}_epochs']
    out_dir = Path(OUTPUT_DIR)/f"{args.dataset}_{args.run}"
    checkpoint_path = out_dir / "best_model.pt"

    train_loader, val_loader, test_loader, class_names = build_loaders(
        cfg, augment=run["augment"], batch_size=BATCH_SIZE, eval_batch_size=EVAL_BATCH_SIZE,
        validation_fraction=VAL_FRACTION, seed=SEED, num_workers=NUM_WORKERS, device=device)

    model = MODELS[run["model"]](cfg["channels"], len(class_names), cfg["image_size"],
                    dropout_p=run["dropout_p"], use_batch_norm=run["use_batch_norm"]).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=run["lr"])
    scheduler = None
    if run.get("scheduler") == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)


    t0 = time.time()
    history, best_val_acc = fit(model, train_loader, val_loader, criterion, optimizer,
                                device, epochs=epochs, checkpoint_path=checkpoint_path, scheduler=scheduler)
    train_minutes = (time.time() - t0) / 60

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    test_loss, test_acc, labels, preds = evaluate(model, test_loader, criterion, device)
    print(f"Test accuracy: {test_acc:.4f} | test loss: {test_loss:.4f} | training time: {train_minutes:.1f} min")

    plot_history(history, save_path=out_dir / "learning_curves.png")
    plot_confusion_matrix(labels, preds, class_names, title="Confusion Matrix test run", save_path=out_dir / "confusion_matrix.png")
    # plot_history(history, title="saved", save_path="outputs/test/curves.png")   # check the file appears

    report = classification_report(labels, preds, target_names=class_names)
    print(report)
    (out_dir / "classification_report.txt").write_text(report)

    results = {
        "dataset": args.dataset,
        "run": args.run,
        "epochs": epochs,
        "parameter_nr": count_parameters(model),
        "best_val_acc": round(best_val_acc, 4),
        "test_acc": round(test_acc, 4),
        "test_loss": round(test_loss, 4),
        "train_minutes": round(train_minutes, 1),
        "seed": SEED,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "scheduler": run.get("scheduler"),
        "lr": run["lr"],
        "model": run["model"]
    }

    save_json(results, out_dir/'results.json')

if __name__ == '__main__':  
    main()
