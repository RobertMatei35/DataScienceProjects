from pathlib import Path
import argparse 
import time
from collections import Counter

import torch
import torch.nn as nn
import torch.optim as optim

from sklearn.metrics import classification_report

from config import SEED, OUTPUT_DIR, VAL_FRACTION, NUM_WORKERS, RUNS
from utils import set_seed, get_device, count_parameters, save_json
from data import build_loaders
from model import ImageCNNDeep, build_model, build_optimizer
from engine import fit, evaluate
from plots import plot_history, plot_confusion_matrix

def main():
    parser = argparse.ArgumentParser(description="Train a CNN on an image dataset")
    parser.add_argument("--run", choices=list(RUNS), required=True)
    args = parser.parse_args()

    torch.backends.cudnn.benchmark = True

    set_seed(SEED)
    device = get_device()
    run = RUNS[args.run]
    epochs = run['epochs']
    out_dir = Path(OUTPUT_DIR) / args.run
    checkpoint_path = out_dir / "best_model.pt"

    train_loader, val_loader, test_loader, class_names = build_loaders(
        augment=run['augment'], image_size=run['image_size'], batch_size=run['batch_size'], eval_batch_size=run['eval_batch_size'],
        validation_fraction=VAL_FRACTION, seed=SEED, num_workers=NUM_WORKERS, device=device )

    if run['model'] == 'cnn6':
        model = ImageCNNDeep(3, num_classes=len(class_names), image_size=run['image_size'],
                            dropout_p=run['dropout_p'], use_batch_norm=run['use_batch_norm']).to(device)
    else:
        model = build_model(run, num_classes=len(class_names)).to(device)
    
    criterion = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, run)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs) if run['scheduler'] == 'cosine' else None

    t0 = time.time()
    history, best_val_acc = fit(model, train_loader, val_loader, criterion, optimizer, device,
                                epochs, checkpoint_path, scheduler=scheduler, freeze_bn=run['freeze_backbone'])
    train_minutes = (time.time() - t0) / 60

    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    test_loss, test_acc, labels, preds = evaluate(model, test_loader, criterion, device)
    print(f"Test accuracy: {test_acc:.4f} | test loss: {test_loss:.4f} | training_time: {train_minutes:.1f} min")

    plot_history(history, save_path= out_dir / 'learning_curves.png')
    #plot_confusion_matrix(labels, preds, class_names, title='Confussion Matrix')

    pairs = Counter((t, p) for t, p in zip(labels, preds) if t != p)
    lines = [f"{class_names[t]} -> {class_names[p]}: {n}" for (t, p), n in pairs.most_common(20)]
    (out_dir / "top_confusions.txt").write_text("\n".join(lines))
    print("\n".join(lines[:5]))


    report = classification_report(labels, preds, target_names=class_names, zero_division=0)
    print(report)
    (out_dir / "classification_report.txt").write_text(report)

    results = {
        "run": args.run,
        "seed": SEED,
        "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
        "epochs": epochs,  
        "lr": run["lr"],
        "backbone_lr": run["backbone_lr"],
        "model": run["model"],
        "scheduler": run.get("scheduler"),
        "parameter_nr": count_parameters(model),
        "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "best_val_acc": round(best_val_acc, 4),
        "test_acc": round(test_acc, 4),
        "test_loss": round(test_loss, 4),
        "train_minutes": round(train_minutes, 1)
    }

    save_json(results, out_dir/'results.json')

if __name__ == "__main__":
    main()