import time
from pathlib import Path
import random

import numpy as np
import torch
from sklearn.metrics import f1_score

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

def get_device():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using: {device}")
    if device.type == 'cuda':
        print(f"GPU name: {torch.cuda.get_device_name(0)}")

    return device

def train_one_epoch(model, loader, criterion, optimizer, device, scheduler, clip_norm):
    """Train for one pass over `loader`. Returns (average loss, accuracy)."""
    model.train()
    running_loss, correct, total = 0.0, 0, 0
    for batch in loader:
        input_ids = batch['input_ids'].to(device, non_blocking=True)
        mask = batch['attention_mask'].to(device, non_blocking=True)
        labels = batch['labels'].to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(input_ids, mask)
        loss = criterion(outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)

        optimizer.step()
        if scheduler is not None:
            scheduler.step()

        running_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return running_loss/total, correct/total


def evaluate_transf(model, loader, criterion, device):
    """Evaluate on `loader` without training.
    Returns (average loss, accuracy, true labels, predictions)."""

    model.eval()

    running_loss, correct, total = 0.0, 0, 0
    true_labels, predicted_labels = [], []

    with torch.no_grad():
        for batch in loader:
            input_ids = batch['input_ids'].to(device, non_blocking=True)
            mask = batch['attention_mask'].to(device, non_blocking=True)
            labels = batch['labels'].to(device, non_blocking=True)

            outputs = model(input_ids, mask)
            loss = criterion(outputs, labels)
            preds = outputs.argmax(dim=1)

            running_loss += loss.item() * labels.size(0)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            true_labels.extend(labels.cpu().tolist())
            predicted_labels.extend(preds.cpu().tolist())

        macro_f1 = f1_score(true_labels, predicted_labels, average='macro', zero_division=0)

    return running_loss / total, correct / total, macro_f1, true_labels, predicted_labels

def fit(model, train_loader, val_loader, criterion, optimizer, scheduler, device, epochs, clip_norm, patience, checkpoint_path):
    """Full training: epochs of train + validate, saving the best model.
    Returns (history, best_macro_f1)."""

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "macro_f1": [],
        "lr": [],
    }

    best_macro_f1, best_epoch = 0.0, 0

    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, scheduler, clip_norm)
        val_loss, val_acc, macro_f1, _, _ = evaluate_transf(model, val_loader, criterion, device)
        
        current_lr = optimizer.param_groups[0]["lr"]

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['macro_f1'].append(macro_f1)
        history['lr'].append(current_lr)

        marker = ""
        if macro_f1 > best_macro_f1:
            best_macro_f1 = macro_f1
            best_epoch = epoch
            torch.save(model.state_dict(), checkpoint_path)
            marker = "<- best, saved"

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"train loss {train_loss:.4f}, acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f}, acc {val_acc:.4f} | "
            f"macro-F1 {macro_f1:.4f} | "
            f"lr {current_lr:.2e} |"
            f"{time.time() - t0:.1f}s{marker}"
        )

        if epoch - best_epoch >= patience:
            print(f"early stop: no improvement for {patience} epochs")
            break

    return history, best_macro_f1