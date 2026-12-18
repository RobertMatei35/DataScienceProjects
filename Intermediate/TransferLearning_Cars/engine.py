import time
from pathlib import Path

import numpy as np
import torch


def train_one_epoch(model, loader, criterion, optimizer, device, freeze_bn=False):
    """Train for one pass over `loader`. Returns (average loss, accuracy)."""

    model.train()

    if freeze_bn:
        for module in model.modules():
            if isinstance(module, torch.nn.BatchNorm2d):
                module.eval()

    running_loss, correct, total = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        correct += (outputs.argmax(dim=1) == labels).sum().item()
        total += labels.size(0)

    return running_loss/total, correct/total


def evaluate(model, loader, criterion, device):
    """Evaluate on `loader` without training.
    Returns (average loss, accuracy, true labels, predictions)."""

    model.eval()

    running_loss, correct, total = 0.0, 0, 0
    true_labels, predicted_labels = [], []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            outputs = model(images)
            loss = criterion(outputs, labels)
            preds = outputs.argmax(dim=1)

            running_loss += loss.item() * labels.size(0)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

            true_labels.extend(labels.cpu().tolist())
            predicted_labels.extend(preds.cpu().tolist())

    return running_loss / total, correct / total, true_labels, predicted_labels

def fit(model, train_loader, val_loader, criterion, optimizer, device, epochs, checkpoint_path, scheduler=None, freeze_bn=False):
    """Full training: epochs of train + validate, saving the best model.
    Returns (history, best_val_acc)."""

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
    }

    best_val_acc = 0.0

    Path(checkpoint_path).parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(model, train_loader, criterion, optimizer, device, freeze_bn=freeze_bn)
        val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
        current_lr = optimizer.param_groups[0]["lr"]
        if scheduler is not None:
            scheduler.step()

        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)
        history['lr'].append(current_lr)

        marker = ""
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), checkpoint_path)
            marker = "<- best, saved"

        print(
            f"Epoch {epoch + 1}/{epochs} | "
            f"train loss {train_loss:.4f}, acc {train_acc:.4f} | "
            f"val loss {val_loss:.4f}, acc {val_acc:.4f} | "
            f"lr {current_lr:.2e} |"
            f"{time.time() - t0:.1f}s{marker}"
        )

    return history, best_val_acc