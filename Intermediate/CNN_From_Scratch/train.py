import torch.nn as nn
import torch.optim as optim
from config import DATASETS, RUNS, BATCH_SIZE, EVAL_BATCH_SIZE, VAL_FRACTION, SEED, NUM_WORKERS
from utils import set_seed, get_device, count_parameters
from data import build_loaders
from model import ImageCNN
from engine import fit, evaluate

set_seed(SEED)
device = get_device()
cfg, run = DATASETS["cifar10"], RUNS["baseline"]

train_loader, val_loader, test_loader, class_names = build_loaders(
    cfg, augment=run["augment"], batch_size=BATCH_SIZE, eval_batch_size=EVAL_BATCH_SIZE,
    validation_fraction=VAL_FRACTION, seed=SEED, num_workers=NUM_WORKERS, device=device)

model = ImageCNN(cfg["channels"], len(class_names), cfg["image_size"],
                 dropout_p=run["dropout_p"], use_batch_norm=run["use_batch_norm"]).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=run["lr"])

history, best_val_acc = fit(model, train_loader, val_loader, criterion, optimizer,
                            device, epochs=2, checkpoint_path="outputs/test/model.pt")

test_loss, test_acc, labels, preds = evaluate(model, test_loader, criterion, device)
print(test_acc)

from plots import plot_history, plot_confusion_matrix

plot_history(history)
plot_confusion_matrix(labels, preds, class_names, title="Confusion Matrix test run")
# plot_history(history, title="saved", save_path="outputs/test/curves.png")   # check the file appears