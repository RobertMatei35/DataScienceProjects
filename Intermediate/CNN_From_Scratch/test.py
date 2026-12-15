from config import DATASETS, BATCH_SIZE, EVAL_BATCH_SIZE, VAL_FRACTION, SEED
from utils import get_device
from data import build_loaders

device = get_device()
for name in ["fashion_mnist", "cifar10"]:
    train_loader, val_loader, test_loader, class_names = build_loaders(
        DATASETS[name], augment=False, batch_size=BATCH_SIZE, eval_batch_size=EVAL_BATCH_SIZE,
        validation_fraction=VAL_FRACTION, seed=SEED, num_workers=0, device=device)
    x, y = next(iter(train_loader))
    print(name, len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset),
          tuple(x.shape), x.dtype, y.dtype, x.mean(dim=(0, 2, 3)), x.std(dim=(0, 2, 3)))