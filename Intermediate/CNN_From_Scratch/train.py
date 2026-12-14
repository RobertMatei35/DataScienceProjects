from config import DATASETS, BATCH_SIZE, EVAL_BATCH_SIZE, VAL_FRACTION, SEED, NUM_WORKERS
from utils import get_device
from data import build_loaders

device = get_device()

for name in ["fashion_mnist", "cifar10"]:
    train_loader, val_loader, test_loader, class_names = build_loaders(
        DATASETS[name],
        augment=False,
        batch_size=BATCH_SIZE,
        eval_batch_size=EVAL_BATCH_SIZE,
        validation_fraction=VAL_FRACTION,
        seed=SEED,
        num_workers=NUM_WORKERS,
        device=device,
    )
    x, y = next(iter(train_loader))
    print(f"\n{name}")
    print("  sizes  :", len(train_loader.dataset), len(val_loader.dataset), len(test_loader.dataset))
    print("  batch  :", tuple(x.shape), x.dtype, y.dtype)
    print("  mean   :", x.mean(dim=(0, 2, 3)))
    print("  std    :", x.std(dim=(0, 2, 3)))
    print("  classes:", class_names[:3], "...")