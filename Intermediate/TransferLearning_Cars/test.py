from config import IMAGE_SIZE, BATCH_SIZE, EVAL_BATCH_SIZE, VAL_FRACTION, SEED, NUM_WORKERS, MEAN, STD
from utils import get_device
from data import build_loaders

import time
import matplotlib.pyplot as plt
import textwrap
import torch


def main():

    device = get_device()

    train_loader, val_loader, test_loader, class_names = build_loaders(
        augment=True, image_size=IMAGE_SIZE, batch_size=BATCH_SIZE,
        eval_batch_size=EVAL_BATCH_SIZE, validation_fraction=VAL_FRACTION,
        seed=SEED, num_workers=NUM_WORKERS, device=device)

    print("Length of the loaders:")
    print(len(train_loader.dataset))
    print(len(val_loader.dataset))
    print(len(test_loader.dataset))

    images, labels = next(iter(train_loader))

    print("\nImages characteristics: ")
    print(f"Image shape: {images.shape}")
    print(f"Image dtype: {images.dtype}")
    print(f"Label min and max: {labels.min()}, {labels.max()}")

    val_images, _ = next(iter(val_loader))

    print("Val batch mean per channel:", val_images.mean(dim=(0, 2, 3)))
    print("Val batch std per channel:", val_images.std(dim=(0, 2, 3)))

    mean = torch.tensor(MEAN).view(3, 1, 1)
    std = torch.tensor(STD).view(3, 1, 1)

    fig, axes = plt.subplots(2, 4, figsize=(14, 7))
    for ax, img, lab in zip(axes.flat, images[:8], labels[:8]):
        img = (img*std + mean).clamp(0, 1)
        ax.imshow(img.permute(1, 2, 0))
        ax.set_title("\n".join(textwrap.wrap(class_names[int(lab)], 28)), fontsize=8)
        ax.axis("off")
    plt.tight_layout()
    plt.show()

    loader_iter = iter(train_loader)
    next(loader_iter)                       

    start = time.time()
    n_images = 0
    for _ in range(20):
        batch, _ = next(loader_iter)
    n_images += batch.shape[0]
    elapsed = time.time() - start

    print("Loader speed")
    print(f"{n_images / elapsed:.1f} images/s, {elapsed / 20:.2f} s/batch")

if __name__ == '__main__':
    main()