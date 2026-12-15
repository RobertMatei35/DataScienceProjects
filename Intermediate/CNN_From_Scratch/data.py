import numpy as np
from datasets import load_dataset
import torch
from torch.utils.data import  Dataset, DataLoader
from torchvision.transforms import v2 as T

def hf_split_to_tensors(split, image_col, label_col):
    """Decode all images of a Hugging Face split once.
    Returns X as a uint8 tensor (N, C, H, W) and y as a long tensor (N,)."""

    X = np.stack([np.asarray(img) for img in split[image_col]])
    if X.ndim == 3:
        X = X[..., None]
    X = torch.from_numpy(X).permute(0, 3, 1, 2).contiguous()
    y = torch.tensor(split[label_col], dtype=torch.long)

    return X, y


class TensorImageDataset(Dataset):
    """Dataset serving images from pre-decoded tensors held in RAM.

    Args:
        X: uint8 tensor of shape (N, C, H, W) with all images of the split.
        y: long tensor of shape (N,) with the class labels.
        transform: optional transform applied to each image tensor
            (e.g. augmentation, conversion to float, normalization).

    Returns (image, label) pairs, where image is the transformed tensor.
    """
    def __init__(self, X, y, transform=None):
        self.X = X
        self.y = y
        self.transform = transform

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        image = self.X[idx]
        label = self.y[idx]
        if self.transform:
            image = self.transform(image)
        return image, label

def build_transforms(cfg, augment):
    steps = [T.ToImage()]
    if augment:
        steps += [
            T.RandomCrop(cfg['image_size'], padding=cfg['crop_padding']),
            T.RandomHorizontalFlip(),
        ]
    steps += [
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=cfg['mean'], std=cfg['std'])
    ]

    return T.Compose(steps)


def build_loaders(cfg, augment, batch_size, eval_batch_size, validation_fraction, seed, num_workers, device):
    ds = load_dataset(cfg['hub_name'])

    class_names = ds['train'].features[cfg["label_column"]].names

    split = ds['train'].train_test_split(
        test_size = validation_fraction,
        seed = seed,
        stratify_by_column = cfg["label_column"] 
    )

    train_split, val_split, test_split = split['train'], split['test'], ds['test']

    X_train, y_train = hf_split_to_tensors(train_split, cfg["image_column"], cfg["label_column"])
    X_val, y_val = hf_split_to_tensors(val_split, cfg["image_column"], cfg["label_column"])
    X_test, y_test = hf_split_to_tensors(test_split, cfg["image_column"], cfg["label_column"])

    train_dataset = TensorImageDataset(
        X_train,
        y_train, 
        transform=build_transforms(cfg, augment)
    )
    validation_dataset = TensorImageDataset(
        X_val,
        y_val,       
        transform=build_transforms(cfg, augment=False)
    )
    
    test_dataset = TensorImageDataset(
        X_test,
        y_test,
        transform=build_transforms(cfg, augment=False)
    )

    train_loader = DataLoader(
        train_dataset, 
        batch_size, 
        shuffle=True, 
        num_workers=num_workers, 
        persistent_workers=(num_workers > 0),
        pin_memory=(device.type == 'cuda'))
    
    validation_loader = DataLoader(
        validation_dataset, 
        eval_batch_size, 
        shuffle=False, 
        num_workers=num_workers, 
        persistent_workers=(num_workers > 0),
        pin_memory=(device.type == 'cuda'))
    
    test_loader = DataLoader(
        test_dataset, 
        eval_batch_size, 
        shuffle=False, 
        num_workers=num_workers, 
        persistent_workers=(num_workers > 0),
        pin_memory=(device.type == 'cuda'))

    return train_loader, validation_loader, test_loader, class_names

def compute_channel_stats(channels, split, image_col):
    """Per-channel mean and std of a training split, with pixel values scaled to 0–1."""
    # Compute channel statistics from the training partition only.
    channel_sum = np.zeros(channels, dtype=np.float64)
    channel_squared_sum = np.zeros(channels, dtype=np.float64)
    pixel_count = 0
    for image in split[image_col]:
        pixels = np.asarray(image, dtype=np.float32) / 255.0
        channel_sum += pixels.sum(axis=(0, 1), dtype=np.float64)
        channel_squared_sum += np.square(pixels).sum(axis=(0, 1), dtype=np.float64)
        pixel_count += pixels.shape[0] * pixels.shape[1]

    channel_mean = channel_sum / pixel_count
    channel_variance = np.maximum(channel_squared_sum / pixel_count - channel_mean ** 2, 0.0)
    channel_std = np.sqrt(channel_variance)

    return tuple(channel_mean.tolist()), tuple(channel_std.tolist())