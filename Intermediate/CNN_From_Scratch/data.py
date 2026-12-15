import numpy as np
from datasets import load_dataset
import torch
from torch.utils.data import  Dataset, DataLoader
import torchvision.transforms as transforms


class ImageDataset(Dataset):
    def __init__(self, dataset, image_col, label_col, transform=None):
        self.dataset = dataset
        self.image_col = image_col
        self.label_col = label_col
        self.transform = transform

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        item = self.dataset[idx]
        image = item[self.image_col]
        label = int(item[self.label_col])
        if self.transform:
            image = self.transform(image)
        return image, label

def build_transforms(cfg, augment):
    steps = []
    if augment:
        steps += [
            transforms.RandomCrop(cfg['image_size'], padding=cfg['crop_padding']),
            transforms.RandomHorizontalFlip(),
        ]
    steps += [
        transforms.ToTensor(),
        transforms.Normalize(mean=cfg['mean'], std=cfg['std'])
    ]

    return transforms.Compose(steps)


def build_loaders(cfg, augment, batch_size, eval_batch_size, validation_fraction, seed, num_workers, device):
    ds = load_dataset(cfg['hub_name'])

    class_names = ds['train'].features[cfg["label_column"]].names

    split = ds['train'].train_test_split(
        test_size = validation_fraction,
        seed = seed,
        stratify_by_column = cfg["label_column"] 
    )

    train_split, val_split, test_split = split['train'], split['test'], ds['test']

    train_dataset = ImageDataset(
        train_split,
        image_col=cfg['image_column'],
        label_col=cfg['label_column'], 
        transform=build_transforms(cfg, augment)
    )
    validation_dataset = ImageDataset(
        val_split,
        image_col=cfg['image_column'],
        label_col=cfg['label_column'],        
        transform=build_transforms(cfg, augment=False)
    )
    
    test_dataset = ImageDataset(
        test_split,
        image_col=cfg['image_column'],
        label_col=cfg['label_column'],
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