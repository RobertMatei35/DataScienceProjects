from datasets import load_dataset

import torch
from torchvision.transforms import v2 as T
from torch.utils.data import Dataset, DataLoader
from config import IMAGE_COLUMN, LABEL_COLUMN, MEAN, STD, DATASET


class ImageDataset(Dataset):
    def __init__(self, split, transform=None):
        self.split = split
        self.transform = transform

    def __len__(self):
        return len(self.split)

    def __getitem__(self, idx):
        row = self.split[idx]
        image = row[IMAGE_COLUMN].convert("RGB")
        label = row[LABEL_COLUMN]
        if self.transform:
            image = self.transform(image)
        return image, label



def build_transforms(image_size, augment):
    steps = [
        T.Resize(size=(image_size, image_size))
    ]
    if augment:
        steps+= [
            T.RandomResizedCrop(image_size, scale=(0.5, 1), ratio=(0.9, 1.1)),
            T.RandomHorizontalFlip(),
            T.TrivialAugmentWide(),
        ]
    steps += [
        T.ToImage(),
        T.ToDtype(torch.float32, scale=True),
        T.Normalize(mean=MEAN, std=STD)
    ]

    return T.Compose(steps)

def build_loaders(augment, image_size, batch_size, eval_batch_size, validation_fraction, seed, num_workers, device):
    
    ds = load_dataset(DATASET)

    split = ds['train'].train_test_split(
        test_size=validation_fraction,
        seed=seed, 
        stratify_by_column=LABEL_COLUMN,
    )

    class_names = ds['train'].features[LABEL_COLUMN].names
    
    train_split, val_split, test_split = split['train'], split['test'], ds['test']

    train_dataset = ImageDataset(
        train_split,
        transform=build_transforms(image_size, augment)
    )

    val_dataset = ImageDataset(
        val_split,
        transform=build_transforms(image_size, augment=False)
    )

    test_dataset = ImageDataset(
        test_split,
        transform=build_transforms(image_size, augment=False)
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        persistent_workers=(num_workers>0),
        pin_memory=(device.type == 'cuda')
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=(num_workers>0),
        pin_memory=(device.type == 'cuda')
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=eval_batch_size,
        shuffle=False,
        num_workers=num_workers,
        persistent_workers=(num_workers>0),
        pin_memory=(device.type == 'cuda')
    )

    return train_loader, val_loader, test_loader, class_names