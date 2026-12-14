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
        pin_memory=(device.type == 'cuda'))
    
    validation_loader = DataLoader(
        validation_dataset, 
        eval_batch_size, 
        shuffle=False, 
        num_workers=num_workers, 
        pin_memory=(device.type == 'cuda'))
    
    test_loader = DataLoader(
        test_dataset, 
        eval_batch_size, 
        shuffle=False, 
        num_workers=num_workers, 
        pin_memory=(device.type == 'cuda'))

    return train_loader, validation_loader, test_loader, class_names

