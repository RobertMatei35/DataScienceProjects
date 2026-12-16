import torch
import torch.nn as nn
import torch.nn.functional as func

def conv_block(in_ch, out_ch, use_batch_norm, dropout_p):
    """Two conv-BN-ReLU layers followed by a 2x2 max pool."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, 1, padding=1),
        nn.BatchNorm2d(out_ch) if use_batch_norm else nn.Identity(),
        nn.ReLU(),
        nn.Conv2d(out_ch, out_ch, 3, 1, padding=1),   # second conv: in and out are both out_ch
        nn.BatchNorm2d(out_ch) if use_batch_norm else nn.Identity(),
        nn.ReLU(),
        nn.MaxPool2d(2, 2),
        nn.Dropout2d(dropout_p)
    )

class ImageCNN(nn.Module):
    """Two-convolution CNN for image classification.

    ``in_channels`` sets the input image channels,
    ``num_classes`` the output classes, 
    ``image_size`` the input height and width, 
    ``dropout_p`` the regularization probability,
    ``use_batch_norm`` whether to normalize convolution outputs.
    """
    def __init__(self, in_channels=3, num_classes=10, image_size=32, dropout_p=0.0, use_batch_norm=False):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, 32, 3, 1, padding=1)
        self.batch_norm1 = nn.BatchNorm2d(32) if use_batch_norm else nn.Identity()

        self.conv2 = nn.Conv2d(32, 64, 3, 1, padding=1)
        self.batch_norm2 = nn.BatchNorm2d(64) if use_batch_norm else nn.Identity()

        self.pool = nn.MaxPool2d(2,2)
        final_size = image_size // 4

        self.fc1 = nn.Linear(64 * final_size * final_size, 128)
        self.dropout = nn.Dropout(dropout_p)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.pool(func.relu(self.batch_norm1(self.conv1(x))))
        x = self.pool(func.relu(self.batch_norm2(self.conv2(x))))
        x = torch.flatten(x, 1)
        x = func.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x

class ImageCNNDeep(nn.Module):
    """Three-convolution CNN for image classification.

    ``in_channels`` sets the input image channels,
    ``num_classes`` the output classes, 
    ``image_size`` the input height and width, 
    ``dropout_p`` the regularization probability,
    ``use_batch_norm`` whether to normalize convolution outputs.
    """
    def __init__(self, in_channels=3, num_classes=10, image_size=32, dropout_p=0.0, use_batch_norm=False):
        super().__init__()
        self.block1 = conv_block(in_channels, 32, use_batch_norm, dropout_p)
        self.block2 = conv_block(32, 64, use_batch_norm, dropout_p)
        self.block3 = conv_block(64, 128, use_batch_norm, dropout_p)

        final_size = image_size // 8

        self.fc1 = nn.Linear(128 * final_size * final_size, 128)
        self.dropout = nn.Dropout(dropout_p)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = torch.flatten(x, 1)
        x = func.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)
        return x    


MODELS = {"cnn2": ImageCNN, "cnn3": ImageCNNDeep}