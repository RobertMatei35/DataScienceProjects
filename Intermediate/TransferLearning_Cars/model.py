import timm
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as func

##############################################
### Functions for transfer learning models ###
##############################################

def conv_block(in_ch, out_ch, use_batch_norm, dropout_p):
    """Two conv-BN-ReLU layers followed by a 2x2 max pool."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, 3, 1, padding=1),
        nn.BatchNorm2d(out_ch) if use_batch_norm else nn.Identity(),
        nn.ReLU(),
        nn.Conv2d(out_ch, out_ch, 3, 1, padding=1),
        nn.BatchNorm2d(out_ch) if use_batch_norm else nn.Identity(),
        nn.ReLU(),
        nn.MaxPool2d(2, 2),
        nn.Dropout2d(dropout_p)
    )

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

##############################################
### Functions for transfer learning models ###
##############################################
def freeze_backbone(model):
    for p in model.parameters():
        p.requires_grad = False
    for p in model.get_classifier().parameters():
        p.requires_grad = True

def build_model(run, num_classes):
    model = timm.create_model(
        run['model'],
        pretrained=run['pretrained'],
        num_classes=num_classes,
    )

    if run['freeze_backbone']:
        freeze_backbone(model)

    return model

############################################
### Build optimizer for both model types ###
############################################

def build_optimizer(model, run):
    if run['model'] == 'cnn6':
        return optim.Adam(model.parameters(), lr = run['lr'])
       
    if run['freeze_backbone']:
        trainable = [p for p in model.parameters() if p.requires_grad]
        return optim.AdamW(trainable, lr=run['lr'], weight_decay=0.01)

    head_params = list(model.get_classifier().parameters())
    head_ids = {id(p) for p in head_params}
    backbone_params = [p for p in model.parameters() if id(p) not in head_ids]

    return optim.AdamW([
            {"params": head_params, "lr": run['lr']},
            {"params": backbone_params, "lr": run['backbone_lr']}
        ],
        weight_decay=0.1)
