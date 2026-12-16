SEED = 42
VAL_FRACTION = 0.2
OUTPUT_DIR = 'outputs'
DATASET = 'tanganke/stanford_cars'
IMAGE_COLUMN = 'image'
IMAGE_LABEL = 'label'
IMAGE_SIZE = 224
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

RUNS = {
    "scratch": {                #Model created from scratch
        "model": "cnn6",
        "pretrained": False,
        "freeze_backbone": False,
        "epochs": 50,
        "lr": 1e-03,
        "backbone_lr": None,
        "scheduler": "cosine",
        "augment": True,
        "dropout_p": 0.2,
        "use_batch_norm": True
    },
    "head_only": {              #Resnet model with only last layer changed
        "model": "resnet18.a1_in1k",
        "pretrained": True,
        "freeze_backbone": True,
        # "image_size": 224,
        "epochs": 10,
        "lr": 1e-3,
        "backbone_lr": None,
        "scheduler": "cosine",
        "augment": True,
    },
    "finetune": {               #Resnet with last few layers retrained
        "model": "resnet18.a1_in1k",
        "pretrained": True,
        "freeze_backbone": False,
        "image_size": 224,
        "epochs": 20,
        "lr": 1e-3,
        "backbone_lr": 1e-4,
        "scheduler": "cosine",
        "augment": True,
    },
}