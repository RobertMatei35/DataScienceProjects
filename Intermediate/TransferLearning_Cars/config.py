SEED = 42
VAL_FRACTION = 0.2
OUTPUT_DIR = 'outputs'
DATASET = 'tanganke/stanford_cars'
IMAGE_COLUMN = 'image'
LABEL_COLUMN = 'label'
NUM_WORKERS = 2
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)

RUNS = {
    "scratch": {                #Model created from scratch
        "model": "cnn6",
        "pretrained": False,
        "freeze_backbone": False,
        "image_size": 128,
        "batch_size": 32,
        "eval_batch_size": 64,
        "epochs": 20,
        "lr": 3e-04,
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
        "image_size": 244,
        "batch_size": 128,
        "eval_batch_size": 256,
        "epochs": 20,
        "lr": 1e-3,
        "backbone_lr": None,
        "scheduler": "cosine",
        "augment": True,
    },
    "finetune": {               #Resnet retrained
        "model": "resnet18.a1_in1k",
        "pretrained": True,
        "freeze_backbone": False,
        "image_size": 244,
        "batch_size": 128,
        "eval_batch_size": 256,
        "epochs": 30,
        "lr": 1e-3,
        "backbone_lr": 3e-4,
        "scheduler": "cosine",
        "augment": True,
    },
    "finetune_288": {               #Resnet with 288 img size retrained
        "model": "resnet18.a1_in1k",
        "pretrained": True,
        "freeze_backbone": False,
        "image_size": 288,
        "batch_size": 64,
        "eval_batch_size": 128,
        "epochs": 20,
        "lr": 1e-3,
        "backbone_lr": 3e-4,
        "scheduler": "cosine",
        "augment": True,
    },
    "resnet50_288": {               #Resnet50 with 288 img size retrained
        "model": "resnet50.a1_in1k",
        "pretrained": True,
        "freeze_backbone": False,
        "image_size": 288,
        "batch_size": 16,
        "eval_batch_size": 32,
        "epochs": 10,
        "lr": 1e-3,
        "backbone_lr": 3e-4,
        "scheduler": "cosine",
        "augment": True,
    },
}