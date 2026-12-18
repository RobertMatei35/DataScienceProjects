SEED = 42
VAL_FRACTION = 0.2
OUTPUT_DIR = 'outputs'
DATASET = 'tanganke/stanford_cars'
IMAGE_COLUMN = 'image'
LABEL_COLUMN = 'label'
IMAGE_SIZE = 288
BATCH_SIZE = 32
EVAL_BATCH_SIZE = 128
NUM_WORKERS = 2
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
        "epochs": 30,
        "lr": 1e-3,
        "backbone_lr": 3e-4,
        "scheduler": "cosine",
        "augment": True,
    },
    "finetune_288": {               #Resnet retrained
        "model": "resnet18.a1_in1k",
        "pretrained": True,
        "freeze_backbone": False,
        "epochs": 20,
        "lr": 1e-3,
        "backbone_lr": 3e-4,
        "scheduler": "cosine",
        "augment": True,
    },
}