SEED = 42
VAL_FRACTION = 0.2
BATCH_SIZE = 128
EVAL_BATCH_SIZE = 256
NUM_WORKERS = 2
OUTPUT_DIR = "outputs"


DATASETS= {
    "fashion_mnist":{
        "hub_name": "zalando-datasets/fashion_mnist",
        "image_column": "image",
        "label_column": "label",
        "channels": 1,
        "image_size": 28,
        "mean": (0.2862,),
        "std": (0.3531,),
        "baseline_epochs": 10,
        "final_epochs": 15,
        "final_cosine_epochs": 15,
        "final_cosine_deep_epochs": 15,
        "crop_padding": 2,
        },
    "cifar10":{
        "hub_name": "uoft-cs/cifar10",
        "image_column": "img",
        "label_column": "label",
        "channels": 3,
        "image_size": 32,
        "mean": (0.4914, 0.4822, 0.4465),
        "std": (0.2470, 0.2435, 0.2616),
        "baseline_epochs": 10,
        "final_epochs": 50,
        "final_cosine_epochs": 50,
        "final_cosine_deep_epochs": 50,
        "crop_padding": 4,
    }
}

RUNS = {
    "baseline":{
        "dropout_p": 0.0,
        "use_batch_norm": False,
        "augment": False,
        "lr": 1e-3,
        "scheduler": None,
        "model": 'cnn2',
    },
    "final":{
        "dropout_p": 0.2,
        "use_batch_norm": True,
        "augment": True,
        "lr": 1e-3,
        "scheduler": None,
        "model": 'cnn2',
    },
    "final_cosine":{
            "dropout_p": 0.2,
            "use_batch_norm": True,
            "augment": True,
            "lr": 1e-3,
            "scheduler": "cosine",
            "model": 'cnn2',
    },
    "final_cosine_deep":{
                "dropout_p": 0.2,
                "use_batch_norm": True,
                "augment": True,
                "lr": 1e-3,
                "scheduler": "cosine",
                "model": 'cnn3',
        }
}