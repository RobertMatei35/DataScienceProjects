from datasets import load_dataset
from config import DATASETS, VAL_FRACTION, SEED
from data import compute_channel_stats

for name in ["fashion_mnist", "cifar10"]:
    cfg = DATASETS[name]
    ds = load_dataset(cfg["hub_name"])
    split = ds["train"].train_test_split(
        test_size=VAL_FRACTION, seed=SEED, stratify_by_column=cfg["label_column"]
    )
    mean, std = compute_channel_stats(cfg["channels"], split["train"], cfg["image_column"])
    print(name, "mean:", [round(m, 4) for m in mean], "std:", [round(s, 4) for s in std])