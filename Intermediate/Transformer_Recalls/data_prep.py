import json
import csv
import re
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedGroupKFold
from config import SEED, DATA_DIR, TEXT_COLS


EXPECTED_FIELDS = 29
MIN_WORDS = 20
MIN_CLASS_COUNT = 300
MULTI_LABEL_POLICY = 'single-only'

def report(step, df):
    print(f"{step}: {len(df):,} rows")

def load_raw(data_dir):
    """Read both files and attach the column names."""

    field_names = re.findall(
        r"(?m)^\s*\d+\s+([A-Z][A-Z0-9_]*)\b",
        (data_dir / "RCL.txt").read_text(encoding="utf-8"),
    )

    pre_2010_df = pd.read_csv(data_dir / 'FLAT_RCL_PRE_2010.txt',
                              sep='\t',
                              header=None,
                              names=field_names,
                              dtype='string',
                              quoting=csv.QUOTE_NONE)

    post_2010_df = pd.read_csv(data_dir / 'FLAT_RCL_POST_2010.txt',
                               sep='\t',
                               header=None,
                               names=field_names,
                               dtype='string',
                               quoting=csv.QUOTE_NONE)

    df = pd.concat([pre_2010_df, post_2010_df], join='outer', ignore_index=True)

    return df

def keep_vehicle_rows(df):
    """Vehicle recalls only"""
    df = df[df['RCLTYPECD'] == 'V'].copy()

    return df

def build_text_and_label(df, text_cols):
    """Build TEXT from the three fields; LABEL = text before the first ':' in COMPNAME."""
    #Label
    compname_df = df['COMPNAME'].dropna().str.strip()
    df['LABEL'] = compname_df.str.split(":", n=1).str[0].str.strip().str.upper()
    df.loc[df['LABEL'] == "", "LABEL"] = pd.NA

    #TEXT
    for col in text_cols:
        df[col] = df[col].fillna("").str.strip()
    
    df['TEXT_ALL'] = df['DESC_DEFECT'] + " " + df['CONEQUENCE_DEFECT'] + " " + df['CORRECTIVE_ACTION'].str.strip()

    return df

def collapse_to_campaigns(df, policy=None):
    """One row per campaign. Policy decides what happens to multi-label campaigns."""

    policy = policy or MULTI_LABEL_POLICY

    df = df.dropna(subset=['LABEL'])
    n_labels = df.groupby("CAMPNO")["LABEL"].nunique()
    multi = n_labels[n_labels > 1].index
    print(f"campaigns: {len(n_labels):,}; with several top_level labels {len(multi):,}")

    if policy == 'single-only':
        df = df[~df['CAMPNO'].isin(multi)]
    elif policy != "first":
        raise ValueError(f"unknown policy {policy}")

    differs = (df.groupby("CAMPNO")['TEXT_ALL'].nunique() > 1).sum()
    print("Campaigns whose text differs between rows", differs)

    camp = df.drop_duplicates("CAMPNO").copy()
    camp["YEAR"] = pd.to_datetime(camp["RCDATE"], format="%Y%m%d", errors="coerce").dt.year
    print("campaigns without a parsable year:", camp["YEAR"].isna().sum())
    cols = ["CAMPNO", "YEAR", "LABEL"] + TEXT_COLS + ["TEXT_ALL"]
    camp = camp[cols].reset_index(drop=True)
    report(f"campaigns (policy={policy})", camp)

    return camp

def clean(df, min_words):
    """Strip whitespace, drop campaigns whose text is empty or too short."""
    words = df['TEXT_ALL'].str.split().str.len()
    too_short = words < min_words
    print(f"dropped {int(too_short.sum()):,} campaigns with fewer than {MIN_WORDS} words")
    df = df[~too_short].reset_index(drop=True)
    report('after cleaning', df)

    return df
    #df.head().to_csv(r'C:\D_Folder\GitFiles\DataScienceProjects\Intermediate\Transformer_Recalls\data\test.csv')

def add_group_key(df):
    """GROUP = normalized text. Drops groups whose campaigns have different labels."""

    df = df.copy()
    df['GROUP'] = (df['TEXT_ALL'].str.lower()
                   .str.replace(r"\s+", " ", regex=True)
                   .str.strip())

    n_labels = df.groupby("GROUP")["LABEL"].nunique()
    conflict = n_labels[n_labels > 1].index
    in_conflict = df['GROUP'].isin(conflict)
    print(f"groups with conflicting labels: {len(conflict):,} "
        f"({int(in_conflict.sum()):,} campaigns dropped)")
    df = df[~in_conflict].reset_index(drop=True)

    print(f"{df['GROUP'].nunique():,} distinct texts for {len(df):,} campaigns")
    return df

def filter_classes(df, min_class_count):
    """Drop classes with fewer than MIN_CLASS_COUNT campaigns."""

    counts = df['LABEL'].value_counts()
    small = counts[counts < min_class_count]
    print("dropping classes:", small.to_dict())
    df = df[~df['LABEL'].isin(small.index).reset_index(drop=True)]
    print("classes kept:", df["LABEL"].nunique())
    print(df["LABEL"].value_counts().to_string())
    report("after class filter", df)
    return df

def split(df, seed):
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed)
    folds = [te for _, te in sgkf.split(df, df['LABEL'].astype(str), groups=df['GROUP'])]
    test = df.iloc[folds[0]].reset_index(drop=True)
    val = df.iloc[folds[1]].reset_index(drop=True)
    train = df.iloc[np.concatenate(folds[2:])].reset_index(drop=True)
    return train, val, test

def check(train, val, test):
    """Fail loudly if the split leaks or a class is missing."""
    
    g_train, g_val, g_test = (set(d["GROUP"]) for d in (train, val, test))
    assert not (g_train & g_val), "texts shared by train and val"
    assert not (g_train & g_test), "texts shared by train and test"
    assert not (g_val & g_test), "texts shared by val and test"

    table = pd.DataFrame({"train": train["LABEL"].value_counts(),
                          "val": val["LABEL"].value_counts(),
                          "test": test["LABEL"].value_counts()}).fillna(0).astype(int)
    print(table.to_string())
    assert (table > 0).all().all(), "a class is missing from a split"

    few = table[table["test"] < 10]
    if len(few):
        print("WARNING: fewer than 10 test examples:", few.index.tolist())
    n = len(train) + len(val) + len(test)
    print(f"shares: train {len(train)/n:.1%}, val {len(val)/n:.1%}, test {len(test)/n:.1%}")


def main():
    data_dir = Path(DATA_DIR)
    df = load_raw(data_dir)
    df = keep_vehicle_rows(df)
    df = build_text_and_label(df, TEXT_COLS)
    df = collapse_to_campaigns(df)
    df = clean(df, MIN_WORDS)
    df = add_group_key(df)
    df = filter_classes(df, MIN_CLASS_COUNT)
    train, val, test = split(df, SEED)
    check(train, val, test)

    train.to_parquet(data_dir / "train.parquet")
    val.to_parquet(data_dir / "val.parquet")
    test.to_parquet(data_dir / "test.parquet")
    label_map = {name: i for i, name in enumerate(sorted(df["LABEL"].unique()))}
    (data_dir / "label_map.json").write_text(json.dumps(label_map, indent=2), encoding="utf-8")
    print("saved train/val/test parquet and label_map.json to", data_dir)


if __name__ == '__main__':
    main()