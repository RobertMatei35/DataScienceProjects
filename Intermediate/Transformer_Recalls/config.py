SEED = 42
DATA_DIR = r'C:\D_Folder\GitFiles\DataScienceProjects\Intermediate\Transformer_Recalls\data'
TEXT_COLS = ['DESC_DEFECT', 'CONEQUENCE_DEFECT', 'CORRECTIVE_ACTION']

BASELINES = {
    "baseline_majority": {"kind": "majority"},
    "baseline_tfidf":    {"kind": "tfidf", "C": 10, "ngram_range": (1, 2), "min_df": 2,
                          "text_cols": ["DESC_DEFECT", "CONEQUENCE_DEFECT", "CORRECTIVE_ACTION"]},
}

TOKENIZER_NAME = 'distilbert-base-uncased'

RUNS = {
    'tf_base': {
        'text_cols': TEXT_COLS,
        'max_len': 256,
        'batch_size': 32,
        'eval_batch_size': 128,
    }
}