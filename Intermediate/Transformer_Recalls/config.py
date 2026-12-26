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
        #data settings
        'text_cols': TEXT_COLS, 'max_len': 256,
        'batch_size': 32, 'eval_batch_size': 128,
        #model settings
        'd_model': 256, 'n_layers': 4, 'n_heads': 4, 'd_ff':1024,
        'dropout': 0.3, 'pos_type': 'learned', 'pool': 'mean',
        #training settings
        'epochs': 20, 'lr': 3e-4, 'weight_decay': 0.01,
        'warmup_steps': 500, 'clip_norm': 1.0, 'patience':5
    },
    'distilbert_ft':{
        'model_type': 'distilbert',
        #data settings
        'text_cols': TEXT_COLS, 'max_len': 256,
        'batch_size': 16, 'eval_batch_size': 128,
        #training settings
        'epochs': 3, 'lr': 3e-5, 'weight_decay': 0.01,
        'warmup_steps': 300, 'clip_norm': 1.0, 'patience':5,
    }
}