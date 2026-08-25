"""
Configurazione centralizzata per football-results-nn v2.
Multi-league, odds, modello gerarchico, transfer/injury proxy.
"""

import os

# ==============================================================================
# Percorsi
# ==============================================================================
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw")
PROCESSED_DATA_DIR = os.path.join(BASE_DIR, "data", "processed")
MODEL_DIR = os.path.join(BASE_DIR, "saved_models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# File principali
CONSOLIDATED_RAW_PATH = os.path.join(RAW_DATA_DIR, "all_matches_raw.csv")
PROCESSED_DATA_PATH = os.path.join(PROCESSED_DATA_DIR, "matches_processed.csv")
FBREF_DATA_PATH = os.path.join(BASE_DIR, "matches.csv")  # dati FBRef originali

# Modelli
STANDARD_MODEL_PATH = os.path.join(MODEL_DIR, "standard_model.keras")
DRAW_DETECTOR_PATH = os.path.join(MODEL_DIR, "draw_detector.keras")
WL_CLASSIFIER_PATH = os.path.join(MODEL_DIR, "wl_classifier.keras")
ENSEMBLE_WEIGHTS_PATH = os.path.join(MODEL_DIR, "ensemble_weights.pkl")
SCALER_PATH = os.path.join(MODEL_DIR, "scaler.pkl")
LABEL_ENCODER_PATH = os.path.join(MODEL_DIR, "label_encoder.pkl")
FEATURE_COLUMNS_PATH = os.path.join(MODEL_DIR, "feature_columns.pkl")

# ==============================================================================
# Seed
# ==============================================================================
RANDOM_SEED = 42

# ==============================================================================
# Data Collection -- football-data.co.uk
# ==============================================================================
FOOTBALL_DATA_BASE_URL = "https://www.football-data.co.uk/mmz4281"

LEAGUES = {
    "E0": "Premier League",
    "I1": "Serie A",
    "SP1": "La Liga",
    "D1": "Bundesliga",
}

# Stagioni da scaricare (formato XXYY: 1920 = stagione 2019/2020)
SEASONS = ["1920", "2021", "2122", "2223", "2324", "2425"]

# Colonne odds dei bookmaker da usare (in ordine di preferenza)
ODDS_BOOKMAKERS = ["B365", "PS", "BW", "IW", "WH", "VC"]

# ==============================================================================
# Preprocessing
# ==============================================================================
ROLLING_WINDOWS = [3, 5, 10]
CATEGORY_MIN_COUNT = 50
ELO_INITIAL = 1500
ELO_K_FACTOR = 32

# ==============================================================================
# Split
# ==============================================================================
TEST_SEASON_CUTOFF = 2024  # stagioni > di questa = test set
TIMESERIES_SPLITS = 5

# ==============================================================================
# Architettura modelli
# ==============================================================================
MODEL_CONFIGS = {
    "small": {
        "layers": [128, 64, 32],
        "dropout_rates": [0.3, 0.25, 0.2],
        "use_residual": False,
        "l2_reg": 1e-4,
    },
    "medium": {
        "layers": [256, 128, 64, 32],
        "dropout_rates": [0.4, 0.3, 0.25, 0.2],
        "use_residual": True,
        "l2_reg": 1e-4,
    },
    "large": {
        "layers": [512, 256, 128, 64, 32],
        "dropout_rates": [0.5, 0.4, 0.3, 0.25, 0.2],
        "use_residual": True,
        "l2_reg": 5e-5,
    },
}

DEFAULT_MODEL_SIZE = "medium"
NUM_CLASSES = 3

# ==============================================================================
# Training
# ==============================================================================
TRAINING = {
    "learning_rate": 1e-3,
    "min_learning_rate": 1e-6,
    "epochs": 200,
    "batch_size": 128,
    "label_smoothing": 0.05,
    "early_stopping_patience": 20,
    "reduce_lr_patience": 8,
    "reduce_lr_factor": 0.5,
}

GRID_SEARCH = {
    "learning_rate": [5e-4, 1e-3, 2e-3],
    "batch_size": [64, 128, 256],
    "model_size": ["small", "medium", "large"],
    "label_smoothing": [0.0, 0.05, 0.1],
}

RESULT_CLASSES = ["L", "D", "W"]
