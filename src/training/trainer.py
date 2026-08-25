"""
Training pipeline per football-results-nn v2.

Supporta:
  - Training standard (rete 3 classi)
  - Training gerarchico (Draw detector + W/L classifier)
  - Ensemble con ottimizzazione pesi
  - Cross-validation temporale
"""

import os
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.utils.class_weight import compute_class_weight
from matplotlib import pyplot as plt

from src.config import (
    PROCESSED_DATA_DIR, MODEL_DIR, RESULTS_DIR, RANDOM_SEED,
    TEST_SEASON_CUTOFF, TIMESERIES_SPLITS,
    DEFAULT_MODEL_SIZE, TRAINING,
    STANDARD_MODEL_PATH, DRAW_DETECTOR_PATH, WL_CLASSIFIER_PATH,
    ENSEMBLE_WEIGHTS_PATH, SCALER_PATH, LABEL_ENCODER_PATH,
    FEATURE_COLUMNS_PATH, PROCESSED_DATA_PATH,
)
from src.models.architectures import (
    build_standard_model, HierarchicalModel, EnsembleModel,
    get_callbacks_with_checkpoint,
)

np.random.seed(RANDOM_SEED)
tf.random.set_seed(RANDOM_SEED)
os.environ["TF_DETERMINISTIC_OPS"] = "1"


# ==============================================================================
# Data Preparation
# ==============================================================================

def load_data():
    df = pd.read_csv(PROCESSED_DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])
    print(f"[DATA] {len(df)} righe, {len(df.columns)} colonne")
    return df


def split_by_season(df, cutoff=TEST_SEASON_CUTOFF):
    train_val = df[df["season"] <= cutoff].copy()
    test = df[df["season"] > cutoff].copy()
    print(f"[SPLIT] Train+Val: {len(train_val)} | Test: {len(test)}")
    return train_val, test


def prepare_xy(df):
    drop_cols = [c for c in ["result", "date", "season", "team", "opponent"] if c in df.columns]
    X = df.drop(columns=drop_cols)
    y = df["result"]
    return X, y


def encode_and_scale(X_train, X_val, X_test=None):
    cat_cols = X_train.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()

    # One-hot
    X_tr_cat = pd.get_dummies(X_train[cat_cols]) if cat_cols else pd.DataFrame(index=X_train.index)
    X_vl_cat = pd.get_dummies(X_val[cat_cols]) if cat_cols else pd.DataFrame(index=X_val.index)
    if not X_tr_cat.empty:
        X_vl_cat = X_vl_cat.reindex(columns=X_tr_cat.columns, fill_value=0)

    X_ts_cat = None
    if X_test is not None and cat_cols:
        X_ts_cat = pd.get_dummies(X_test[cat_cols]).reindex(columns=X_tr_cat.columns, fill_value=0)

    # Scale
    scaler = StandardScaler()
    X_tr_num = pd.DataFrame(scaler.fit_transform(X_train[num_cols]), columns=num_cols, index=X_train.index)
    X_vl_num = pd.DataFrame(scaler.transform(X_val[num_cols]), columns=num_cols, index=X_val.index)
    X_ts_num = None
    if X_test is not None:
        X_ts_num = pd.DataFrame(scaler.transform(X_test[num_cols]), columns=num_cols, index=X_test.index)

    # Concat + float32
    X_tr = pd.concat([X_tr_num.reset_index(drop=True), X_tr_cat.reset_index(drop=True)], axis=1).astype(np.float32)
    X_vl = pd.concat([X_vl_num.reset_index(drop=True), X_vl_cat.reset_index(drop=True)], axis=1).astype(np.float32)
    X_ts = None
    if X_test is not None:
        X_ts = pd.concat([X_ts_num.reset_index(drop=True),
                          (X_ts_cat.reset_index(drop=True) if X_ts_cat is not None else pd.DataFrame())
                         ], axis=1).astype(np.float32)

    features = X_tr.columns.tolist()
    print(f"[ENC] {len(cat_cols)} categoriche, {len(num_cols)} numeriche -> {len(features)} feature totali")
    return X_tr, X_vl, X_ts, scaler, features


# ==============================================================================
# Training
# ==============================================================================

def train_all(model_size=DEFAULT_MODEL_SIZE):
    """Pipeline completa: standard + gerarchico + ensemble."""
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)

    # 1. Load e split
    df = load_data()
    train_val_df, test_df = split_by_season(df)

    X_tv, y_tv = prepare_xy(train_val_df)
    X_test, y_test = prepare_xy(test_df)

    # Label encode
    le = LabelEncoder()
    y_tv_enc = le.fit_transform(y_tv)
    y_test_enc = le.transform(y_test) if len(test_df) > 0 else np.array([])
    print(f"[LABEL] Classi: {le.classes_} -> {list(range(len(le.classes_)))}")

    # Split temporale train/val (80/20)
    split = int(len(X_tv) * 0.8)
    X_train, X_val = X_tv.iloc[:split], X_tv.iloc[split:]
    y_train, y_val = y_tv_enc[:split], y_tv_enc[split:]
    print(f"[SPLIT] Train: {len(X_train)} | Val: {len(X_val)} | Test: {len(X_test)}")

    # Encode e scale
    X_tr, X_vl, X_ts, scaler, features = encode_and_scale(X_train, X_val, X_test if len(X_test) > 0 else None)

    # Class weights
    classes = np.unique(y_train)
    weights = compute_class_weight("balanced", classes=classes, y=y_train)
    class_weights = dict(zip(classes, weights))
    print(f"[WEIGHT] {class_weights}")

    # =============================================
    # A. STANDARD MODEL
    # =============================================
    print("\n" + "=" * 70)
    print("TRAINING: STANDARD MODEL")
    print("=" * 70)

    std_model = build_standard_model(X_tr.shape[1], model_size=model_size)
    std_model.summary()

    std_callbacks = get_callbacks_with_checkpoint(STANDARD_MODEL_PATH)

    std_history = std_model.fit(
        X_tr.values, y_train,
        validation_data=(X_vl.values, y_val),
        epochs=TRAINING["epochs"],
        batch_size=TRAINING["batch_size"],
        class_weight=class_weights,
        callbacks=std_callbacks,
        verbose=1,
    )

    std_val_loss, std_val_acc, std_val_top2 = std_model.evaluate(X_vl.values, y_val, verbose=0)
    print(f"\n[STANDARD] Val Loss: {std_val_loss:.4f} | Acc: {std_val_acc:.4f} | Top2: {std_val_top2:.4f}")

    # =============================================
    # B. HIERARCHICAL MODEL
    # =============================================
    print("\n" + "=" * 70)
    print("TRAINING: HIERARCHICAL MODEL (Draw Detector + W/L Classifier)")
    print("=" * 70)

    # Identifica gli indici delle classi
    draw_idx = list(le.classes_).index("D")
    win_idx = list(le.classes_).index("W")
    loss_idx = list(le.classes_).index("L")

    hier_model = HierarchicalModel(
        X_tr.shape[1],
        draw_class_idx=draw_idx,
        win_class_idx=win_idx,
        loss_class_idx=loss_idx,
    )

    hier_model.fit(
        X_tr.values, y_train,
        X_vl.values, y_val,
        epochs=TRAINING["epochs"],
        batch_size=TRAINING["batch_size"],
    )

    # Valuta
    hier_proba = hier_model.predict_proba(X_vl.values)
    hier_pred = np.argmax(hier_proba, axis=1)
    hier_acc = (hier_pred == y_val).mean()
    print(f"\n[HIERARCHICAL] Val Acc: {hier_acc:.4f}")

    # Salva
    hier_model.save(DRAW_DETECTOR_PATH, WL_CLASSIFIER_PATH)

    # =============================================
    # C. ENSEMBLE
    # =============================================
    print("\n" + "=" * 70)
    print("TRAINING: ENSEMBLE (Standard + Hierarchical)")
    print("=" * 70)

    ensemble = EnsembleModel(std_model, hier_model)
    optimal_weights = ensemble.optimize_weights(X_vl.values, y_val)

    ens_proba = ensemble.predict_proba(X_vl.values)
    ens_pred = np.argmax(ens_proba, axis=1)
    ens_acc = (ens_pred == y_val).mean()
    print(f"[ENSEMBLE] Val Acc: {ens_acc:.4f}")

    # =============================================
    # D. TEST SET (out-of-time)
    # =============================================
    if X_ts is not None and len(X_ts) > 0:
        print("\n" + "=" * 70)
        print("RISULTATI SUL TEST SET (OUT-OF-TIME)")
        print("=" * 70)

        std_test = std_model.evaluate(X_ts.values, y_test_enc, verbose=0)
        print(f"  Standard:     Loss={std_test[0]:.4f} | Acc={std_test[1]:.4f} | Top2={std_test[2]:.4f}")

        hier_test_pred = hier_model.predict(X_ts.values)
        hier_test_acc = (hier_test_pred == y_test_enc).mean()
        print(f"  Hierarchical: Acc={hier_test_acc:.4f}")

        ens_test_pred = ensemble.predict(X_ts.values)
        ens_test_acc = (ens_test_pred == y_test_enc).mean()
        print(f"  Ensemble:     Acc={ens_test_acc:.4f}")

    # =============================================
    # E. SALVA ARTEFATTI
    # =============================================
    with open(SCALER_PATH, "wb") as f:
        pickle.dump(scaler, f)
    with open(LABEL_ENCODER_PATH, "wb") as f:
        pickle.dump(le, f)
    with open(FEATURE_COLUMNS_PATH, "wb") as f:
        pickle.dump(features, f)
    with open(ENSEMBLE_WEIGHTS_PATH, "wb") as f:
        pickle.dump(optimal_weights, f)

    print(f"\n[SAVE] Tutti gli artefatti salvati in: {MODEL_DIR}")

    # Plot training history
    _plot_history(std_history, os.path.join(RESULTS_DIR, "training_history.png"))

    # Salva test set per evaluate
    if X_ts is not None and len(X_ts) > 0:
        test_save = X_ts.copy()
        test_save["y_true"] = y_test_enc
        test_save.to_csv(os.path.join(RESULTS_DIR, "test_set_encoded.csv"), index=False)

        # Salva anche metadata per analisi dettagliata
        meta_cols = [c for c in ["venue", "team", "opponent", "league"] if c in test_df.columns]
        if meta_cols:
            test_df[meta_cols].reset_index(drop=True).to_csv(
                os.path.join(RESULTS_DIR, "test_metadata.csv"), index=False
            )

    print("\n[DONE] Training completato.")


def _plot_history(history, save_path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(history.history["loss"], label="Train", linewidth=2)
    axes[0].plot(history.history["val_loss"], label="Val", linewidth=2)
    axes[0].set_title("Loss", fontsize=14)
    axes[0].set_xlabel("Epoch")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(history.history["accuracy"], label="Train", linewidth=2)
    axes[1].plot(history.history["val_accuracy"], label="Val", linewidth=2)
    axes[1].set_title("Accuracy", fontsize=14)
    axes[1].set_xlabel("Epoch")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] {save_path}")
