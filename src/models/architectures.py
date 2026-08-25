"""
Architetture dei modelli per football-results-nn v2.

Modelli:
  1. StandardModel: Rete neurale profonda con residual blocks
  2. HierarchicalModel: Due fasi (Draw detector + W/L classifier)
  3. EnsembleModel: Combinazione pesata di standard + gerarchico
"""

import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, regularizers, Model

from src.config import MODEL_CONFIGS, NUM_CLASSES, TRAINING


# ==============================================================================
# 1. STANDARD MODEL (FootballNet con residual blocks)
# ==============================================================================

def build_standard_model(
    input_dim,
    model_size="medium",
    learning_rate=None,
    num_classes=NUM_CLASSES,
    name="FootballNet",
):
    """Rete neurale profonda con BatchNorm, LeakyReLU, residual, L2 reg."""
    cfg = MODEL_CONFIGS[model_size]
    lr = learning_rate or TRAINING["learning_rate"]

    inputs = tf.keras.Input(shape=(input_dim,), name="input")

    # Primo blocco
    x = layers.Dense(cfg["layers"][0], kernel_regularizer=regularizers.l2(cfg["l2_reg"]))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.1)(x)
    x = layers.Dropout(cfg["dropout_rates"][0])(x)

    # Blocchi successivi con residual opzionale
    for i in range(1, len(cfg["layers"])):
        prev = x
        x = layers.Dense(cfg["layers"][i], kernel_regularizer=regularizers.l2(cfg["l2_reg"]))(x)
        x = layers.BatchNormalization()(x)
        x = layers.LeakyReLU(negative_slope=0.1)(x)
        x = layers.Dropout(cfg["dropout_rates"][i])(x)

        if cfg["use_residual"] and cfg["layers"][i] == cfg["layers"][i - 1]:
            x = layers.Add()([x, prev])

    outputs = layers.Dense(num_classes, activation="softmax", name="output")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=name)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy", tf.keras.metrics.SparseTopKCategoricalAccuracy(k=2, name="top2_acc")],
    )

    return model


# ==============================================================================
# 2. BINARY MODEL (per il modello gerarchico)
# ==============================================================================

def build_binary_model(input_dim, learning_rate=None, name="BinaryClassifier"):
    """Classificatore binario per le fasi del modello gerarchico."""
    lr = learning_rate or TRAINING["learning_rate"]

    inputs = tf.keras.Input(shape=(input_dim,), name="input")

    x = layers.Dense(128, kernel_regularizer=regularizers.l2(1e-4))(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.1)(x)
    x = layers.Dropout(0.3)(x)

    x = layers.Dense(64, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.1)(x)
    x = layers.Dropout(0.25)(x)

    x = layers.Dense(32, kernel_regularizer=regularizers.l2(1e-4))(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(negative_slope=0.1)(x)
    x = layers.Dropout(0.2)(x)

    outputs = layers.Dense(1, activation="sigmoid", name="output")(x)
    model = tf.keras.Model(inputs=inputs, outputs=outputs, name=name)

    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=lr),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )

    return model


# ==============================================================================
# 3. HIERARCHICAL MODEL
# ==============================================================================

class HierarchicalModel:
    """
    Modello gerarchico a 2 stadi:
      Stage 1: Draw Detector -- D vs non-D (binario)
      Stage 2: Win/Loss Classifier -- W vs L (binario, solo su non-D)

    Le probabilita' finali sono:
      P(D) = Stage1 output
      P(W) = (1 - P(D)) * P(W|non-D)
      P(L) = (1 - P(D)) * P(L|non-D)
    """

    def __init__(self, input_dim, draw_class_idx=0, win_class_idx=2, loss_class_idx=1):
        self.input_dim = input_dim
        self.draw_idx = draw_class_idx
        self.win_idx = win_class_idx
        self.loss_idx = loss_class_idx

        self.draw_detector = build_binary_model(input_dim, name="DrawDetector")
        self.wl_classifier = build_binary_model(input_dim, name="WinLossClassifier")

    def fit(self, X_train, y_train, X_val, y_val, callbacks=None, **kwargs):
        """Allena entrambi gli stadi."""
        epochs = kwargs.pop("epochs", TRAINING["epochs"])
        batch_size = kwargs.pop("batch_size", TRAINING["batch_size"])

        # --- Stage 1: Draw Detector ---
        print("\n--- Stage 1: Draw Detector (D vs non-D) ---")
        y_draw_train = (y_train == self.draw_idx).astype(np.float32)
        y_draw_val = (y_val == self.draw_idx).astype(np.float32)

        # Class weights per i draw (sono rari)
        n_draw = y_draw_train.sum()
        n_total = len(y_draw_train)
        draw_weight = n_total / (2.0 * n_draw) if n_draw > 0 else 1.0
        not_draw_weight = n_total / (2.0 * (n_total - n_draw))

        draw_callbacks = _get_callbacks(name="draw_detector") if callbacks is None else callbacks

        self.draw_detector.fit(
            X_train, y_draw_train,
            validation_data=(X_val, y_draw_val),
            epochs=epochs,
            batch_size=batch_size,
            class_weight={0: not_draw_weight, 1: draw_weight},
            callbacks=draw_callbacks,
            verbose=1,
        )

        # --- Stage 2: Win/Loss Classifier (solo non-draw) ---
        print("\n--- Stage 2: Win/Loss Classifier (W vs L, solo non-D) ---")
        non_draw_mask_train = y_train != self.draw_idx
        non_draw_mask_val = y_val != self.draw_idx

        X_train_wl = X_train[non_draw_mask_train]
        # W=1, L=0
        y_train_wl = (y_train[non_draw_mask_train] == self.win_idx).astype(np.float32)

        X_val_wl = X_val[non_draw_mask_val]
        y_val_wl = (y_val[non_draw_mask_val] == self.win_idx).astype(np.float32)

        wl_callbacks = _get_callbacks(name="wl_classifier") if callbacks is None else callbacks

        self.wl_classifier.fit(
            X_train_wl, y_train_wl,
            validation_data=(X_val_wl, y_val_wl),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=wl_callbacks,
            verbose=1,
        )

    def predict_proba(self, X):
        """Restituisce probabilita' per [D, L, W] (ordine LabelEncoder)."""
        if isinstance(X, np.ndarray):
            X_arr = X
        else:
            X_arr = X.values if hasattr(X, "values") else np.array(X)

        # P(Draw)
        p_draw = self.draw_detector.predict(X_arr, verbose=0).flatten()

        # P(Win | non-Draw)
        p_win_given_nd = self.wl_classifier.predict(X_arr, verbose=0).flatten()

        # Combine
        p_d = p_draw
        p_w = (1.0 - p_draw) * p_win_given_nd
        p_l = (1.0 - p_draw) * (1.0 - p_win_given_nd)

        # Stack: [D, L, W] corrispondente a LabelEncoder(['D', 'L', 'W'])
        return np.column_stack([p_d, p_l, p_w])

    def predict(self, X):
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)

    def save(self, draw_path, wl_path):
        self.draw_detector.save(draw_path)
        self.wl_classifier.save(wl_path)

    @classmethod
    def load(cls, draw_path, wl_path, input_dim):
        model = cls(input_dim)
        model.draw_detector = tf.keras.models.load_model(draw_path)
        model.wl_classifier = tf.keras.models.load_model(wl_path)
        return model


# ==============================================================================
# 4. ENSEMBLE MODEL
# ==============================================================================

class EnsembleModel:
    """
    Ensemble che combina:
      - Standard model (3 classi)
      - Hierarchical model (2 stadi)

    Le probabilita' finali sono una media pesata, con pesi
    ottimizzabili sulla validation set.
    """

    def __init__(self, standard_model, hierarchical_model, weights=None):
        self.standard = standard_model
        self.hierarchical = hierarchical_model
        self.weights = weights or [0.5, 0.5]

    def predict_proba(self, X):
        if isinstance(X, np.ndarray):
            X_arr = X
        else:
            X_arr = X.values if hasattr(X, "values") else np.array(X)

        p_std = self.standard.predict(X_arr, verbose=0)
        p_hier = self.hierarchical.predict_proba(X_arr)

        return self.weights[0] * p_std + self.weights[1] * p_hier

    def predict(self, X):
        proba = self.predict_proba(X)
        return np.argmax(proba, axis=1)

    def optimize_weights(self, X_val, y_val, steps=21):
        """
        Trova i pesi ottimali che minimizzano la log-loss sulla validation.
        """
        from sklearn.metrics import log_loss

        if isinstance(X_val, np.ndarray):
            X_arr = X_val
        else:
            X_arr = X_val.values if hasattr(X_val, "values") else np.array(X_val)

        p_std = self.standard.predict(X_arr, verbose=0)
        p_hier = self.hierarchical.predict_proba(X_arr)

        best_loss = np.inf
        best_w = 0.5

        for w in np.linspace(0, 1, steps):
            p_combined = w * p_std + (1 - w) * p_hier
            # Clamp per evitare log(0)
            p_combined = np.clip(p_combined, 1e-8, 1.0)
            p_combined = p_combined / p_combined.sum(axis=1, keepdims=True)

            try:
                loss = log_loss(y_val, p_combined)
                if loss < best_loss:
                    best_loss = loss
                    best_w = w
            except Exception:
                continue

        self.weights = [best_w, 1 - best_w]
        print(f"[ENSEMBLE] Pesi ottimali: standard={best_w:.2f}, hierarchical={1 - best_w:.2f}")
        print(f"[ENSEMBLE] Best log-loss: {best_loss:.4f}")

        return self.weights


# ==============================================================================
# Utils
# ==============================================================================

def _get_callbacks(name="model", patience_es=15, patience_lr=6):
    """Callback standard per il training."""
    return [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=patience_es,
            restore_best_weights=True, verbose=1,
        ),
        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss", factor=0.5, patience=patience_lr,
            min_lr=1e-6, verbose=1,
        ),
    ]


def get_callbacks_with_checkpoint(model_path, patience_es=20, patience_lr=8):
    """Callback con ModelCheckpoint."""
    return _get_callbacks(patience_es=patience_es, patience_lr=patience_lr) + [
        tf.keras.callbacks.ModelCheckpoint(
            filepath=model_path, monitor="val_loss",
            save_best_only=True, verbose=0,
        ),
    ]
