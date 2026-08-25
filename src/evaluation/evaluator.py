"""
Valutazione completa per football-results-nn v2.

Confronta tutti e 3 i modelli (standard, gerarchico, ensemble)
con metriche dettagliate, grafici, e analisi degli errori.
"""

import os
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, log_loss
from matplotlib import pyplot as plt
import matplotlib
matplotlib.use("Agg")

from src.config import (
    PROCESSED_DATA_PATH, MODEL_DIR, RESULTS_DIR,
    SCALER_PATH, LABEL_ENCODER_PATH, FEATURE_COLUMNS_PATH,
    STANDARD_MODEL_PATH, DRAW_DETECTOR_PATH, WL_CLASSIFIER_PATH,
    ENSEMBLE_WEIGHTS_PATH, TEST_SEASON_CUTOFF,
)
from src.models.architectures import HierarchicalModel, EnsembleModel


def load_all_artifacts():
    """Carica tutti i modelli e artefatti salvati."""
    print("[LOAD] Caricamento artefatti...")

    std_model = tf.keras.models.load_model(STANDARD_MODEL_PATH)
    print(f"  Standard model: OK")

    hier_model = None
    if os.path.exists(DRAW_DETECTOR_PATH) and os.path.exists(WL_CLASSIFIER_PATH):
        hier_model = HierarchicalModel.load(DRAW_DETECTOR_PATH, WL_CLASSIFIER_PATH, input_dim=0)
        print(f"  Hierarchical model: OK")

    ensemble_weights = [0.5, 0.5]
    if os.path.exists(ENSEMBLE_WEIGHTS_PATH):
        with open(ENSEMBLE_WEIGHTS_PATH, "rb") as f:
            ensemble_weights = pickle.load(f)
        print(f"  Ensemble weights: {ensemble_weights}")

    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    with open(LABEL_ENCODER_PATH, "rb") as f:
        le = pickle.load(f)
    with open(FEATURE_COLUMNS_PATH, "rb") as f:
        feature_columns = pickle.load(f)

    return std_model, hier_model, ensemble_weights, scaler, le, feature_columns


def prepare_test(df, le, scaler, feature_columns):
    """Prepara il test set."""
    test_df = df[df["season"] > TEST_SEASON_CUTOFF].copy()
    if len(test_df) == 0:
        return None, None, None

    drop_cols = [c for c in ["result", "date", "season"] if c in test_df.columns]
    meta_cols = [c for c in ["venue", "team", "opponent", "league"] if c in test_df.columns]
    metadata = test_df[meta_cols].reset_index(drop=True) if meta_cols else None

    X = test_df.drop(columns=drop_cols + [c for c in meta_cols if c not in drop_cols], errors="ignore")
    y = le.transform(test_df["result"])

    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    X_cat = pd.get_dummies(X[cat_cols]) if cat_cols else pd.DataFrame(index=X.index)
    X_num = pd.DataFrame(scaler.transform(X[num_cols]), columns=num_cols, index=X.index)

    X_final = pd.concat([X_num.reset_index(drop=True), X_cat.reset_index(drop=True)], axis=1)
    X_final = X_final.reindex(columns=feature_columns, fill_value=0).astype(np.float32)

    return X_final, y, metadata


def evaluate_all(detailed=False):
    """Valutazione comparativa di tutti i modelli."""
    os.makedirs(RESULTS_DIR, exist_ok=True)

    std_model, hier_model, ens_weights, scaler, le, features = load_all_artifacts()

    df = pd.read_csv(PROCESSED_DATA_PATH)
    df["date"] = pd.to_datetime(df["date"])

    X_test, y_test, metadata = prepare_test(df, le, scaler, features)
    if X_test is None:
        print("[ERRORE] Test set vuoto!")
        return

    class_names = le.classes_
    X_arr = X_test.values

    # === Predizioni di tutti i modelli ===
    models_results = {}

    # Standard
    p_std = std_model.predict(X_arr, verbose=0)
    models_results["Standard"] = {
        "proba": p_std,
        "pred": np.argmax(p_std, axis=1),
    }

    # Hierarchical
    if hier_model is not None:
        p_hier = hier_model.predict_proba(X_arr)
        models_results["Hierarchical"] = {
            "proba": p_hier,
            "pred": np.argmax(p_hier, axis=1),
        }

        # Ensemble
        ensemble = EnsembleModel(std_model, hier_model, weights=ens_weights)
        p_ens = ensemble.predict_proba(X_arr)
        models_results["Ensemble"] = {
            "proba": p_ens,
            "pred": np.argmax(p_ens, axis=1),
        }

    # === Report comparativo ===
    print("\n" + "=" * 70)
    print("CONFRONTO MODELLI")
    print("=" * 70)

    report_lines = []
    for name, res in models_results.items():
        acc = accuracy_score(y_test, res["pred"])
        top2 = _top_k_accuracy(res["proba"], y_test, k=2)
        try:
            ll = log_loss(y_test, np.clip(res["proba"], 1e-8, 1.0))
        except Exception:
            ll = float("nan")

        line = f"  {name:<15} Accuracy: {acc:.4f} ({acc*100:.1f}%) | Top-2: {top2:.4f} | LogLoss: {ll:.4f}"
        print(line)
        report_lines.append(line)

    # === Report dettagliato per il modello migliore ===
    best_name = max(models_results, key=lambda n: accuracy_score(y_test, models_results[n]["pred"]))
    best = models_results[best_name]
    print(f"\n--- Miglior modello: {best_name} ---")

    report = classification_report(y_test, best["pred"], target_names=class_names)
    print(report)

    # Salva report
    with open(os.path.join(RESULTS_DIR, "evaluation_report.txt"), "w") as f:
        f.write("CONFRONTO MODELLI\n" + "=" * 50 + "\n")
        for line in report_lines:
            f.write(line + "\n")
        f.write(f"\nMiglior modello: {best_name}\n\n")
        f.write(report)

    # === Grafici ===
    _plot_confusion_matrix(y_test, best["pred"], class_names, best_name)
    _plot_confidence_dist(y_test, best["pred"], np.max(best["proba"], axis=1), best_name)
    _plot_model_comparison(models_results, y_test, class_names)

    if hier_model is not None:
        _plot_draw_analysis(models_results, y_test, class_names)

    # === Analisi per venue ===
    if metadata is not None and "venue" in metadata.columns:
        print("\n--- Analisi per Venue ---")
        for name, res in models_results.items():
            print(f"  [{name}]")
            for venue in metadata["venue"].unique():
                mask = (metadata["venue"] == venue).values
                if mask.sum() > 0:
                    vacc = accuracy_score(y_test[mask], res["pred"][mask])
                    print(f"    {venue:<8} {vacc:.4f} ({mask.sum()} matches)")

    # === Analisi per lega ===
    if metadata is not None and "league" in metadata.columns:
        print("\n--- Analisi per Lega ---")
        for name, res in models_results.items():
            print(f"  [{name}]")
            for league in sorted(metadata["league"].unique()):
                mask = (metadata["league"] == league).values
                if mask.sum() > 0:
                    lacc = accuracy_score(y_test[mask], res["pred"][mask])
                    print(f"    {league:<8} {lacc:.4f} ({mask.sum()} matches)")

    # === Top errori ===
    _print_top_errors(y_test, best, class_names, metadata, best_name)

    # === Per squadra ===
    if detailed and metadata is not None and "team" in metadata.columns:
        _print_team_accuracy(y_test, best["pred"], metadata)

    print(f"\n[DONE] Risultati salvati in: {RESULTS_DIR}")


# ==============================================================================
# Plot helpers
# ==============================================================================

def _top_k_accuracy(proba, y_true, k=2):
    top_k = np.argsort(proba, axis=1)[:, -k:]
    return sum(1 for i, t in enumerate(y_true) if t in top_k[i]) / len(y_true)


def _plot_confusion_matrix(y_true, y_pred, class_names, model_name):
    cm = confusion_matrix(y_true, y_pred)
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    for ax, data, title, fmt in [
        (axes[0], cm, f"Confusion Matrix - {model_name} (Counts)", "d"),
        (axes[1], cm_norm, f"Confusion Matrix - {model_name} (Norm)", ".2%"),
    ]:
        im = ax.imshow(data, cmap="Blues", vmin=0)
        ax.set_title(title, fontsize=12)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_xticks(range(len(class_names)))
        ax.set_yticks(range(len(class_names)))
        ax.set_xticklabels(class_names)
        ax.set_yticklabels(class_names)
        plt.colorbar(im, ax=ax)

        for i in range(len(class_names)):
            for j in range(len(class_names)):
                val = format(data[i, j], fmt)
                color = "white" if data[i, j] > data.max() * 0.5 else "black"
                ax.text(j, i, val, ha="center", va="center", color=color, fontsize=13)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "confusion_matrix.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] {path}")


def _plot_confidence_dist(y_true, y_pred, confidence, model_name):
    correct = y_true == y_pred
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.hist(confidence[correct], bins=30, alpha=0.7, label=f"Correct ({correct.sum()})", color="#27ae60")
    ax.hist(confidence[~correct], bins=30, alpha=0.7, label=f"Wrong ({(~correct).sum()})", color="#c0392b")
    ax.set_title(f"Confidence Distribution - {model_name}", fontsize=14)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Count")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "confidence_distribution.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] {path}")


def _plot_model_comparison(models_results, y_test, class_names):
    """Bar chart comparativo dei modelli."""
    names = list(models_results.keys())
    accs = [accuracy_score(y_test, models_results[n]["pred"]) for n in names]
    top2s = [_top_k_accuracy(models_results[n]["proba"], y_test) for n in names]

    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width / 2, [a * 100 for a in accs], width, label="Accuracy", color="#3498db")
    bars2 = ax.bar(x + width / 2, [t * 100 for t in top2s], width, label="Top-2 Acc", color="#2ecc71")

    ax.set_title("Model Comparison", fontsize=14)
    ax.set_ylabel("Accuracy (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.legend()
    ax.grid(True, alpha=0.3, axis="y")

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{bar.get_height():.1f}%", ha="center", fontsize=10)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.5,
                f"{bar.get_height():.1f}%", ha="center", fontsize=10)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "model_comparison.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] {path}")


def _plot_draw_analysis(models_results, y_test, class_names):
    """Analisi specifica sulla predizione dei pareggi."""
    draw_idx = list(class_names).index("D")
    actual_draws = y_test == draw_idx

    fig, axes = plt.subplots(1, len(models_results), figsize=(6 * len(models_results), 5))
    if len(models_results) == 1:
        axes = [axes]

    for ax, (name, res) in zip(axes, models_results.items()):
        pred_draws = res["pred"] == draw_idx
        draw_proba = res["proba"][:, draw_idx]

        tp = (actual_draws & pred_draws).sum()
        fp = (~actual_draws & pred_draws).sum()
        fn = (actual_draws & ~pred_draws).sum()
        tn = (~actual_draws & ~pred_draws).sum()

        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0

        ax.bar(["Recall", "Precision"], [recall * 100, precision * 100], color=["#e74c3c", "#3498db"])
        ax.set_title(f"Draw Detection - {name}\n(TP={tp}, FP={fp}, FN={fn})", fontsize=11)
        ax.set_ylabel("%")
        ax.set_ylim(0, 100)
        ax.grid(True, alpha=0.3, axis="y")

        for i, v in enumerate([recall * 100, precision * 100]):
            ax.text(i, v + 1, f"{v:.1f}%", ha="center", fontsize=12)

    plt.tight_layout()
    path = os.path.join(RESULTS_DIR, "draw_analysis.png")
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"[PLOT] {path}")


def _print_top_errors(y_test, best, class_names, metadata, model_name):
    """Top 10 errori ad alta confidenza."""
    print(f"\n--- Errori ad Alta Confidenza ({model_name}, top 10) ---")
    confidence = np.max(best["proba"], axis=1)
    wrong = y_test != best["pred"]
    if wrong.sum() == 0:
        return

    wrong_idx = np.where(wrong)[0]
    top = wrong_idx[np.argsort(confidence[wrong_idx])[::-1][:10]]

    for rank, idx in enumerate(top):
        true_c = class_names[y_test[idx]]
        pred_c = class_names[best["pred"][idx]]
        conf = confidence[idx]
        extra = ""
        if metadata is not None and "team" in metadata.columns:
            extra = f" | {metadata.iloc[idx].get('team', '?')} vs {metadata.iloc[idx].get('opponent', '?')}"
        print(f"  {rank+1}. True={true_c} Pred={pred_c} Conf={conf:.3f}{extra}")


def _print_team_accuracy(y_test, y_pred, metadata):
    """Accuracy per squadra."""
    print("\n--- Accuracy per Squadra (top 20) ---")
    results = []
    for team in sorted(metadata["team"].unique()):
        mask = (metadata["team"] == team).values
        if mask.sum() >= 5:
            acc = accuracy_score(y_test[mask], y_pred[mask])
            results.append({"team": team, "acc": acc, "n": mask.sum()})

    for row in sorted(results, key=lambda r: r["acc"], reverse=True)[:20]:
        bar = "#" * int(row["acc"] * 40)
        print(f"  {row['team']:<30} {row['acc']:.3f} ({row['n']:>3}) {bar}")
