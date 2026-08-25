"""
Modulo per la predizione in tempo reale di partite future.
Prende in input le squadre e le quote, genera le feature "al volo" basandosi
sull'ultimo stato disponibile nel dataset raw, e usa il modello trainato.
"""

import os
import pickle
import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import (
    CONSOLIDATED_RAW_PATH, SCALER_PATH, LABEL_ENCODER_PATH, FEATURE_COLUMNS_PATH,
    STANDARD_MODEL_PATH
)
from src.features.engineering import run_feature_engineering


def predict_upcoming_match(league, home_team, away_team, odds_1, odds_X, odds_2):
    """
    Predice il risultato di una partita futura.
    """
    print("\n" + "=" * 50)
    print("PREPARAZIONE DATI PER PREDIZIONE")
    print("=" * 50)

    # 1. Carica dataset crudo aggiornato
    if not os.path.exists(CONSOLIDATED_RAW_PATH):
        print(f"[ERRORE] Dataset raw non trovato: {CONSOLIDATED_RAW_PATH}")
        print("Esegui prima 'python run.py download'")
        return

    raw_df = pd.read_csv(CONSOLIDATED_RAW_PATH)
    raw_df["date"] = pd.to_datetime(raw_df["date"])

    # Verifica nomi squadre
    league_teams = raw_df[raw_df["league"] == league]["team"].unique()
    for t in [home_team, away_team]:
        if t not in league_teams:
            print(f"[ERRORE] Squadra '{t}' non trovata nella lega {league}!")
            matches = [name for name in league_teams if t.lower() in name.lower()]
            if matches:
                print(f"Forse intendevi: {matches}?")
            else:
                print(f"Alcune squadre valide in {league}: {league_teams[:5]}")
            return

    # Data futura fittizia (domani, per assicurare che sia l'ultima)
    match_date = raw_df["date"].max() + pd.Timedelta(days=1)
    season = match_date.year if match_date.month < 8 else match_date.year + 1

    # 2. Crea righe fittizie per la partita da predire
    # Usiamo valori dummy per le stat della partita in se', ma siccome le feature
    # sono basate su shift(1), il feature engineering userà la storia passata REALE.
    dummy_home = {
        "date": match_date, "league": league,
        "team": home_team, "opponent": away_team, "venue": "Home",
        "gf": 0, "ga": 0, "result": "D",  # Dummy
        "odds_win": odds_1, "odds_draw": odds_X, "odds_loss": odds_2,
        "season": season
    }
    dummy_away = {
        "date": match_date, "league": league,
        "team": away_team, "opponent": home_team, "venue": "Away",
        "gf": 0, "ga": 0, "result": "D",  # Dummy
        "odds_win": odds_2, "odds_draw": odds_X, "odds_loss": odds_1,
        "season": season
    }

    # Aggiungi colonne mancanti nel dummy (per evitare NaN)
    for col in raw_df.columns:
        if col not in dummy_home:
            dummy_home[col] = 0
            dummy_away[col] = 0

    df_aug = pd.concat([raw_df, pd.DataFrame([dummy_home, dummy_away])], ignore_index=True)

    # 3. Esegui Feature Engineering su tutto
    # Questo e' necessario affinche' ELO e rolling averages vengano calcolati fino ad oggi.
    # Disabilitiamo temporaneamente le stampe per non inondare la console
    import sys, io
    old_stdout = sys.stdout
    sys.stdout = io.StringIO()
    try:
        processed_df = run_feature_engineering(df_aug)
    finally:
        sys.stdout = old_stdout

    # 4. Estrai solo la partita di interesse
    match_rows = processed_df[
        (processed_df["date"] == match_date) & 
        (processed_df["team"].isin([home_team, away_team]))
    ]

    if len(match_rows) < 2:
        print("[ERRORE] Generazione feature fallita per questa partita (forse mancano dati storici).")
        return

    # 5. Prepara per il modello
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    with open(LABEL_ENCODER_PATH, "rb") as f:
        le = pickle.load(f)
    with open(FEATURE_COLUMNS_PATH, "rb") as f:
        feature_columns = pickle.load(f)

    if not os.path.exists(STANDARD_MODEL_PATH):
        print(f"[ERRORE] Modello non trovato: {STANDARD_MODEL_PATH}")
        print("Esegui prima 'python run.py train'")
        return

    model = tf.keras.models.load_model(STANDARD_MODEL_PATH)

    drop_cols = ["result", "date", "season"]
    X = match_rows.drop(columns=drop_cols + ["team", "opponent", "league", "venue"], errors="ignore")
    
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()
    num_cols = X.select_dtypes(include=[np.number]).columns.tolist()

    X_cat = pd.get_dummies(X[cat_cols]) if cat_cols else pd.DataFrame(index=X.index)
    X_num = pd.DataFrame(scaler.transform(X[num_cols]), columns=num_cols, index=X.index)

    X_final = pd.concat([X_num.reset_index(drop=True), X_cat.reset_index(drop=True)], axis=1)
    X_final = X_final.reindex(columns=feature_columns, fill_value=0).astype(np.float32)

    # 6. Predizione
    proba = model.predict(X_final.values, verbose=0)
    
    print("\n" + "=" * 50)
    print(f"🎯  PREDIZIONE: {home_team} (Home) vs {away_team} (Away)")
    print("=" * 50)

    classes = le.classes_
    d_idx = list(classes).index("D")
    l_idx = list(classes).index("L")
    w_idx = list(classes).index("W")

    home_row = match_rows[match_rows["venue"] == "Home"].iloc[0]
    idx_home = match_rows.index.get_loc(home_row.name)

    # Probabilita'
    p_w = proba[idx_home][w_idx]
    p_d = proba[idx_home][d_idx]
    p_l = proba[idx_home][l_idx]

    # Stampa feature rilevanti per trasparenza
    print("\n[Stato Attuale]")
    print(f"  ELO {home_team}: {home_row['elo']:.0f}")
    print(f"  ELO {away_team}: {home_row['opponent_elo']:.0f}")
    
    if "roll_form_5" in home_row:
        print(f"  Forma (ultime 5) {home_team}: {home_row['roll_form_5']:.2f}/1.0")
    
    print("\n[Probabilità Rete Neurale]")
    print(f"  Vittoria 1:  {p_w * 100:>5.1f}%")
    print(f"  Pareggio X:  {p_d * 100:>5.1f}%")
    print(f"  Vittoria 2:  {p_l * 100:>5.1f}%")

    print("\n[Analisi del Valore vs Bookmaker]")
    fair_1 = 1 / p_w if p_w > 0 else 0
    fair_X = 1 / p_d if p_d > 0 else 0
    fair_2 = 1 / p_l if p_l > 0 else 0
    
    print(f"  Quota Equa 1: {fair_1:>5.2f} | Bookmaker: {odds_1:>5.2f} -> ", end="")
    print("🟢 VANTAGGIO (Value Bet)!" if odds_1 > fair_1 else "🔴 Non conveniente")
    
    print(f"  Quota Equa X: {fair_X:>5.2f} | Bookmaker: {odds_X:>5.2f} -> ", end="")
    print("🟢 VANTAGGIO (Value Bet)!" if odds_X > fair_X else "🔴 Non conveniente")
    
    print(f"  Quota Equa 2: {fair_2:>5.2f} | Bookmaker: {odds_2:>5.2f} -> ", end="")
    print("🟢 VANTAGGIO (Value Bet)!" if odds_2 > fair_2 else "🔴 Non conveniente")
    print("\n==================================================")
