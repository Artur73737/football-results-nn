"""
Data Collector: scarica dati da football-data.co.uk per piu' campionati.

Supporta:
  - Premier League (E0)
  - Serie A (I1)
  - La Liga (SP1)
  - Bundesliga (D1)

I dati includono risultati, statistiche base, e quote dei bookmaker.
Ogni match viene convertito in 2 righe (una per squadra) per compatibilita'
con la pipeline di feature engineering.
"""

import os
import io
import requests
import numpy as np
import pandas as pd
import warnings

from src.config import (
    FOOTBALL_DATA_BASE_URL, LEAGUES, SEASONS,
    RAW_DATA_DIR, CONSOLIDATED_RAW_PATH, FBREF_DATA_PATH,
    ODDS_BOOKMAKERS,
)

warnings.filterwarnings("ignore")


# ==============================================================================
# Download
# ==============================================================================

def download_all(force=False):
    """
    Scarica tutti i CSV da football-data.co.uk per le leghe e stagioni configurate.
    Se i file esistono gia', salta il download (salvo force=True).
    """
    os.makedirs(RAW_DATA_DIR, exist_ok=True)

    downloaded = []
    failed = []

    for league_code, league_name in LEAGUES.items():
        for season in SEASONS:
            filename = f"{league_code}_{season}.csv"
            filepath = os.path.join(RAW_DATA_DIR, filename)

            if os.path.exists(filepath) and not force:
                print(f"  [SKIP] {league_name} {season} (gia' scaricato)")
                downloaded.append(filepath)
                continue

            url = f"{FOOTBALL_DATA_BASE_URL}/{season}/{league_code}.csv"
            print(f"  [DOWN] {league_name} {season} -> {url}")

            try:
                resp = requests.get(url, timeout=15)
                resp.raise_for_status()

                # Prova a decodificare e validare
                content = resp.content.decode("utf-8", errors="replace")
                df_test = pd.read_csv(io.StringIO(content), nrows=5)

                if len(df_test.columns) < 5:
                    print(f"         [WARN] File sospetto (poche colonne), saltato")
                    failed.append((league_name, season, "bad format"))
                    continue

                with open(filepath, "w", encoding="utf-8") as f:
                    f.write(content)

                downloaded.append(filepath)
                print(f"         [OK] Salvato")

            except requests.exceptions.RequestException as e:
                print(f"         [FAIL] {e}")
                failed.append((league_name, season, str(e)))
            except Exception as e:
                print(f"         [FAIL] {e}")
                failed.append((league_name, season, str(e)))

    print(f"\n[DOWNLOAD] Completato: {len(downloaded)} OK, {len(failed)} falliti")
    if failed:
        for name, season, err in failed:
            print(f"  - {name} {season}: {err}")

    return downloaded


# ==============================================================================
# Parsing e standardizzazione
# ==============================================================================

def _parse_date(date_str):
    """Prova diversi formati di data usati da football-data.co.uk."""
    for fmt in ["%d/%m/%Y", "%d/%m/%y", "%Y-%m-%d"]:
        try:
            return pd.to_datetime(date_str, format=fmt)
        except (ValueError, TypeError):
            continue
    return pd.NaT


def _get_season_year(date):
    """Agosto+ appartiene alla stagione dell'anno successivo."""
    if pd.isna(date):
        return None
    return date.year + 1 if date.month >= 8 else date.year


def load_single_csv(filepath, league_code):
    """
    Carica un CSV di football-data.co.uk e lo standardizza.
    Converte da formato per-match a formato per-team (2 righe per match).
    """
    try:
        df = pd.read_csv(filepath, encoding="utf-8", on_bad_lines="skip")
    except Exception:
        df = pd.read_csv(filepath, encoding="latin-1", on_bad_lines="skip")

    # Rimuovi righe completamente vuote
    df = df.dropna(how="all")

    # Verifica colonne minime
    required = ["HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"]
    # Alcuni file usano "Home" / "Away" invece di "HomeTeam" / "AwayTeam"
    if "Home" in df.columns and "HomeTeam" not in df.columns:
        df = df.rename(columns={"Home": "HomeTeam", "Away": "AwayTeam"})

    missing = [c for c in required if c not in df.columns]
    if missing:
        print(f"    [WARN] Colonne mancanti: {missing} -> skip")
        return pd.DataFrame()

    # Pulizia
    df = df.dropna(subset=["HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR"])
    df["FTHG"] = pd.to_numeric(df["FTHG"], errors="coerce")
    df["FTAG"] = pd.to_numeric(df["FTAG"], errors="coerce")
    df = df.dropna(subset=["FTHG", "FTAG"])

    # Parse date
    if "Date" in df.columns:
        df["date"] = df["Date"].apply(_parse_date)
    else:
        df["date"] = pd.NaT

    df = df.dropna(subset=["date"])

    # --- Estrai odds (prende il primo bookmaker disponibile) ---
    odds_h, odds_d, odds_a = _extract_best_odds(df)

    # --- Statistiche base ---
    stat_cols_map = {
        "HS": "home_shots", "AS": "away_shots",
        "HST": "home_sot", "AST": "away_sot",
        "HF": "home_fouls", "AF": "away_fouls",
        "HC": "home_corners", "AC": "away_corners",
        "HY": "home_yellows", "AY": "away_yellows",
        "HR": "home_reds", "AR": "away_reds",
    }

    for orig, new in stat_cols_map.items():
        if orig in df.columns:
            df[new] = pd.to_numeric(df[orig], errors="coerce")
        else:
            df[new] = np.nan

    df["odds_h"] = odds_h
    df["odds_d"] = odds_d
    df["odds_a"] = odds_a

    # --- Converti in formato per-team (2 righe per match) ---
    rows = []
    for _, match in df.iterrows():
        base = {
            "date": match["date"],
            "league": league_code,
        }

        # Riga per la squadra di casa
        home_result = {"H": "W", "D": "D", "A": "L"}.get(match["FTR"], None)
        if home_result is None:
            continue

        rows.append({
            **base,
            "team": match["HomeTeam"],
            "opponent": match["AwayTeam"],
            "venue": "Home",
            "gf": int(match["FTHG"]),
            "ga": int(match["FTAG"]),
            "result": home_result,
            "sh": match.get("home_shots", np.nan),
            "sot": match.get("home_sot", np.nan),
            "fouls": match.get("home_fouls", np.nan),
            "corners": match.get("home_corners", np.nan),
            "yellows": match.get("home_yellows", np.nan),
            "reds": match.get("home_reds", np.nan),
            "odds_win": match["odds_h"],
            "odds_draw": match["odds_d"],
            "odds_loss": match["odds_a"],
        })

        # Riga per la squadra ospite
        away_result = {"H": "L", "D": "D", "A": "W"}.get(match["FTR"], None)
        rows.append({
            **base,
            "team": match["AwayTeam"],
            "opponent": match["HomeTeam"],
            "venue": "Away",
            "gf": int(match["FTAG"]),
            "ga": int(match["FTHG"]),
            "result": away_result,
            "sh": match.get("away_shots", np.nan),
            "sot": match.get("away_sot", np.nan),
            "fouls": match.get("away_fouls", np.nan),
            "corners": match.get("away_corners", np.nan),
            "yellows": match.get("away_yellows", np.nan),
            "reds": match.get("away_reds", np.nan),
            "odds_win": match["odds_a"],
            "odds_draw": match["odds_d"],
            "odds_loss": match["odds_h"],
        })

    result_df = pd.DataFrame(rows)
    result_df["season"] = result_df["date"].apply(_get_season_year)

    return result_df


def _extract_best_odds(df):
    """
    Estrae le migliori quote disponibili. Prova piu' bookmaker in ordine
    di affidabilita', e in mancanza usa la media di mercato.
    """
    odds_h = pd.Series(np.nan, index=df.index)
    odds_d = pd.Series(np.nan, index=df.index)
    odds_a = pd.Series(np.nan, index=df.index)

    # Prova prima la media di mercato
    for prefix in ["Avg", "Max"] + ODDS_BOOKMAKERS:
        h_col = f"{prefix}H"
        d_col = f"{prefix}D"
        a_col = f"{prefix}A"

        if all(c in df.columns for c in [h_col, d_col, a_col]):
            mask = odds_h.isna()
            if mask.any():
                odds_h[mask] = pd.to_numeric(df.loc[mask, h_col], errors="coerce")
                odds_d[mask] = pd.to_numeric(df.loc[mask, d_col], errors="coerce")
                odds_a[mask] = pd.to_numeric(df.loc[mask, a_col], errors="coerce")

    return odds_h, odds_d, odds_a


# ==============================================================================
# Consolidamento
# ==============================================================================

def consolidate_all_data(include_fbref=True):
    """
    Carica tutti i CSV scaricati + opzionalmente i dati FBRef originali,
    consolida tutto in un unico DataFrame.
    """
    print("\n[CONSOLIDATE] Consolidamento dati...")
    all_dfs = []

    # 1. Football-data.co.uk
    for league_code in LEAGUES:
        for season in SEASONS:
            filepath = os.path.join(RAW_DATA_DIR, f"{league_code}_{season}.csv")
            if not os.path.exists(filepath):
                continue

            df = load_single_csv(filepath, league_code)
            if len(df) > 0:
                all_dfs.append(df)
                print(f"  [OK] {LEAGUES[league_code]} {season}: {len(df)} righe")

    # 2. FBRef originale (se presente e richiesto)
    if include_fbref and os.path.exists(FBREF_DATA_PATH):
        fbref_df = _load_fbref_data()
        if len(fbref_df) > 0:
            all_dfs.append(fbref_df)
            print(f"  [OK] FBRef (EPL): {len(fbref_df)} righe")

    if not all_dfs:
        print("[ERRORE] Nessun dato trovato!")
        return pd.DataFrame()

    # Concatena tutto
    consolidated = pd.concat(all_dfs, ignore_index=True)

    # Rimuovi duplicati (stesso match da fonti diverse)
    consolidated = consolidated.sort_values("date")
    dedup_cols = ["date", "team", "opponent", "venue"]
    before = len(consolidated)
    consolidated = consolidated.drop_duplicates(subset=dedup_cols, keep="first")
    after = len(consolidated)
    if before > after:
        print(f"  [DEDUP] Rimossi {before - after} duplicati")

    # Ordina
    consolidated = consolidated.sort_values(["league", "team", "date"]).reset_index(drop=True)

    # Salva
    os.makedirs(os.path.dirname(CONSOLIDATED_RAW_PATH), exist_ok=True)
    consolidated.to_csv(CONSOLIDATED_RAW_PATH, index=False)
    print(f"\n[SAVE] Dataset consolidato: {len(consolidated)} righe, salvato in {CONSOLIDATED_RAW_PATH}")

    return consolidated


def _load_fbref_data():
    """Carica i dati FBRef originali e li standardizza al formato comune."""
    try:
        df = pd.read_csv(FBREF_DATA_PATH)
    except Exception as e:
        print(f"  [WARN] Impossibile caricare FBRef: {e}")
        return pd.DataFrame()

    # Drop colonne extra
    drop_cols = ["Unnamed: 0", "comp", "round", "attendance", "match report", "notes"]
    df = df.drop(columns=[c for c in drop_cols if c in df.columns], errors="ignore")

    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])

    # Standardizza nomi colonne
    rename_map = {}
    if "venue" in df.columns:
        # FBRef usa "Home"/"Away"
        pass

    # Converti colonne numeriche
    num_cols = ["gf", "ga", "sh", "sot", "xg", "xga", "poss", "dist", "fk", "pk", "pkatt"]
    for col in num_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Aggiungi colonne mancanti
    df["league"] = "E0"
    df["odds_win"] = np.nan
    df["odds_draw"] = np.nan
    df["odds_loss"] = np.nan
    df["fouls"] = np.nan
    df["corners"] = np.nan
    df["yellows"] = np.nan
    df["reds"] = np.nan

    if "season" not in df.columns:
        df["season"] = df["date"].apply(_get_season_year)

    # Seleziona colonne comuni
    common_cols = [
        "date", "league", "team", "opponent", "venue", "gf", "ga", "result",
        "sh", "sot", "fouls", "corners", "yellows", "reds",
        "odds_win", "odds_draw", "odds_loss", "season",
    ]

    # Aggiungi colonne extra FBRef se presenti
    extra_cols = ["xg", "xga", "poss", "formation"]
    for col in extra_cols:
        if col in df.columns:
            common_cols.append(col)

    available = [c for c in common_cols if c in df.columns]
    return df[available]
