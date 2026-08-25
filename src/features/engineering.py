"""
Feature Engineering completo per football-results-nn v2.

Moduli:
  1. Core: ELO, rolling averages, H2H, streak
  2. Odds: probabilita' implicite, market consensus, value indicators
  3. Context: transfer window, fixture congestion, injury proxy, stagionale

ZERO data leakage: tutte le feature usano solo informazioni passate.
"""

import numpy as np
import pandas as pd
import warnings

from src.config import (
    ROLLING_WINDOWS, CATEGORY_MIN_COUNT,
    ELO_INITIAL, ELO_K_FACTOR,
)

warnings.filterwarnings("ignore")


# ==========================================================================
# 1. CORE FEATURES
# ==========================================================================

def calculate_elo(df):
    """
    ELO rating system per-lega. Ogni lega ha il suo pool di rating.
    Il rating registrato e' PRIMA della partita (no leakage).
    """
    df = df.sort_values("date").reset_index(drop=True)

    elo_ratings = {}  # (league, team) -> rating
    team_elos = []
    opponent_elos = []
    processed = set()

    for idx, row in df.iterrows():
        league = row.get("league", "unknown")
        team = row["team"]
        opponent = row["opponent"]
        date_str = str(row["date"])

        key_t = (league, team)
        key_o = (league, opponent)

        if key_t not in elo_ratings:
            elo_ratings[key_t] = ELO_INITIAL
        if key_o not in elo_ratings:
            elo_ratings[key_o] = ELO_INITIAL

        # Registra PRIMA della partita
        team_elos.append(elo_ratings[key_t])
        opponent_elos.append(elo_ratings[key_o])

        # Evita doppio aggiornamento
        match_key = tuple(sorted([team, opponent])) + (league, date_str)
        if match_key not in processed:
            processed.add(match_key)

            exp_t = 1.0 / (1.0 + 10.0 ** ((elo_ratings[key_o] - elo_ratings[key_t]) / 400.0))
            exp_o = 1.0 - exp_t

            if row["result"] == "W":
                act_t, act_o = 1.0, 0.0
            elif row["result"] == "D":
                act_t, act_o = 0.5, 0.5
            else:
                act_t, act_o = 0.0, 1.0

            elo_ratings[key_t] += ELO_K_FACTOR * (act_t - exp_t)
            elo_ratings[key_o] += ELO_K_FACTOR * (act_o - exp_o)

    df["elo"] = team_elos
    df["opponent_elo"] = opponent_elos
    df["elo_diff"] = df["elo"] - df["opponent_elo"]

    df = df.sort_values(["league", "team", "date"]).reset_index(drop=True)
    return df


def calculate_rolling_features(df):
    """Rolling averages per-team con shift(1) per evitare leakage."""
    rolling_map = {
        "gf": "goals_scored", "ga": "goals_conceded",
        "goal_diff": "goal_diff", "result_numeric": "form",
    }

    # Colonne opzionali
    optional = {
        "sh": "shots", "sot": "shots_on_target",
        "fouls": "fouls", "corners": "corners",
        "xg": "xg", "xga": "xga", "poss": "possession",
    }
    for raw, name in optional.items():
        if raw in df.columns and df[raw].notna().sum() > len(df) * 0.3:
            rolling_map[raw] = name

    for raw_col, feat_name in rolling_map.items():
        if raw_col not in df.columns:
            continue
        for window in ROLLING_WINDOWS:
            col_name = f"roll_{feat_name}_{window}"
            df[col_name] = (
                df.groupby(["league", "team"], observed=False)[raw_col]
                .transform(lambda x: x.shift(1).rolling(window=window, min_periods=1).mean())
            )

    return df


def calculate_streaks(df):
    """Streak: vittorie, imbattibilita', sconfitte, clean sheet consecutive."""
    def _streak(series, cond_fn):
        streaks = []
        current = 0
        for val in series:
            streaks.append(current)
            current = current + 1 if cond_fn(val) else 0
        return streaks

    for (league, team), group in df.groupby(["league", "team"], observed=False):
        idx = group.sort_values("date").index
        results = df.loc[idx, "result"].values
        ga_vals = df.loc[idx, "ga"].values

        df.loc[idx, "win_streak"] = _streak(results, lambda r: r == "W")
        df.loc[idx, "unbeaten_streak"] = _streak(results, lambda r: r != "L")
        df.loc[idx, "loss_streak"] = _streak(results, lambda r: r == "L")
        df.loc[idx, "clean_sheet_streak"] = _streak(ga_vals, lambda g: g == 0)

    return df


def calculate_h2h(df):
    """Head-to-head con SOLO partite passate (per-lega)."""
    df = df.sort_values("date").reset_index(drop=True)

    h2h_records = {}
    h2h_win_rates = []
    h2h_totals = []

    for idx, row in df.iterrows():
        key = (row.get("league", ""), row["team"], row["opponent"])

        if key in h2h_records:
            w, d, l = h2h_records[key]
            total = w + d + l
            win_rate = w / total if total > 0 else 0.5
        else:
            total = 0
            win_rate = 0.5

        h2h_win_rates.append(win_rate)
        h2h_totals.append(total)

        if key not in h2h_records:
            h2h_records[key] = [0, 0, 0]

        if row["result"] == "W":
            h2h_records[key][0] += 1
        elif row["result"] == "D":
            h2h_records[key][1] += 1
        else:
            h2h_records[key][2] += 1

    df["h2h_win_rate"] = h2h_win_rates
    df["h2h_matches"] = h2h_totals

    df = df.sort_values(["league", "team", "date"]).reset_index(drop=True)
    return df


def calculate_shot_efficiency(df):
    """Efficienza tiro e xG overperformance (rolling, con shift)."""
    if "sh" in df.columns and df["sh"].notna().sum() > len(df) * 0.3:
        df["_shot_acc"] = (df["sot"] / df["sh"]).replace([np.inf, -np.inf], np.nan).fillna(0)
        df["_conv_rate"] = (df["gf"] / df["sh"]).replace([np.inf, -np.inf], np.nan).fillna(0)

        for w in [5, 10]:
            df[f"shot_accuracy_{w}"] = (
                df.groupby(["league", "team"], observed=False)["_shot_acc"]
                .transform(lambda x: x.shift(1).rolling(w, min_periods=1).mean())
            )
            df[f"conversion_rate_{w}"] = (
                df.groupby(["league", "team"], observed=False)["_conv_rate"]
                .transform(lambda x: x.shift(1).rolling(w, min_periods=1).mean())
            )

        df.drop(columns=["_shot_acc", "_conv_rate"], inplace=True)

    if "xg" in df.columns and df["xg"].notna().sum() > len(df) * 0.3:
        df["_xg_over"] = df["gf"] - df["xg"]
        for w in [5, 10]:
            df[f"xg_overperformance_{w}"] = (
                df.groupby(["league", "team"], observed=False)["_xg_over"]
                .transform(lambda x: x.shift(1).rolling(w, min_periods=1).mean())
            )
        df.drop(columns=["_xg_over"], inplace=True)

    return df


# ==========================================================================
# 2. ODDS FEATURES
# ==========================================================================

def calculate_odds_features(df):
    """
    Feature derivate dalle quote dei bookmaker.
    Le odds sono pre-partita quindi non causano leakage.
    """
    has_odds = (
        all(c in df.columns for c in ["odds_win", "odds_draw", "odds_loss"])
        and df["odds_win"].notna().sum() > len(df) * 0.1
    )

    if not has_odds:
        print("[ODDS] Nessuna quota disponibile, skip")
        return df

    # --- Probabilita' implicite (normalizzate, senza overround) ---
    raw_pw = 1.0 / df["odds_win"]
    raw_pd = 1.0 / df["odds_draw"]
    raw_pl = 1.0 / df["odds_loss"]
    overround = raw_pw + raw_pd + raw_pl

    df["implied_prob_win"] = raw_pw / overround
    df["implied_prob_draw"] = raw_pd / overround
    df["implied_prob_loss"] = raw_pl / overround

    # --- Overround (misura di incertezza del mercato) ---
    df["market_overround"] = overround

    # --- Log-odds ratio (piu' stabile delle probabilita') ---
    df["log_odds_ratio_wl"] = np.log(
        (df["implied_prob_win"] + 1e-8) / (df["implied_prob_loss"] + 1e-8)
    )
    df["log_odds_ratio_wd"] = np.log(
        (df["implied_prob_win"] + 1e-8) / (df["implied_prob_draw"] + 1e-8)
    )

    # --- Favorito? ---
    df["is_favorite"] = (df["implied_prob_win"] > df["implied_prob_loss"]).astype(int)
    df["is_underdog"] = (df["implied_prob_win"] < df["implied_prob_loss"]).astype(int)

    # --- Forza relativa secondo il mercato ---
    df["market_strength"] = df["implied_prob_win"] - df["implied_prob_loss"]

    # --- Prob. pareggio (feature specifica per il modello gerarchico) ---
    df["market_draw_tendency"] = df["implied_prob_draw"]

    # --- ELO vs Market disagreement ---
    if "elo_diff" in df.columns:
        # Normalizza elo_diff a scala 0-1 per confronto
        elo_win_proxy = 1.0 / (1.0 + 10.0 ** (-df["elo_diff"] / 400.0))
        df["elo_market_disagreement"] = abs(elo_win_proxy - df["implied_prob_win"])

    print(f"[ODDS] Generate {sum(1 for c in df.columns if 'implied' in c or 'odds' in c or 'market' in c)} feature odds")
    return df


# ==========================================================================
# 3. CONTEXT FEATURES (Transfer Windows, Fixture Congestion, Injury Proxy)
# ==========================================================================

def calculate_context_features(df):
    """
    Feature di contesto: finestra trasferimenti, congestione partite,
    proxy infortuni, posizione stagionale.
    """
    df = df.sort_values(["league", "team", "date"]).reset_index(drop=True)

    # --- Temporali base ---
    df["day_of_week"] = df["date"].dt.dayofweek
    df["is_weekend"] = (df["day_of_week"] >= 5).astype(int)
    df["month"] = df["date"].dt.month

    # --- Giorni di riposo ---
    df["days_rest"] = (
        df.groupby(["league", "team"], observed=False)["date"]
        .diff().dt.days.fillna(7)
    )

    # --- TRANSFER WINDOW PROXIES ---
    # Finestra invernale: 1-31 gennaio
    df["is_winter_window"] = (df["month"] == 1).astype(int)
    # Post finestra invernale (squadra appena cambiata): febbraio
    df["post_winter_window"] = (df["month"] == 2).astype(int)
    # Inizio stagione (nuovi acquisti estivi, rodaggio): agosto-settembre
    df["is_season_start"] = df["month"].isin([8, 9]).astype(int)

    # Partite giocate nella stagione (proxy per "assestamento")
    season_match_count = []
    for (league, team, season), group in df.groupby(["league", "team", "season"], observed=False):
        idx = group.sort_values("date").index
        for i, ix in enumerate(idx):
            season_match_count.append((ix, i))

    if season_match_count:
        mc_idx, mc_vals = zip(*season_match_count)
        df.loc[list(mc_idx), "season_matches_played"] = list(mc_vals)
    else:
        df["season_matches_played"] = 0

    # --- FIXTURE CONGESTION (injury proxy) ---
    # Partite negli ultimi 14 giorni
    df["matches_last_14d"] = _count_recent_matches(df, days=14)
    # Partite negli ultimi 30 giorni
    df["matches_last_30d"] = _count_recent_matches(df, days=30)
    # Partita infrasettimanale (martedi-mercoledi = possibile rotazione)
    df["is_midweek"] = df["day_of_week"].isin([1, 2]).astype(int)

    # Flag: la squadra "ha le coppe" (proxy: >2 partite in 14 giorni)
    df["has_fixture_congestion"] = (df["matches_last_14d"] > 2).astype(int)

    # --- CONTESTO STAGIONALE (no leakage: calcolato prima della partita) ---
    df["points"] = df["result"].map({"W": 3, "D": 1, "L": 0}).fillna(0).astype(int)

    season_points = []
    season_ppg = []
    for (league, team), group in df.groupby(["league", "team"], observed=False):
        sorted_group = group.sort_values("date")
        cum_pts = 0
        cum_matches = 0
        prev_season = None

        for idx, row in sorted_group.iterrows():
            if row["season"] != prev_season:
                cum_pts = 0
                cum_matches = 0
                prev_season = row["season"]
            season_points.append((idx, cum_pts))
            ppg = cum_pts / cum_matches if cum_matches > 0 else 0
            season_ppg.append((idx, ppg))
            cum_pts += row["points"]
            cum_matches += 1

    if season_points:
        sp_idx, sp_vals = zip(*season_points)
        df.loc[list(sp_idx), "season_points"] = list(sp_vals)
        ppg_idx, ppg_vals = zip(*season_ppg)
        df.loc[list(ppg_idx), "season_ppg"] = list(ppg_vals)

    # --- Discipline (rolling cartellini) ---
    if "yellows" in df.columns and df["yellows"].notna().sum() > len(df) * 0.3:
        for w in [5]:
            df[f"roll_yellows_{w}"] = (
                df.groupby(["league", "team"], observed=False)["yellows"]
                .transform(lambda x: x.shift(1).rolling(w, min_periods=1).mean())
            )
    if "reds" in df.columns and df["reds"].notna().sum() > len(df) * 0.3:
        for w in [10]:
            df[f"roll_reds_{w}"] = (
                df.groupby(["league", "team"], observed=False)["reds"]
                .transform(lambda x: x.shift(1).rolling(w, min_periods=1).mean())
            )

    return df


def _count_recent_matches(df, days=14):
    """Conta le partite giocate negli ultimi N giorni per ogni squadra."""
    counts = pd.Series(0, index=df.index, dtype=int)

    for (league, team), group in df.groupby(["league", "team"], observed=False):
        sorted_group = group.sort_values("date")
        dates = sorted_group["date"].values
        idx = sorted_group.index.values

        for i in range(len(dates)):
            cutoff = dates[i] - pd.Timedelta(days=days)
            count = sum(1 for j in range(i) if dates[j] >= cutoff)
            counts[idx[i]] = count

    return counts


# ==========================================================================
# 4. PIPELINE COMPLETA
# ==========================================================================

def run_feature_engineering(df):
    """
    Pipeline completa di feature engineering.
    Ordine: base -> ELO -> rolling -> streaks -> H2H -> shots -> odds -> context
    """
    print("\n[FEAT] === Feature Engineering Pipeline ===")
    df = df.copy()

    # Colonne derivate base
    df["goal_diff"] = df["gf"] - df["ga"]
    df["result_numeric"] = df["result"].map({"W": 1, "D": 0.5, "L": 0}).astype(float)

    # Core features
    print("[FEAT] 1/7 ELO ratings...")
    df = calculate_elo(df)

    print("[FEAT] 2/7 Rolling features...")
    df = calculate_rolling_features(df)

    print("[FEAT] 3/7 Streaks...")
    df = calculate_streaks(df)

    print("[FEAT] 4/7 Head-to-head...")
    df = calculate_h2h(df)

    print("[FEAT] 5/7 Shot efficiency...")
    df = calculate_shot_efficiency(df)

    # Odds features
    print("[FEAT] 6/7 Odds features...")
    df = calculate_odds_features(df)

    # Context features
    print("[FEAT] 7/7 Context features...")
    df = calculate_context_features(df)

    # --- Categorie rare ---
    for col in ["venue", "league"]:
        if col in df.columns:
            vc = df[col].value_counts()
            rare = vc[vc < CATEGORY_MIN_COUNT].index
            if len(rare) > 0:
                df[col] = df[col].replace(rare, "Other")

    # --- Drop colonne grezze ---
    leak_cols = [
        "gf", "ga", "sh", "sot", "fouls", "corners", "yellows", "reds",
        "goal_diff", "result_numeric", "points",
        "xg", "xga", "poss", "formation",
        "odds_win", "odds_draw", "odds_loss",
    ]
    df.drop(columns=[c for c in leak_cols if c in df.columns], inplace=True)

    # Drop NaN
    before = len(df)
    df.dropna(inplace=True)
    print(f"[FEAT] Righe rimosse per NaN: {before - len(df)}")

    print(f"[FEAT] Dataset finale: {df.shape[0]} righe, {df.shape[1]} colonne")
    return df
