"""
CLI entry point per football-results-nn v2.

Uso:
  python run.py download                  # Scarica dati multi-league
  python run.py preprocess                # Feature engineering
  python run.py train                     # Training (standard + hierarchical + ensemble)
  python run.py train --model-size large  # Con architettura large
  python run.py evaluate                  # Valutazione completa
  python run.py evaluate --detailed       # Con breakdown per squadra
  python run.py all                       # Pipeline completa
"""

import os
import sys
import argparse

# Assicura che il progetto sia nel path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def cmd_download(args):
    from src.data.collector import download_all, consolidate_all_data

    print("=" * 70)
    print("STEP 1: DOWNLOAD DATI MULTI-LEAGUE")
    print("=" * 70)

    download_all(force=args.force)
    consolidate_all_data(include_fbref=not args.no_fbref)


def cmd_preprocess(args):
    import pandas as pd
    from src.config import CONSOLIDATED_RAW_PATH, PROCESSED_DATA_PATH, PROCESSED_DATA_DIR, FBREF_DATA_PATH
    from src.data.collector import consolidate_all_data
    from src.features.engineering import run_feature_engineering

    print("=" * 70)
    print("STEP 2: PREPROCESSING + FEATURE ENGINEERING")
    print("=" * 70)

    # Carica dati consolidati
    if os.path.exists(CONSOLIDATED_RAW_PATH):
        df = pd.read_csv(CONSOLIDATED_RAW_PATH)
        df["date"] = pd.to_datetime(df["date"])
    elif os.path.exists(FBREF_DATA_PATH):
        print("[INFO] Dati football-data.co.uk non trovati, uso FBRef originale")
        df = consolidate_all_data(include_fbref=True)
        df["date"] = pd.to_datetime(df["date"])
    else:
        print("[ERRORE] Nessun dato trovato. Esegui prima: python run.py download")
        sys.exit(1)

    print(f"[INPUT] {len(df)} righe, {len(df.columns)} colonne")

    # Feature engineering
    df = run_feature_engineering(df)

    # Salva
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
    df.to_csv(PROCESSED_DATA_PATH, index=False)
    print(f"\n[SAVE] Salvato in: {PROCESSED_DATA_PATH}")

    # Stats
    print(f"\n--- Statistiche finali ---")
    print(f"  Righe:      {len(df)}")
    print(f"  Colonne:    {len(df.columns)}")
    if "result" in df.columns:
        print(f"  Risultati:  {dict(df['result'].value_counts())}")
    if "league" in df.columns:
        print(f"  Leghe:      {dict(df['league'].value_counts())}")
    if "season" in df.columns:
        print(f"  Stagioni:   {sorted(df['season'].unique())}")


def cmd_train(args):
    from src.training.trainer import train_all

    print("=" * 70)
    print("STEP 3: TRAINING (Standard + Hierarchical + Ensemble)")
    print("=" * 70)

    train_all(model_size=args.model_size)


def cmd_evaluate(args):
    from src.evaluation.evaluator import evaluate_all

    print("=" * 70)
    print("STEP 4: EVALUATION")
    print("=" * 70)

    evaluate_all(detailed=args.detailed)


def cmd_predict(args):
    from src.evaluation.predictor import predict_upcoming_match
    
    predict_upcoming_match(
        league=args.league,
        home_team=args.home,
        away_team=args.away,
        odds_1=args.odds[0],
        odds_X=args.odds[1],
        odds_2=args.odds[2]
    )

def cmd_all(args):
    """Esegue l'intera pipeline."""
    cmd_download(args)
    cmd_preprocess(args)
    cmd_train(args)
    cmd_evaluate(args)


def main():
    parser = argparse.ArgumentParser(
        description="Football Results Neural Network v2 - Multi-league prediction"
    )
    subparsers = parser.add_subparsers(dest="command", help="Comando da eseguire")

    # download
    p_download = subparsers.add_parser("download", help="Scarica dati multi-league")
    p_download.add_argument("--force", action="store_true", help="Riscarica anche se esistono")
    p_download.add_argument("--no-fbref", action="store_true", help="Non includere dati FBRef")

    # preprocess
    p_preprocess = subparsers.add_parser("preprocess", help="Feature engineering")

    # train
    p_train = subparsers.add_parser("train", help="Training completo")
    p_train.add_argument("--model-size", default="medium", choices=["small", "medium", "large"])

    # evaluate
    p_evaluate = subparsers.add_parser("evaluate", help="Valutazione completa")
    p_evaluate.add_argument("--detailed", action="store_true", help="Breakdown per squadra")

    # predict
    p_predict = subparsers.add_parser("predict", help="Predice una partita futura")
    p_predict.add_argument("--league", required=True, choices=["E0", "I1", "SP1", "D1"], help="Codice lega (es. I1 per Serie A)")
    p_predict.add_argument("--home", required=True, help="Squadra in casa (es. 'Juventus')")
    p_predict.add_argument("--away", required=True, help="Squadra in trasferta")
    p_predict.add_argument("--odds", nargs=3, type=float, required=True, help="Le 3 quote: 1 X 2 (es. 2.5 3.1 2.8)")

    # all
    p_all = subparsers.add_parser("all", help="Pipeline completa end-to-end")
    p_all.add_argument("--force", action="store_true")
    p_all.add_argument("--no-fbref", action="store_true")
    p_all.add_argument("--model-size", default="medium", choices=["small", "medium", "large"])
    p_all.add_argument("--detailed", action="store_true")

    args = parser.parse_args()

    if args.command is None:
        parser.print_help()
        sys.exit(1)

    commands = {
        "download": cmd_download,
        "preprocess": cmd_preprocess,
        "train": cmd_train,
        "evaluate": cmd_evaluate,
        "predict": cmd_predict,
        "all": cmd_all,
    }

    commands[args.command](args)


if __name__ == "__main__":
    main()
