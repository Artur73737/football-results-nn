# Football Results Neural Network v2

Rete neurale multi-campionato per la previsione dei risultati calcistici (Win/Draw/Loss).

## Architettura

```
football-results-nn/
  src/
    config.py                    # Configurazione centralizzata
    data/
      collector.py               # Download dati da football-data.co.uk
    features/
      engineering.py             # Feature engineering completo
    models/
      architectures.py           # Standard + Hierarchical + Ensemble
    training/
      trainer.py                 # Training pipeline
    evaluation/
      evaluator.py               # Valutazione comparativa
  data/
    raw/                         # CSV scaricati (multi-league)
    processed/                   # Features pronti al training
  saved_models/                  # Modelli e artefatti salvati
  results/                       # Report e grafici
  run.py                         # CLI entry point
```

## Campionati supportati

| Codice | Campionato | Fonte |
|--------|-----------|-------|
| E0 | Premier League | football-data.co.uk |
| I1 | Serie A | football-data.co.uk |
| SP1 | La Liga | football-data.co.uk |
| D1 | Bundesliga | football-data.co.uk |

Piu' i dati FBRef originali (xG, possesso, etc.) se disponibili.

## Feature Engineering (zero leakage)

### Core Features
- **ELO Rating**: sistema ELO per-lega, registrato pre-partita
- **Rolling averages** (3, 5, 10 partite): gol, xG, possesso, tiri, etc.
- **Streaks**: vittorie, imbattibilita', sconfitte, clean sheet consecutive
- **Head-to-head**: record storico solo con partite passate
- **Shot efficiency**: precisione tiro, conversion rate, xG overperformance

### Odds Features (bookmaker)
- **Probabilita' implicite**: normalizzate senza overround
- **Log-odds ratio**: W/L e W/D
- **Favorito/underdog**: flag binario
- **Market strength**: differenza di probabilita'
- **ELO-market disagreement**: quando ELO e mercato disaccordano

### Transfer Window & Injury Proxy
- **Transfer window**: flag per finestra invernale (gennaio) e inizio stagione
- **Post-window**: febbraio (squadra appena riassestata)
- **Fixture congestion**: partite negli ultimi 14/30 giorni
- **Midweek games**: proxy per impegni europei/coppa
- **Disciplina**: cartellini rolling

### Contesto Stagionale
- Punti cumulativi, PPG, partite giocate nella stagione

## Modelli

### 1. Standard (FootballNet)
Rete profonda con BatchNorm, LeakyReLU, residual connections, dropout progressivo, L2 reg.
Classifica direttamente in W/D/L.

### 2. Hierarchical (2 stadi)
- **Stage 1 - Draw Detector**: classificatore binario D vs non-D (con class weights per i draw rari)
- **Stage 2 - W/L Classifier**: classificatore binario W vs L (trainato solo su non-draw)
- Le probabilita' finali combinano i due stadi

### 3. Ensemble
Media pesata di Standard + Hierarchical con pesi ottimizzati sulla validation set.

## Come usare

### Pipeline completa (one-shot)
```bash
python run.py all
```

### Step-by-step
```bash
# 1. Download dati multi-league
python run.py download

# 2. Preprocessing e feature engineering
python run.py preprocess

# 3. Training (standard + hierarchical + ensemble)
python run.py train
python run.py train --model-size large

# 4. Valutazione comparativa
python run.py evaluate
python run.py evaluate --detailed
```

## Output

### saved_models/
- `standard_model.keras` - Modello 3-classi
- `draw_detector.keras` - Stage 1 del gerarchico
- `wl_classifier.keras` - Stage 2 del gerarchico
- `scaler.pkl`, `label_encoder.pkl`, `feature_columns.pkl` - Artefatti preprocessing

### results/
- `evaluation_report.txt` - Confronto numerico dei modelli
- `confusion_matrix.png` - Confusion matrix del miglior modello
- `confidence_distribution.png` - Distribuzione confidenze correct/wrong
- `model_comparison.png` - Bar chart comparativo
- `draw_analysis.png` - Analisi specifica sulla predizione dei pareggi
- `training_history.png` - Curve di loss e accuracy

## Metodologia anti-leakage

1. **Split temporale**: test set = ultima stagione (out-of-time)
2. **Scaling**: fit solo su training data
3. **Rolling con shift(1)**: la partita corrente non e' inclusa
4. **H2H incrementale**: solo partite passate
5. **ELO sequenziale**: aggiornato match per match
6. **Odds pre-partita**: nessun dato in-play
