---
name: fifa-wc2026-calibrated-predictions
description: >
  Predict FIFA World Cup 2026 match outcomes and simulate the full 48-team
  tournament using a leakage-safe ML pipeline with Elo ratings, calibrated
  ExtraTrees, and 10,000-run Monte Carlo. Trained on 2010-2022 international
  matches, validated on 2023-2025 holdout (60.2% accuracy, log loss 1.641).
---

# FIFA World Cup 2026 Calibrated Match Predictions

Reproducible football analytics pipeline that forecasts WC2026 match results
and tournament outcomes using historical data, Elo ratings, calibrated ML
models, and Monte Carlo simulation.

**Provenance:**
- Source repository: https://github.com/clairenguyen19t/fifa-world-cup-2026-predictions
- Skill URL: https://github.com/clairenguyen19t/fifa-world-cup-2026-predictions
- Pipeline language: Python (scikit-learn, pandas, joblib)

## When to Use

Use this skill when:
- Predicting the win/draw/loss probability for a specific WC2026 group-stage match
- Simulating the full 48-team tournament bracket to get championship odds
- Comparing team strength based on Elo ratings and recent form
- Evaluating which group-stage matches are most balanced or most lopsided
- Generating per-team advancement, semifinal, and champion probabilities

## Required Inputs

- **Two team names** for a head-to-head prediction (e.g. "Argentina vs France")
- OR **a group letter** (A-L) to predict all group-stage outcomes
- OR **"full tournament"** to run the complete bracket simulation

Optional context the user can provide:
- Custom Elo ratings or form data (CSV with columns: team, elo, winrate_last5)
- Specific match date for temporal Elo lookup
- Number of Monte Carlo simulations (default: 10,000)

## Pipeline Architecture

### Stage 1: Data Cleaning
- Six raw CSV sources: results, goalscorers, shootouts, Elo ratings, team names
- Unicode normalization (U+00A0 non-breaking space fix for multi-word team names)
- Temporal split: played history vs unplayed 2026 fixtures

### Stage 2: Feature Engineering (Leakage-Safe)
- Elo via temporal as-of join (strictly before kickoff) + missingness indicators
- Rolling last-5 form: win rate, goals for/against/diff with shift(1)
- Context: neutral flag, tournament weight (FIFA WC=1.0, Friendly=0.2)
- Features: home_elo, away_elo, elo_diff, rolling form stats, neutral, tournament_weight

### Stage 3-9: Model Training & Calibration
- Chronological split: train 2010-2022, holdout 2023-2025
- Final model: ExtraTreesClassifier (600 trees, max_depth=20, min_samples_leaf=3)
  wrapped in sigmoid (Platt) calibration via TimeSeriesSplit
- Holdout: 60.2% accuracy, 1.641 log loss

### Stage 5: Tournament Simulation
- 10,000 Monte Carlo runs from fixture probabilities
- Groups reconstructed from fixture pairings (connected components)
- Advancement: top 2 per group + 8 best third-placed teams = 32
- Knockouts: per-team strength ratings with Bradley-Terry resolution

## Output Contract

Return a JSON object with one of these shapes depending on the query:

### Match Prediction
```json
{
  "match": {"home": "Argentina", "away": "Saudi Arabia", "group": "J"},
  "probabilities": {"home_win": 0.58, "draw": 0.22, "away_win": 0.20},
  "predicted_outcome": "home_win",
  "confidence": 0.58,
  "elo": {"home": 2067, "away": 1557, "diff": 510}
}
```

### Tournament Simulation
```json
{
  "simulations": 10000,
  "champion_probabilities": [
    {"team": "Argentina", "group": "J", "champion_pct": 6.30},
    {"team": "France", "group": "I", "champion_pct": 5.38}
  ],
  "group_predictions": {"A": [{"team": "Mexico", "advance_pct": 72.1}]}
}
```

## Key Results (Pre-Computed)

Top 5 championship probabilities from 10,000 simulations:
1. Argentina 6.30% (Group J)
2. France 5.38% (Group I)
3. Spain 5.34% (Group H)
4. England 5.27% (Group L)
5. Brazil 4.91% (Group C)

## Limitations

- All models sit above uniform-guess log loss (~1.099); international football is hard
- Draw recall is low (relies on probability mass, not hard predictions)
- Knockout bracket uses simplified seeding, not exact FIFA third-place slotting
- No squad-level information, injuries, or rest days in the feature set
- Elo/form features only; no head-to-head history or tactical analysis

## Source Code Reference

- Pipeline entry: `python -m src.clean && python -m src.features && python -m src.modeling && python -m src.predict_2026 && python -m src.simulation && python -m src.finalize`
- Config: https://github.com/clairenguyen19t/fifa-world-cup-2026-predictions/blob/main/src/config.py
- Model training: https://github.com/clairenguyen19t/fifa-world-cup-2026-predictions/blob/main/src/modeling_stage9.py
- Prediction: https://github.com/clairenguyen19t/fifa-world-cup-2026-predictions/blob/main/src/predict_2026.py
- Simulation: https://github.com/clairenguyen19t/fifa-world-cup-2026-predictions/blob/main/src/simulation.py
- Notebooks: https://github.com/clairenguyen19t/fifa-world-cup-2026-predictions/tree/main/notebooks
