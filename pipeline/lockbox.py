import math
import sqlite3
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss, brier_score_loss

import train
from train import fetch_features
from eval import reliability_table

# T11: Masters London 2026 lockbox evaluation
#
# Valorant Masters London 2026 (VLR event 2765, Jun 5-21) is a real, completed international
# event that ran entirely after every other map in map_data.db (VCT Americas Stage 1, Apr 10 -
# May 24) and was never looked at while tuning features (T7) or shrinkage/regularization (T8).
# That makes it a genuine held-out test, not another walk-forward fold: train once on everything
# that predates it, then score it exactly the way the model would be used in production.
LOCKBOX_START = "2026-06-05"
LOCKBOX_END = "2026-06-22"  # exclusive

def run_lockbox_eval():
    metadata, X, Y, _ = train.matrix()

    train_idx = [i for i, m in enumerate(metadata) if m[3] < LOCKBOX_START]
    test_idx = [i for i, m in enumerate(metadata) if LOCKBOX_START <= m[3] < LOCKBOX_END]

    if not test_idx:
        print("No lockbox rows found - has the event been ingested? (see cli.py ingest)")
        return

    X_train = [X[i] for i in train_idx]
    Y_train = [Y[i] for i in train_idx]
    X_test = [X[i] for i in test_idx]
    Y_test = [Y[i] for i in test_idx]

    model = LogisticRegression(random_state=0, C=train.MODEL_C).fit(X_train, Y_train)
    preds = model.predict_proba(X_test)[:, 1]

    ll = log_loss(Y_test, preds)
    bs = brier_score_loss(Y_test, preds)
    cf = -math.log(0.5)

    naive_preds = []
    for i in test_idx:
        team1, team2, map_name, date = metadata[i]
        w1 = fetch_features(team1, map_name, date)
        w2 = fetch_features(team2, map_name, date)
        if w1 > w2:
            naive_preds.append(0.6)
        elif w2 > w1:
            naive_preds.append(0.4)
        else:
            naive_preds.append(0.5)
    naive_ll = log_loss(Y_test, naive_preds)

    print(f"Lockbox: Masters London 2026 ({LOCKBOX_START} to {LOCKBOX_END})")
    print(f"Trained on {len(train_idx)} rows predating the event, evaluated on {len(test_idx)} lockbox rows\n")
    reliability_table(Y_test, preds)
    print(f"\nModel log-loss: {ll:.4f} | Brier: {bs:.4f} | Coin-flip: {cf:.4f} | Naive baseline: {naive_ll:.4f}")

if __name__ == "__main__":
    run_lockbox_eval()
