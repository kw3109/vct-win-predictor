import sqlite3
from train import matrix
import math
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.metrics import brier_score_loss
from train import fetch_features
from train import MODEL_C
from math import floor


# group consecutive rows that share a game_id so a game's mirror rows stay together
def group_by_game(game_ids):
    groups = []
    for idx, gid in enumerate(game_ids):
        if groups and groups[-1][0] == gid:
            groups[-1][1].append(idx)
        else:
            groups.append((gid, [idx]))
    return [rows for _, rows in groups]

# Module 1: rolling cutoff window to train and test at the same time
def walk_forward_cv(X_matrix, Y_matrix, game_ids, fold_size):
    # walk forward over games (not rows) so mirror rows never split across the boundary
    groups = group_by_game(game_ids)
    initial_train = 5  # games
    n_folds = (len(groups) - initial_train) // fold_size

    all_y_pred = []
    all_y_actual = []

    # row index where the test set begins (used to align the naive baseline)
    cutoff = sum(len(g) for g in groups[:initial_train])

    for i in range(n_folds):
        train_end = initial_train + i * fold_size
        test_start = train_end
        test_end = len(groups) if i == n_folds - 1 else test_start + fold_size

        train_rows = [r for g in groups[:train_end] for r in g]
        test_rows = [r for g in groups[test_start:test_end] for r in g]

        X_train = [X_matrix[r] for r in train_rows]
        Y_train = [Y_matrix[r] for r in train_rows]
        X_test = [X_matrix[r] for r in test_rows]
        Y_test = [Y_matrix[r] for r in test_rows]

        model = LogisticRegression(random_state=0, C=MODEL_C).fit(X_train, Y_train)
        Y_predict = model.predict_proba(X_test)[:, 1]

        fold_ll = log_loss(Y_test, Y_predict)
        print(f"  Fold {i+1}: train={len(X_train)}, test={len(X_test)}, log-loss={fold_ll:.4f}")

        all_y_pred.extend(Y_predict)
        all_y_actual.extend(Y_test)

    return (cutoff, all_y_actual, all_y_pred)

# Compute naive_baseline to evaluate the validity of the model
def naive_baseline(metadata, n):
    m = metadata[n:]
    naive_list = []
    for row in m:
        w1 = fetch_features(row[0], row[2], row[3])
        w2 = fetch_features(row[1], row[2], row[3])
        if w1 > w2:
            naive_list.append(0.6)
        elif w2 > w1:
            naive_list.append(0.4)
        else:
            naive_list.append(0.5)
    return naive_list

# Module 2: Reliability table to calibrate the model 
def reliability_table(all_y_actual, all_y_predict):
    win_sums = [0]*10
    counts = [0]*10
    pred = all_y_predict
    act = all_y_actual
    b = 0
    for i in range(len(pred)):
        b =  min (9, floor(pred[i]*10))
        counts[b]+=1
        win_sums[b]+=(act[i])
    for i in range(len(counts)):
        if counts[i] == 0:
            mean_wr = "-"
        else:
            mean_wr = round(win_sums[i] / counts[i], 2)
        low = i / 10
        high = (i + 1) / 10
        print(f"probability range: {low:.1f}-{high:.1f} | mean win-rate: {mean_wr} | count: {counts[i]} ")

# Module 3: Compute mean log loss
def eval_metrics(all_y_actual, all_y_pred, naive_preds):
    ll = log_loss(all_y_actual, all_y_pred)
    bs = brier_score_loss(all_y_actual, all_y_pred)
    cf = -math.log(0.5)
    naive_ll = log_loss(all_y_actual, naive_preds)

    print(f"Mean log-loss: {ll:.4f} | Brier score loss: {bs:.4f} | Coin-flip: {cf:.4f} | Naive baseline: {naive_ll:.4f}")


def run_eval():
    t = matrix()
    w = walk_forward_cv(t[1], t[2], t[3], 5)
    naive_preds = naive_baseline(t[0], w[0])

    reliability_table(w[1], w[2])
    eval_metrics(w[1], w[2], naive_preds)

if __name__=="__main__":
    run_eval()
