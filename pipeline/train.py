import sqlite3
import argparse
from datetime import date as _date
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
import random

# T8: shared shrinkage + time-decay helpers.
# HALFLIFE_DAYS: a game this many days old counts for half as much as a fresh one.
# SHRINK_K: pseudo-count of neutral "prior" games blended in — the more games we have, the less it matters.
HALFLIFE_DAYS = 60
SHRINK_K = 3

def _decay_weight(row_date, as_of_date, halflife_days=HALFLIFE_DAYS):
    days = (_date.fromisoformat(as_of_date) - _date.fromisoformat(row_date)).days
    return 0.5 ** (days / halflife_days)

# shrinks a decay-weighted rate toward `prior` — thin/old history pulls hard toward the prior,
# lots of recent history barely moves off the raw weighted rate
def _shrink_rate(weighted_hits, weighted_total, k=SHRINK_K, prior=0.5):
    return (weighted_hits + k * prior) / (weighted_total + k)

# Module 1: fetch features and compute winrate
def fetch_features(team, map_name, as_of_date):
    conn = sqlite3.connect('map_data.db')
    cur = conn.cursor()

    # date < as_of_date is one of the most important features to ensure the model is leakage-free
    cur.execute(
        """
        SELECT won, date FROM maps
        WHERE team1_name = ? AND map_name = ? AND date < ?
        """, (team, map_name, as_of_date)
    )
    rows = cur.fetchall()
    conn.close()

    weighted_wins = 0.0
    weighted_total = 0.0
    for won, row_date in rows:
        w = _decay_weight(row_date, as_of_date)
        weighted_wins += won * w
        weighted_total += w

    # no rows -> weighted_total is 0 -> shrink_rate collapses to the neutral prior (0.5)
    return _shrink_rate(weighted_wins, weighted_total)

# Module 2: builds the winrate_diff feature
def build_feature_windiff(team1, team2, map_name, date):
    t1_wr = fetch_features(team1, map_name, date)
    t2_wr = fetch_features(team2, map_name, date)
    return (t1_wr - t2_wr)

# T7/T8: average round-margin for a team on a map, normalized to a 13-round map so it's roughly
# [-1, 1], decay-weighted by recency and shrunk toward 0 when history is thin or old
def fetch_round_diff(team, map_name, as_of_date):
    conn = sqlite3.connect('map_data.db')
    cur = conn.cursor()
    cur.execute(
        """
        SELECT team1_score, team2_score, date FROM maps
        WHERE team1_name = ? AND map_name = ? AND date < ?
        """, (team, map_name, as_of_date)
    )
    rows = cur.fetchall()
    conn.close()

    weighted_margin = 0.0
    weighted_total = 0.0
    for t1, t2, row_date in rows:
        w = _decay_weight(row_date, as_of_date)
        weighted_margin += ((t1 - t2) / 13) * w
        weighted_total += w

    # shrink toward 0 (a pseudo-count of SHRINK_K neutral games with margin 0)
    return weighted_margin / (weighted_total + SHRINK_K)

def build_feature_round_diff(team1, team2, map_name, date):
    t1_rd = fetch_round_diff(team1, map_name, date)
    t2_rd = fetch_round_diff(team2, map_name, date)
    return (t1_rd - t2_rd)

# T7/T8: attack-side and defense-side round win rates for a team on a map, decay-weighted by
# recency and shrunk toward 0.5 when history is thin or old.
# team's attack rounds played = team's atk rounds won + opponent's def rounds won (every attack round
# is won either by the attacker or by the defender), and symmetrically for defense rounds.
def fetch_side_rates(team, map_name, as_of_date):
    conn = sqlite3.connect('map_data.db')
    cur = conn.cursor()
    cur.execute(
        """
        SELECT team1_atk_won, team1_def_won, team2_atk_won, team2_def_won, date FROM maps
        WHERE team1_name = ? AND map_name = ? AND date < ?
        """, (team, map_name, as_of_date)
    )
    rows = cur.fetchall()
    conn.close()

    w_atk_won = w_atk_played = w_def_won = w_def_played = 0.0
    for t1_atk, t1_def, t2_atk, t2_def, row_date in rows:
        w = _decay_weight(row_date, as_of_date)
        w_atk_won += t1_atk * w
        w_atk_played += (t1_atk + t2_def) * w
        w_def_won += t1_def * w
        w_def_played += (t1_def + t2_atk) * w

    atk_rate = _shrink_rate(w_atk_won, w_atk_played)
    def_rate = _shrink_rate(w_def_won, w_def_played)
    return (atk_rate, def_rate)

def build_feature_side_diff(team1, team2, map_name, date):
    t1_atk, t1_def = fetch_side_rates(team1, map_name, date)
    t2_atk, t2_def = fetch_side_rates(team2, map_name, date)
    return (t1_atk - t2_atk, t1_def - t2_def)

# T7/T8: rolling form — decay-weighted win rate over a team's last n maps (across any map),
# shrunk toward 0.5 when there are fewer than n games of history
def fetch_rolling_form(team, as_of_date, n=5):
    conn = sqlite3.connect('map_data.db')
    cur = conn.cursor()
    cur.execute(
        """
        SELECT won, date FROM maps
        WHERE team1_name = ? AND date < ?
        ORDER BY date DESC
        LIMIT ?
        """, (team, as_of_date, n)
    )
    rows = cur.fetchall()
    conn.close()

    weighted_wins = 0.0
    weighted_total = 0.0
    for won, row_date in rows:
        w = _decay_weight(row_date, as_of_date)
        weighted_wins += won * w
        weighted_total += w

    return _shrink_rate(weighted_wins, weighted_total)

def build_feature_form_diff(team1, team2, date, n=5):
    t1_form = fetch_rolling_form(team1, date, n)
    t2_form = fetch_rolling_form(team2, date, n)
    return (t1_form - t2_form)

# T7/T8: head-to-head — team1's decay-weighted win rate specifically against team2, shrunk toward
# 0.5 then centered to [-1, 1] so "no/thin history" reads as neutral (0.0) rather than "always lost"
def fetch_h2h(team1, team2, as_of_date):
    conn = sqlite3.connect('map_data.db')
    cur = conn.cursor()
    cur.execute(
        """
        SELECT won, date FROM maps
        WHERE team1_name = ? AND team2_name = ? AND date < ?
        """, (team1, team2, as_of_date)
    )
    rows = cur.fetchall()
    conn.close()

    weighted_wins = 0.0
    weighted_total = 0.0
    for won, row_date in rows:
        w = _decay_weight(row_date, as_of_date)
        weighted_wins += won * w
        weighted_total += w

    win_rate = _shrink_rate(weighted_wins, weighted_total)
    return win_rate * 2 - 1

# T7: full feature vector combining win-rate diff, round-margin diff, side-rate diffs, form diff, and H2H
def build_features(team1, team2, map_name, date):
    windiff = build_feature_windiff(team1, team2, map_name, date)
    round_diff = build_feature_round_diff(team1, team2, map_name, date)
    atk_diff, def_diff = build_feature_side_diff(team1, team2, map_name, date)
    form_diff = build_feature_form_diff(team1, team2, date)
    h2h = fetch_h2h(team1, team2, date)
    return [windiff, round_diff, atk_diff, def_diff, form_diff, h2h]

# Module 3: verifies the point-in-time feature is built correctly
def verify_build(team1_name, team2_name, map_name, date1, date2):
    d1 = build_feature_windiff(team1_name, team2_name, map_name, date1)
    d2 = build_feature_windiff(team1_name, team2_name, map_name, date2)
    print(f"diff at {date1}: {d1}")
    print(f"diff at {date2}: {d2}")

# Module 4: builds a logistic regression model
def matrix():
    X_matrix = []
    Y_matrix = []
    metadata = []
    game_ids = []

    conn = sqlite3.connect('map_data.db')
    cur = conn.cursor()
    # order by game_id as a tie-breaker so a game's two mirror rows are adjacent
    cur.execute("""
        SELECT game_id, team1_name, team2_name, map_name, date, won FROM maps
        ORDER BY date ASC, game_id ASC
    """)
    database = cur.fetchall()
    conn.close()

    for row in database:
        game_ids.append(row[0])
        X_matrix.append(build_features(row[1], row[2], row[3], row[4]))
        Y_matrix.append(row[5])
        metadata.append((row[1], row[2], row[3], row[4]))

    return(metadata, X_matrix, Y_matrix, game_ids)

# splits the data into 80% train and 20% validation
def temporal_split(X_matrix, Y_matrix):
    n = round(len(X_matrix)*0.8)
    x_train = X_matrix[:n]
    x_test = X_matrix[n:]
    y_train = Y_matrix[:n]
    y_test = Y_matrix[n:]

    return (x_train, y_train, x_test, y_test, n)

# T8: C=0.3 (stronger-than-default L2 penalty) shrinks coefficients toward 0 — model-level
# shrinkage, on top of the feature-level shrinkage above, since 6 features over ~100 games overfits
# fast at the sklearn default of C=1.0
MODEL_C = 0.3

# fit the data using logistic regression
def fit(x_train, y_train, x_test, y_test):
    train = LogisticRegression(random_state = 0, C = MODEL_C).fit(x_train, y_train)
    predict = train.predict_proba(x_test)

    ll = log_loss(y_test, predict)
    print(f"log loss: {ll}")
    return (ll, y_test, predict)

# sample 5 rows to do a verification test
def sample_test(data, y_test, predict):
    r = random.sample(list(zip(data, predict, y_test)), 5)
    actual = "0"
    for row in r:
        if row[2] == 1:
            actual = "won"
        else:
            actual = "lost"
        print(f"{row[0][0]} VS {row[0][1]} | map: {row[0][2]} | predict-win-prob: {round(row[1][1], 2)} | actual: {row[0][0]} {actual}")


def main():
    # sample verification test
    verify_build("LEVIATÁN", "G2 Esports", "Split", "2026-05-24", "2026-05-22")
    m = matrix()
    t = temporal_split(m[1], m[2])
    f = fit (t[0], t[1], t[2], t[3])
    n = t[4]
    data = m[0][n:]
    sample_test(data, f[1], f[2])
     
if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--eval", action="store_true", help="run walk-forward CV evaluation")
    args = parser.parse_args()

    if args.eval:
        from eval import run_eval
        run_eval()
    else:
        main()


    
