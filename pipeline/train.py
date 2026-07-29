import sqlite3
import argparse
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
import random

# Module 1: fetch features and compute winrate
def fetch_features(team, map_name, as_of_date):
    conn = sqlite3.connect('map_data.db')
    cur = conn.cursor()
    wins = 0
    losses = 0
    
    # date < as_of_date is one of the most important features to ensure the model is leakage-free
    cur.execute(
        """
        SELECT won FROM maps
        WHERE team1_name = ? AND map_name = ? AND date < ?
        """, (team, map_name, as_of_date)
    )
    rows = cur.fetchall()
    conn.close()

    for row in rows:
        if row[0] == 1:
            wins += 1
        else:
            losses += 1

    if wins == 0 and losses == 0:
        return 0.0
    winrate = wins/(wins + losses)
    return winrate

# Module 2: builds the winrate_diff feature
def build_feature_windiff(team1, team2, map_name, date):
    t1_wr = fetch_features(team1, map_name, date)
    t2_wr = fetch_features(team2, map_name, date)
    return (t1_wr - t2_wr)

# T7: average round-margin for a team on a map, normalized to a 13-round map so it's roughly [-1, 1]
def fetch_round_diff(team, map_name, as_of_date):
    conn = sqlite3.connect('map_data.db')
    cur = conn.cursor()
    cur.execute(
        """
        SELECT team1_score, team2_score FROM maps
        WHERE team1_name = ? AND map_name = ? AND date < ?
        """, (team, map_name, as_of_date)
    )
    rows = cur.fetchall()
    conn.close()

    if not rows:
        return 0.0
    margins = [(t1 - t2) / 13 for t1, t2 in rows]
    return sum(margins) / len(margins)

def build_feature_round_diff(team1, team2, map_name, date):
    t1_rd = fetch_round_diff(team1, map_name, date)
    t2_rd = fetch_round_diff(team2, map_name, date)
    return (t1_rd - t2_rd)

# T7: attack-side and defense-side round win rates for a team on a map
# team's attack rounds played = team's atk rounds won + opponent's def rounds won (every attack round
# is won either by the attacker or by the defender), and symmetrically for defense rounds.
def fetch_side_rates(team, map_name, as_of_date):
    conn = sqlite3.connect('map_data.db')
    cur = conn.cursor()
    cur.execute(
        """
        SELECT team1_atk_won, team1_def_won, team2_atk_won, team2_def_won FROM maps
        WHERE team1_name = ? AND map_name = ? AND date < ?
        """, (team, map_name, as_of_date)
    )
    rows = cur.fetchall()
    conn.close()

    if not rows:
        return (0.0, 0.0)

    atk_won = sum(r[0] for r in rows)
    def_won = sum(r[1] for r in rows)
    atk_played = atk_won + sum(r[3] for r in rows)
    def_played = def_won + sum(r[2] for r in rows)

    atk_rate = atk_won / atk_played if atk_played else 0.0
    def_rate = def_won / def_played if def_played else 0.0
    return (atk_rate, def_rate)

def build_feature_side_diff(team1, team2, map_name, date):
    t1_atk, t1_def = fetch_side_rates(team1, map_name, date)
    t2_atk, t2_def = fetch_side_rates(team2, map_name, date)
    return (t1_atk - t2_atk, t1_def - t2_def)

# T7: rolling form — win rate over a team's last n maps, across any map
def fetch_rolling_form(team, as_of_date, n=5):
    conn = sqlite3.connect('map_data.db')
    cur = conn.cursor()
    cur.execute(
        """
        SELECT won FROM maps
        WHERE team1_name = ? AND date < ?
        ORDER BY date DESC
        LIMIT ?
        """, (team, as_of_date, n)
    )
    rows = cur.fetchall()
    conn.close()

    if not rows:
        return 0.0
    return sum(r[0] for r in rows) / len(rows)

def build_feature_form_diff(team1, team2, date, n=5):
    t1_form = fetch_rolling_form(team1, date, n)
    t2_form = fetch_rolling_form(team2, date, n)
    return (t1_form - t2_form)

# T7: head-to-head — team1's win rate specifically against team2, centered to [-1, 1] so
# "no history" (0.0) reads as neutral rather than "team1 always lost"
def fetch_h2h(team1, team2, as_of_date):
    conn = sqlite3.connect('map_data.db')
    cur = conn.cursor()
    cur.execute(
        """
        SELECT won FROM maps
        WHERE team1_name = ? AND team2_name = ? AND date < ?
        """, (team1, team2, as_of_date)
    )
    rows = cur.fetchall()
    conn.close()

    if not rows:
        return 0.0
    win_rate = sum(r[0] for r in rows) / len(rows)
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

# fit the data using logistic regression
def fit(x_train, y_train, x_test, y_test):
    train = LogisticRegression(random_state = 0).fit(x_train, y_train)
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


    
