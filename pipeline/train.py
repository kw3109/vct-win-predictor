import sqlite3
# team, map, as_of_date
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

# computes the winrate_diff feature 
def diff(team1, team2, map_name, date):
    t1_wr = fetch_features(team1, map_name, date)
    t2_wr = fetch_features(team2, map_name, date)
    return (t1_wr - t2_wr)

# verifies the point-in-time feature is working correctly
def verify(team1_name, team2_name, map_name, date1, date2):
    d1 = diff(team1_name, team2_name, map_name, date1)
    d2 = diff(team1_name, team2_name, map_name, date2)
    print(f"diff at {date1}: {d1}")
    print(f"diff at {date2}: {d2}")

def main():
    # sample verification test
    verify("LEVIATÁN", "G2 Esports", "Split", "2026-05-24", "2026-05-22")
    
if __name__=="__main__":
    main()


    
