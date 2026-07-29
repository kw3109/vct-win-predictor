import requests
from bs4 import BeautifulSoup
from dataclasses import dataclass
import sqlite3
import re
import time

# retries transient connection/SSL errors (VLR occasionally resets the connection under
# sustained scraping) with a short backoff, instead of letting one flaky request kill the run
def get_with_retry(url, retries=3, backoff=3):
    for attempt in range(1, retries + 1):
        try:
            return requests.get(url)
        except requests.exceptions.RequestException:
            if attempt == retries:
                raise
            time.sleep(backoff * attempt)

# initialise dataclass MapResult
@dataclass
class MapResult:
    game_id: int
    map_name: str
    winner_name: str
    winner_score: int
    winner_atk_won: int
    winner_def_won: int
    loser_name: str
    loser_score: int
    loser_atk_won: int
    loser_def_won: int
    date: str

# Module 1: fetch all match pages from an event
''' 
    input: GET one VLR match event page
    output: array of match HTML webpages to scrape
'''
def fetch(url):
    results = []
    req = get_with_retry(url)
    # wait 2 seconds 
    time.sleep(2)
    webpage = BeautifulSoup(req.content, "html.parser")
    # pattern variable to isolate the specific syntax of match pages
    pattern = re.compile(r'^/\d')

    for match in webpage.select("div.wf-card"):
        for link in match.select('a[href]'):
            href = link.get('href')
            if pattern.match(href):
                results.append(href)
    return results

# Module 2: extract information from HTML file
''' 
    input: HTML webpage file
    output: map name, team 1 score, team 2 score, winner
'''
def extract(webpage_raw):
    results = []
    base_url = "https://www.vlr.gg"
    url = base_url + webpage_raw
    req = get_with_retry(url)
    time.sleep(2)
    webpage = BeautifulSoup(req.content, "html.parser")
    
    for game_div in webpage.select("div.vm-stats-game"):
        game_id = game_div["data-game-id"]
        # ignores game_id that doesn't need to be scraped
        if game_id == "all":
            continue

        #removes unwanted text from variable map_name
        map_span = game_div.select_one(".map span")
        map_name = map_span.find(string=True, recursive=False).strip()

        header = game_div.select_one(".vm-stats-game-header")
        winner_name, winner_score, winner_atk, winner_def = None, None, None, None
        loser_name, loser_score, loser_atk, loser_def = None, None, None, None

        for team in header.select(".team"):
            name = team.select_one(".team-name").get_text("\n", strip = True)
            score_el = team.select_one(".score")
            score = int(score_el.get_text("\n", strip = True))
            # mod-t = rounds won on attack, mod-ct = rounds won on defense
            atk_won = int(team.select_one(".mod-t").get_text(strip = True))
            def_won = int(team.select_one(".mod-ct").get_text(strip = True))

            if "mod-win" in score_el.get("class", []):
                winner_name, winner_score, winner_atk, winner_def = name, score, atk_won, def_won
            else:
                loser_name, loser_score, loser_atk, loser_def = name, score, atk_won, def_won
        date = webpage.select_one("div.moment-tz-convert[data-utc-ts]")
        timestamp = date["data-utc-ts"].split(" ")[0]
        results.append(MapResult(
            game_id, map_name,
            winner_name, winner_score, winner_atk, winner_def,
            loser_name, loser_score, loser_atk, loser_def,
            timestamp
        ))
        print(f"Match {game_id} at {timestamp} has been stored.")
    return results

# Module 3: store MapResult within a SQLite database
'''
    input: results containing MapResult data
    output: results stored in a .db file
'''
def store(results):
    conn = sqlite3.connect('map_data.db')
    cur = conn.cursor()
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS maps(
            game_id INTEGER,
            map_name TEXT,
            date TEXT,
            team1_name TEXT,
            team1_score INTEGER,
            team2_name TEXT,
            team2_score INTEGER,
            team1_atk_won INTEGER,
            team1_def_won INTEGER,
            team2_atk_won INTEGER,
            team2_def_won INTEGER,
            won INTEGER,
            PRIMARY KEY (game_id, team1_name)
        );
        """)
    for map_result in results:
        cur.execute(
            """
            INSERT OR IGNORE INTO maps
            (game_id, map_name, date, team1_name, team1_score, team2_name, team2_score,
             team1_atk_won, team1_def_won, team2_atk_won, team2_def_won, won)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (map_result.game_id, map_result.map_name, map_result.date,
             map_result.winner_name, map_result.winner_score, map_result.loser_name, map_result.loser_score,
             map_result.winner_atk_won, map_result.winner_def_won, map_result.loser_atk_won, map_result.loser_def_won,
             1)
            )
        cur.execute(
            """
            INSERT OR IGNORE INTO maps
            (game_id, map_name, date, team1_name, team1_score, team2_name, team2_score,
             team1_atk_won, team1_def_won, team2_atk_won, team2_def_won, won)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (map_result.game_id, map_result.map_name, map_result.date,
             map_result.loser_name, map_result.loser_score, map_result.winner_name, map_result.winner_score,
             map_result.loser_atk_won, map_result.loser_def_won, map_result.winner_atk_won, map_result.winner_def_won,
             0)
            )
    conn.commit()

#main function
def main():
    url = "https://www.vlr.gg/event/matches/2860/vct-2026-americas-stage-1/?series_id=all"
    webpagelist = fetch(url)
    print("Webpages have been fetched")
    for webpage in webpagelist:
        results = extract(webpage)
        store(results)
    print("Data has been extracted")
    print("Data has been stored")

if __name__=="__main__":
    main()


