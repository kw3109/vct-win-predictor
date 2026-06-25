import requests
from bs4 import BeautifulSoup
from dataclasses import dataclass
import sqlite3

# initialise dataclass MapResult
@dataclass
class MapResult:
    game_id: int
    map_name: str
    winner_name: str
    winner_score: int
    loser_name: str
    loser_score: int

# Module 1: fetch HTML webpage
''' 
    input: GET single VLR match page 
    output: raw HTMl file -> confirm server is responding
'''
def fetch(url):
    req = requests.get(url)
    webpage = BeautifulSoup(req.content, "html.parser")
    return webpage

# Module 2: extract information from HTML file
''' 
    input: HTML webpage file
    output: map name, team 1 score, team 2 score, winner
'''
def extract(webpage):
    results = []
    for game_div in webpage.select("div.vm-stats-game"):
        game_id = game_div["data-game-id"]
        # ignores game_id that doesn't need to be scraped
        if game_id == "all":
            continue

        #removes unwanted text from variable map_name
        map_span = game_div.select_one(".map span")
        map_name = map_span.find(string=True, recursive=False).strip()

        header = game_div.select_one(".vm-stats-game-header")
        winner_name, winner_score, loser_name, loser_score = None, None, None, None

        for team in header.select(".team"):
            name = team.select_one(".team-name").get_text("\n", strip = True)
            score_el = team.select_one(".score")
            score = int(score_el.get_text("\n", strip = True))

            if "mod-win" in score_el.get("class", []):
                winner_name, winner_score = name, score
            else:
                loser_name, loser_score = name, score
        
        results.append(MapResult(game_id, map_name, winner_name, winner_score, loser_name, loser_score))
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
            team1_name TEXT,
            team1_score INTEGER,
            team2_name TEXT,
            team2_score INTEGER,
            won INTEGER,
            PRIMARY KEY (game_id, team1_name)
        );
        """)
    for map_result in results:
        cur.execute(
            """
            INSERT OR IGNORE INTO maps
            (game_id, map_name, team1_name, team1_score, team2_name, team2_score, won)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """, 
            (map_result.game_id, map_result.map_name, map_result.winner_name, map_result.winner_score, map_result.loser_name, map_result.loser_score, 1)
            )
        cur.execute(
            """
            INSERT OR IGNORE INTO maps
            (game_id, map_name, team1_name, team1_score, team2_name, team2_score, won)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """, 
            (map_result.game_id, map_result.map_name, map_result.loser_name, map_result.loser_score, map_result.winner_name, map_result.winner_score, 0)
            )
    conn.commit()

#main function
def main():
    url = "https://www.vlr.gg/660369/furia-vs-leviat-n-vct-2026-americas-stage-1-ur1"
    webpage = fetch(url)
    print("Webpage has been fetched")
    results = extract(webpage)
    print("Data has been extracted")
    store(results)
    print("Data has been stored")

if __name__=="__main__":
    main()


