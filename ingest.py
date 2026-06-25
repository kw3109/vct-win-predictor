import requests
from bs4 import BeautifulSoup
from dataclasses import dataclass

# Module 1: fetch HTML webpage
''' input: GET single VLR match page 
    output: raw HTMl file -> confirm server is responding
'''
req = requests.get("https://www.vlr.gg/660369/furia-vs-leviat-n-vct-2026-americas-stage-1-ur1")
webpage = BeautifulSoup(req.content, "html.parser")

# Module 2: extract information from HTML file
''' input: HTML webpage file
    output: map name, team 1 score, team 2 score, winner
'''
@dataclass
class MapResult:
    game_id: str
    map_name: str
    winner_name: str
    winner_score: int
    loser_name: str
    loser_score: int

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





