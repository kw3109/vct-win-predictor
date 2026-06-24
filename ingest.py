import requests
from bs4 import BeautifulSoup
from dataclasses import dataclass

# Module 1: fetch HTML webpage
''' input: GET single VLR match page 
    output: raw HTMl file -> confirm server is responding
'''
webpage = requests.get("https://www.vlr.gg/660369/furia-vs-leviat-n-vct-2026-americas-stage-1-ur1")
soup = BeautifulSoup(webpage.content, "html.parser")

with open ("webpage.html", "w", encoding='utf-8') as f:
    f.write(str(soup.prettify()))

# Module 2: extract information from HTML file
# ''' input: HTML webpage file
#     output: map name, team 1 score, team 2 score, winner
# '''
# @dataclass
# class team_data:
#     team_name: str
#     team_score: str
#     map_played: str

# with open ("webpage.html", "r", encoding='utf-8') as f:
#     content = f.read()
# soup = BeautifulSoup(content, "html.parser")

# team_name = soup.find('div', class_="team-name").get_text("\n", strip=True)
# team_score = soup.find('div', class_="score").get_text("\n", strip=True)

# test_team = team_data(team_name, team_score, None)
# print(test_team)



