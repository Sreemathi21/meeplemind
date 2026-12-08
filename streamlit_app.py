import os
import time
from pathlib import Path
import streamlit as st
import chromadb
from sentence_transformers import SentenceTransformer
from google import genai
import numpy as np

st.set_page_config(page_title="MeepleMind", page_icon="🎲", layout="wide")

# ---------------- Configuration ----------------
GEMINI_API_KEY = st.secrets.get("GEMINI_API_KEY", os.getenv("GEMINI_API_KEY", ""))
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite")
if not GEMINI_API_KEY:
    st.error("GEMINI_API_KEY is missing. Add it in Streamlit app Settings → Secrets.")
    st.stop()
client = genai.Client(api_key=GEMINI_API_KEY)

def generate_gemini_response(prompt, max_attempts=4):
    """Call Gemini with retries for temporary service-unavailable errors."""
    delays = [2, 4, 8]
    for attempt in range(max_attempts):
        try:
            return client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
            )
        except Exception as exc:
            error_text = str(exc).upper()
            is_temporary = any(
                marker in error_text
                for marker in ("503", "UNAVAILABLE", "HIGH DEMAND", "502", "504")
            )
            if not is_temporary or attempt == max_attempts - 1:
                if is_temporary:
                    raise RuntimeError(
                        "Gemini is temporarily busy (503). Please wait a minute and try again. "
                        "Your app and game database are working; this is a temporary Gemini service issue."
                    ) from exc
                raise
            wait_seconds = delays[attempt]
            time.sleep(wait_seconds)


GAMES = [
    {"name":"Pandemic", "min":2,"max":4,"time":45,"category":"Cooperative","complexity":"Medium","vibes":"Cooperative, Strategic, Family Friendly", "description":"Players work as a disease-control team, travelling the world, treating outbreaks, collecting city cards and discovering cures before outbreaks and infection overwhelm the world. Each role has a special ability. The team wins together by finding cures."},
    {"name":"The Crew", "min":2,"max":5,"time":20,"category":"Card Game","complexity":"Medium","vibes":"Cooperative, Strategic, Quick & Casual", "description":"A cooperative trick-taking card game played across missions. Players try to win specific tricks, but communication is limited, so they must infer teammates' cards and coordinate carefully."},
    {"name":"Codenames", "min":2,"max":8,"time":15,"category":"Word Game","complexity":"Easy","vibes":"Fun & Party, Competitive, Social", "description":"Two teams compete to identify their agents from a grid of words. A spymaster gives a one-word clue and a number; teammates choose related words while avoiding the opposing team and the assassin."},
    {"name":"One Night Ultimate Werewolf", "min":3,"max":10,"time":10,"category":"Social Deduction","complexity":"Easy","vibes":"Social Deduction, Fun & Party, Competitive", "description":"Players receive hidden roles such as werewolf or villager. During a short night phase roles perform secret actions, then everyone discusses and votes to identify a werewolf. Roles may change during the night."},
    {"name":"Ticket to Ride", "min":2,"max":5,"time":45,"category":"Strategy","complexity":"Easy","vibes":"Strategic, Competitive, Family Friendly", "description":"Players collect coloured train cards and claim railway routes between cities. Completing destination tickets scores points; longer routes and connected networks are valuable, while opponents may block routes."},
    {"name":"Dixit", "min":3,"max":8,"time":30,"category":"Party Game","complexity":"Easy","vibes":"Fun & Party, Family Friendly, Creative", "description":"Players use surreal illustrated cards. The storyteller gives a clue for one chosen card; others submit cards that fit. Players score when some, but not all, opponents identify the storyteller's card."},
    {"name":"Forbidden Island", "min":2,"max":4,"time":30,"category":"Cooperative","complexity":"Easy","vibes":"Cooperative, Family Friendly, Strategic", "description":"A team of adventurers explores a sinking island, collects four treasures and escapes by helicopter before the island floods. Players use special roles and coordinate movement and tile control."},
    {"name":"Spirit Island", "min":1,"max":4,"time":120,"category":"Cooperative","complexity":"Hard","vibes":"Cooperative, Strategic", "description":"Players are powerful spirits defending an island from invading colonists. They grow their presence, gain powers and coordinate effects to manage invaders, fear and blight. It is a deep cooperative strategy game."},
    {"name":"Hanabi", "min":2,"max":5,"time":25,"category":"Card Game","complexity":"Medium","vibes":"Cooperative, Strategic, Quick & Casual", "description":"Players hold their cards facing away so they cannot see their own hands. Teammates give limited clues about colours or numbers to build five ascending fireworks sequences without wasting too many tokens or making mistakes."},
    {"name":"Just One", "min":3,"max":7,"time":20,"category":"Party Game","complexity":"Easy","vibes":"Cooperative, Fun & Party, Family Friendly", "description":"A cooperative word-guessing party game. Everyone writes one-word clues for the active guesser, but duplicate clues are removed before the guesser sees them. The group tries to guess as many mystery words as possible."},
    {"name":"The Resistance: Avalon", "min":5,"max":10,"time":30,"category":"Social Deduction","complexity":"Medium","vibes":"Social Deduction, Fun & Party, Competitive", "description":"Players are secretly loyal to good or evil. The group proposes teams for quests; selected players secretly pass or fail missions. Good tries to complete quests while evil sabotages them and may later identify Merlin."},
    {"name":"Coup", "min":2,"max":6,"time":15,"category":"Card Game","complexity":"Easy","vibes":"Social Deduction, Competitive, Quick & Casual", "description":"Players bluff about having influential character cards to take actions, gain coins and eliminate opponents. Other players may challenge claims or block actions. The last player with influence remaining wins."},
    {"name":"Skull", "min":3,"max":6,"time":20,"category":"Party Game","complexity":"Easy","vibes":"Bluffing, Fun & Party, Competitive", "description":"A push-your-luck bluffing game using flower and skull discs. Players place discs face down, then bid on how many flowers they can reveal without finding a skull. Successful bids earn points; a skull can cost a disc."},
    {"name":"Wavelength", "min":2,"max":12,"time":30,"category":"Party Game","complexity":"Easy","vibes":"Fun & Party, Social, Cooperative", "description":"Teams try to locate a hidden target on a spectrum between two opposites. A clue-giver gives a clue that suggests where the target lies, and teammates discuss and move a dial to the likely position."},
    {"name":"Sushi Go!", "min":2,"max":5,"time":15,"category":"Card Game","complexity":"Easy","vibes":"Quick & Casual, Competitive, Family Friendly", "description":"A fast card-drafting game. Players choose one card from their hand and pass the rest, collecting sushi combinations such as maki rolls, sashimi and tempura to score points over three rounds."},
    {"name":"Kingdomino", "min":2,"max":4,"time":20,"category":"Family Game","complexity":"Easy","vibes":"Strategic, Family Friendly, Quick & Casual", "description":"Players draft domino-shaped landscape tiles and expand a kingdom around a starting castle. Matching terrain regions and multiplying their size by crowns scores points; the grid must fit within a limited square."},
    {"name":"Azul", "min":2,"max":4,"time":40,"category":"Abstract","complexity":"Medium","vibes":"Strategic, Competitive, Family Friendly", "description":"Players draft coloured tiles from factories and place them in pattern lines before moving completed rows to a wall. Careful placement creates points while taking unwanted tiles causes penalties."},
    {"name":"Carcassonne", "min":2,"max":5,"time":35,"category":"Strategy","complexity":"Easy","vibes":"Strategic, Competitive, Family Friendly", "description":"Players draw and place landscape tiles to build cities, roads, monasteries and fields. They may place followers to claim features and score when those features are completed or at the end."},
    {"name":"Catan", "min":3,"max":4,"time":75,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive, Family Friendly", "description":"Players collect resources produced by numbered hexes, trade with each other and build roads, settlements and cities. They race to reach the victory-point target while managing robber placement and resource scarcity."},
    {"name":"Splendor", "min":2,"max":4,"time":30,"category":"Strategy","complexity":"Easy","vibes":"Strategic, Competitive, Quick & Casual", "description":"Players collect gem tokens, purchase development cards and attract nobles. Cards provide permanent gem bonuses, helping players afford increasingly valuable cards and race to the required prestige points."},
    {"name":"Love Letter", "min":2,"max":6,"time":20,"category":"Card Game","complexity":"Easy","vibes":"Bluffing, Competitive, Quick & Casual", "description":"Players draw and play one card each turn, using character effects to eliminate rivals or gain information. The aim is to have the highest-value card at the end of a round or be the last player remaining."},
    {"name":"Exploding Kittens", "min":2,"max":5,"time":15,"category":"Card Game","complexity":"Easy","vibes":"Fun & Party, Competitive, Quick & Casual", "description":"A humorous push-your-luck card game. Players draw cards and try not to draw an Exploding Kitten. Action cards let them skip, attack, shuffle or manipulate the deck; a Defuse card can save a player."},
    {"name":"Dobble", "min":2,"max":8,"time":15,"category":"Party Game","complexity":"Easy","vibes":"Fun & Party, Family Friendly, Quick & Casual", "description":"A fast visual perception game. Any two cards share exactly one symbol; players race to spot and call out the matching symbol in several mini-game variations."},
    {"name":"Outfoxed!", "min":2,"max":4,"time":20,"category":"Family Game","complexity":"Easy","vibes":"Cooperative, Family Friendly", "description":"A cooperative deduction game in which young detectives gather clues and use a decoder to eliminate suspects. Players work together to identify which fox stole the pie before the culprit escapes."},
    {"name":"Rhino Hero", "min":2,"max":5,"time":10,"category":"Family Game","complexity":"Easy","vibes":"Family Friendly, Fun & Party, Quick & Casual", "description":"Players take turns stacking folded wall and roof cards to build a tall wobbly skyscraper and move the Rhino Hero figure. The player who causes the tower to fall loses or the first to use all cards wins, depending on edition."},
    {"name":"Ghost Blitz", "min":2,"max":8,"time":20,"category":"Party Game","complexity":"Easy","vibes":"Fun & Party, Family Friendly, Quick & Casual", "description":"Players race to grab the correct wooden object after revealing a card. If an object appears with its true colour, grab it; otherwise identify the object and colour missing from the card."},
    {"name":"7 Wonders", "min":3,"max":7,"time":30,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive", "description":"A card-drafting civilization game played over three ages. Players develop resources, science, military strength, commerce and civic structures while passing hands of cards around the table."},
    {"name":"Mysterium", "min":2,"max":7,"time":45,"category":"Cooperative","complexity":"Medium","vibes":"Cooperative, Creative, Family Friendly", "description":"One player is a ghost who communicates through abstract illustrated vision cards. Psychic investigators interpret the clues to identify suspects, locations and objects connected to a mystery."},
    {"name":"Decrypto", "min":3,"max":8,"time":30,"category":"Word Game","complexity":"Medium","vibes":"Strategic, Fun & Party, Competitive", "description":"Two teams encode and decode secret three-digit codes using word clues. Teammates must understand their own clues while opponents try to intercept the code from repeated hints."},
    {"name":"Happy Salmon", "min":3,"max":8,"time":2,"category":"Party Game","complexity":"Easy","vibes":"Fun & Party, Quick & Casual, Family Friendly", "description":"A loud, fast party card game. Players call out actions such as high-five or happy salmon and find another player with the matching card, performing the action before discarding it."},
    {"name":"UNO", "min":2,"max":10,"time":30,"category":"Card Game","complexity":"Easy","vibes":"Fun & Party, Family Friendly, Competitive", "description":"Players match the top discard by colour or number and use action cards such as Skip, Reverse and Draw Two. Wild cards change the colour. The first player to empty their hand wins the round."},
    {"name":"Ludo", "min":2,"max":4,"time":30,"category":"Traditional Indian Game","complexity":"Easy","vibes":"Family Friendly, Competitive, Quick & Casual", "description":"Players roll a die to move four tokens around a cross-shaped track from home to the finish. Landing on an opponent can send their token home; the first to bring all tokens to the centre wins."},
    {"name":"Carrom", "min":2,"max":4,"time":30,"category":"Traditional Indian Game","complexity":"Easy","vibes":"Competitive, Family Friendly", "description":"Players flick a striker across a square wooden board to pocket their assigned carrom men and the queen. Accurate angles, rebounds and control are important; rules vary by format."},
    {"name":"Chess", "min":2,"max":2,"time":30,"category":"Abstract","complexity":"Hard","vibes":"Strategic, Competitive", "description":"A two-player strategy game on an 8-by-8 board. Each piece moves differently; players attack, defend and plan to checkmate the opponent's king. There is no luck from dice or cards."},
    {"name":"Snakes and Ladders", "min":2,"max":6,"time":20,"category":"Family Game","complexity":"Easy","vibes":"Family Friendly, Quick & Casual", "description":"Players roll a die and move along numbered squares. Landing at the bottom of a ladder advances a token; landing on a snake sends it backwards. The first to reach the final square wins."},
    {"name":"Jenga", "min":1,"max":8,"time":20,"category":"Party Game","complexity":"Easy","vibes":"Fun & Party, Family Friendly, Quick & Casual", "description":"Players take turns removing one wooden block from a tower and placing it on top without making the tower collapse. Steady hands and careful choices are essential."},
    {"name":"Indian Rummy", "min":2,"max":6,"time":30,"category":"Card Game","complexity":"Medium","vibes":"Strategic, Competitive", "description":"Players draw and discard cards to arrange them into valid sequences and sets. A valid declaration generally requires at least one pure sequence; exact scoring and rules depend on the variant."},
    {"name":"Tambola", "min":2,"max":20,"time":45,"category":"Party Game","complexity":"Easy","vibes":"Fun & Party, Family Friendly", "description":"A number-calling game also known as Housie or Bingo. Players mark called numbers on ticket grids and claim announced patterns such as early five, rows or full house."},
    {"name":"Scrabble", "min":2,"max":4,"time":60,"category":"Word Game","complexity":"Medium","vibes":"Strategic, Competitive, Family Friendly", "description":"Players use letter tiles to form crossword-style words on a board. Letter values and premium squares determine scores; vocabulary, board positioning and tile management matter."},
    {"name":"Monopoly", "min":2,"max":8,"time":120,"category":"Family Game","complexity":"Easy","vibes":"Competitive, Family Friendly", "description":"Players move around a property board, buy properties, collect rent, trade and build houses or hotels. The aim is to remain financially solvent while opponents go bankrupt."},
    {"name":"Checkers", "min":2,"max":2,"time":30,"category":"Abstract","complexity":"Easy","vibes":"Strategic, Competitive", "description":"A two-player board game in which pieces move diagonally and capture by jumping opposing pieces. Reaching the far side crowns a piece as a king with expanded movement."},
    {"name":"Connect Four", "min":2,"max":2,"time":10,"category":"Abstract","complexity":"Easy","vibes":"Strategic, Competitive, Quick & Casual", "description":"Players alternately drop coloured discs into a vertical grid. The goal is to make four discs in a row horizontally, vertically or diagonally while blocking the opponent."},
    {"name":"Cluedo", "min":2,"max":6,"time":45,"category":"Family Game","complexity":"Medium","vibes":"Strategic, Deduction, Family Friendly", "description":"Players investigate a murder mystery by moving through rooms, making suggestions and gathering information. They deduce the hidden suspect, weapon and room from cards not held by players."},
    {"name":"Pictionary", "min":3,"max":16,"time":60,"category":"Party Game","complexity":"Easy","vibes":"Fun & Party, Family Friendly, Creative", "description":"Teams race to guess words or phrases from a teammate's drawing. The artist cannot speak or use letters/numbers; quick sketching and communication are key."},
    {"name":"Taboo", "min":4,"max":10,"time":30,"category":"Party Game","complexity":"Easy","vibes":"Fun & Party, Family Friendly", "description":"A player describes a target word to teammates without saying the target or a list of forbidden related words. Teams race against a timer to guess as many as possible."},
    {"name":"Boggle", "min":2,"max":8,"time":15,"category":"Word Game","complexity":"Easy","vibes":"Quick & Casual, Competitive, Family Friendly", "description":"Players search a shaking grid of letter dice for words by connecting adjacent letters. Words must meet a minimum length and cannot reuse a cube in one word; unique words score."},
    {"name":"Go Fish", "min":2,"max":6,"time":15,"category":"Card Game","complexity":"Easy","vibes":"Family Friendly, Quick & Casual", "description":"Players ask opponents for a rank they already hold. If the opponent has cards of that rank they hand them over; otherwise the asker draws from the pool. Players collect matching sets."},
    {"name":"Crazy Eights", "min":2,"max":7,"time":15,"category":"Card Game","complexity":"Easy","vibes":"Family Friendly, Quick & Casual, Competitive", "description":"Players take turns matching the discard pile by suit or rank. Eights are wild and let a player choose the next suit. The first to play all cards wins."},
    {"name":"Old Maid", "min":2,"max":8,"time":15,"category":"Card Game","complexity":"Easy","vibes":"Family Friendly, Quick & Casual", "description":"Players form and discard matching pairs, then draw cards from one another. One unmatched card, the Old Maid, remains; the player holding it at the end loses."},
    {"name":"Hearts", "min":3,"max":4,"time":30,"category":"Card Game","complexity":"Medium","vibes":"Strategic, Competitive", "description":"A trick-taking card game where players usually try to avoid taking hearts and the queen of spades, which carry penalty points. Passing cards and following suit shape each hand."},
    {"name":"Spades", "min":2,"max":4,"time":30,"category":"Card Game","complexity":"Medium","vibes":"Strategic, Competitive", "description":"A trick-taking game, commonly played in partnerships. Players bid how many tricks they expect to take; spades are trump. Teams score by meeting bids while managing overtricks and penalties."},
    {"name":"Bluff", "min":2,"max":6,"time":20,"category":"Card Game","complexity":"Easy","vibes":"Bluffing, Social Deduction, Competitive", "description":"A shedding and bluffing card game. Players place cards face down while declaring a rank; opponents may challenge if they suspect a false claim. The aim is to get rid of all cards."},
    {"name":"Pallanguzhi", "min":2,"max":2,"time":20,"category":"Traditional Indian Game","complexity":"Medium","vibes":"Strategic, Traditional, Competitive", "description":"A traditional South Indian mancala-style game played with a wooden board of pits and shells or seeds. Players sow counters around pits and capture according to the local variant's counting rules."},
    {"name":"Chowka Bara", "min":2,"max":4,"time":30,"category":"Traditional Indian Game","complexity":"Easy","vibes":"Family Friendly, Strategic, Competitive", "description":"A traditional Indian race game played on a cross-shaped board, often using cowrie shells or dice-like pieces to determine movement. Players race tokens around the track and try to reach home."},
    {"name":"Aadu Puli Aattam", "min":2,"max":2,"time":30,"category":"Traditional Indian Game","complexity":"Medium","vibes":"Strategic, Abstract, Competitive", "description":"A traditional Tamil strategy game known as Goats and Tigers. One player controls tigers that capture goats; the other places and moves goats to surround and immobilize the tigers."},

        {"name": "Balance Challenge", "min": 1, "max": 8, "time": 5, "category": "Skill", "complexity": "Low", "vibes": "Active, Competitive", "description": "Try simple balance poses and see who can hold them the longest safely."},
    {"name": "Staring Contest", "min": 2, "max": 2, "time": 3, "category": "Quick Game", "complexity": "Low", "vibes": "Funny, Competitive", "description": "Look into the other player's eyes and try not to blink or laugh."},
    {"name": "No-Smiling Challenge", "min": 2, "max": 10, "time": 5, "category": "Party", "complexity": "Low", "vibes": "Funny, Competitive", "description": "Try to make others laugh while keeping a straight face."},
    {"name": "Whisper Challenge", "min": 2, "max": 10, "time": 15, "category": "Party", "complexity": "Low", "vibes": "Funny, Social", "description": "Guess a spoken phrase while wearing headphones or listening to loud music."},
    {"name": "Lip Reading Challenge", "min": 2, "max": 8, "time": 10, "category": "Party", "complexity": "Low", "vibes": "Funny, Social", "description": "Guess a phrase by watching another player's lips without hearing the words."},
    {"name": "Accent Challenge", "min": 2, "max": 8, "time": 10, "category": "Party", "complexity": "Low", "vibes": "Funny, Creative", "description": "Read a simple sentence in a randomly chosen accent or character voice."},
    {"name": "Emoji Guessing", "min": 1, "max": 10, "time": 10, "category": "Guessing", "complexity": "Low", "vibes": "Movies, Quick", "description": "Use emoji clues to represent a movie, phrase, place, or object for others to guess."},
    {"name": "Guess the Object", "min": 2, "max": 10, "time": 10, "category": "Guessing", "complexity": "Low", "vibes": "Curious, Quick", "description": "Describe an unseen object using clues while others try to identify it."},
    {"name": "Mystery Sound", "min": 2, "max": 10, "time": 10, "category": "Guessing", "complexity": "Low", "vibes": "Observation, Curious", "description": "Make or play a sound and let others guess what produced it."},
    {"name": "Who Am I?", "min": 3, "max": 12, "time": 15, "category": "Guessing", "complexity": "Low", "vibes": "Social, Thinking", "description": "Give each player a mystery identity and let them ask yes-or-no questions to discover it."},
    {"name": "Celebrity Guess", "min": 3, "max": 12, "time": 15, "category": "Guessing", "complexity": "Low", "vibes": "Movies, Social", "description": "Describe a famous person without using their name and let the group guess."},
    {"name": "Odd One Out", "min": 2, "max": 10, "time": 10, "category": "Thinking", "complexity": "Low", "vibes": "Thinking, Curious", "description": "Choose which item does not belong in a group and explain the reasoning."},
    {"name": "Would You Guess?", "min": 2, "max": 10, "time": 10, "category": "Trivia", "complexity": "Low", "vibes": "Curious, Social", "description": "Answer light general-knowledge questions and compare guesses with friends."},
    {"name": "Quick Quiz", "min": 1, "max": 12, "time": 10, "category": "Trivia", "complexity": "Low", "vibes": "Educational, Competitive", "description": "Answer a short set of trivia questions and score one point for each correct answer."},
    {"name": "True or False", "min": 2, "max": 12, "time": 10, "category": "Trivia", "complexity": "Low", "vibes": "Educational, Quick", "description": "Read surprising statements and decide whether each one is true or false."},
    {"name": "Trivia Relay", "min": 4, "max": 16, "time": 15, "category": "Team Game", "complexity": "Low", "vibes": "Educational, Teamwork", "description": "Teams take turns answering questions and passing the turn when they miss."},
    {"name": "Number Guessing", "min": 2, "max": 8, "time": 5, "category": "Thinking", "complexity": "Low", "vibes": "Thinking, Quick", "description": "One player chooses a number in a range and others guess using higher-or-lower hints."},
    {"name": "Fizz Buzz", "min": 2, "max": 12, "time": 5, "category": "Math", "complexity": "Low", "vibes": "Educational, Quick", "description": "Count in order while replacing multiples of chosen numbers with special words."},
    {"name": "Mental Math Race", "min": 1, "max": 8, "time": 5, "category": "Math", "complexity": "Medium", "vibes": "Thinking, Competitive", "description": "Solve quick arithmetic questions and score for speed and accuracy."},
    {"name": "Make 24", "min": 1, "max": 6, "time": 10, "category": "Math", "complexity": "Medium", "vibes": "Thinking, Puzzle", "description": "Use four numbers and basic arithmetic operations to make the result 24."},
    {"name": "Nim", "min": 2, "max": 2, "time": 10, "category": "Strategy", "complexity": "Medium", "vibes": "Thinking, Competitive", "description": "Remove objects from piles according to a chosen rule and avoid taking the final object."},
    {"name": "Dots and Boxes", "min": 2, "max": 2, "time": 15, "category": "Paper and Pencil", "complexity": "Low", "vibes": "Thinking, Competitive", "description": "Draw lines between dots to complete boxes and claim more squares than your opponent."},
    {"name": "Tic-Tac-Toe", "min": 2, "max": 2, "time": 5, "category": "Paper and Pencil", "complexity": "Low", "vibes": "Thinking, Quick", "description": "Place Xs and Os on a three-by-three grid and try to make a line of three."},
    {"name": "SOS", "min": 2, "max": 2, "time": 10, "category": "Paper and Pencil", "complexity": "Low", "vibes": "Thinking, Competitive", "description": "Take turns writing S or O on a grid and score points by forming SOS."},
    {"name": "Sprouts", "min": 2, "max": 2, "time": 15, "category": "Paper and Pencil", "complexity": "Medium", "vibes": "Thinking, Puzzle", "description": "Draw connecting lines between dots while following rules that limit each dot's connections."},
    {"name": "Battleship on Paper", "min": 2, "max": 2, "time": 20, "category": "Paper and Pencil", "complexity": "Medium", "vibes": "Strategy, Competitive", "description": "Hide ships on a grid and call coordinates to find the opponent's fleet."},
    {"name": "Four-in-a-Row", "min": 2, "max": 2, "time": 10, "category": "Strategy", "complexity": "Low", "vibes": "Thinking, Competitive", "description": "Drop counters into a grid and connect four in a row before the opponent."},
    {"name": "Paper Football", "min": 2, "max": 2, "time": 10, "category": "Skill", "complexity": "Low", "vibes": "Competitive, Quick", "description": "Flick a folded paper triangle across a table toward the opponent's goal."},
    {"name": "Mancala", "min": 2, "max": 2, "time": 15, "category": "Strategy", "complexity": "Low", "vibes": "Thinking, Competitive", "description": "Move seeds around pits and try to collect more seeds in your store."},
    {"name": "Checkers", "min": 2, "max": 2, "time": 20, "category": "Strategy", "complexity": "Low", "vibes": "Thinking, Competitive", "description": "Move pieces diagonally, capture opposing pieces, and reach the far side to become a king."},
    {"name": "Chess", "min": 2, "max": 2, "time": 30, "category": "Strategy", "complexity": "High", "vibes": "Thinking, Competitive", "description": "Use different moving pieces to checkmate the opponent's king."},
    {"name": "Ludo", "min": 2, "max": 4, "time": 30, "category": "Race", "complexity": "Low", "vibes": "Luck, Social", "description": "Roll dice to move all your tokens around the board and reach home first."},
    {"name": "Snakes and Ladders", "min": 2, "max": 4, "time": 20, "category": "Race", "complexity": "Low", "vibes": "Luck, Quick", "description": "Roll a die, climb ladders, slide down snakes, and reach the final square."},
    {"name": "Dominoes", "min": 2, "max": 4, "time": 20, "category": "Tile Game", "complexity": "Low", "vibes": "Thinking, Social", "description": "Match numbered ends of domino tiles and be the first to play all your tiles."},
    {"name": "Memory Match", "min": 1, "max": 6, "time": 10, "category": "Memory", "complexity": "Low", "vibes": "Thinking, Quick", "description": "Turn over cards to find matching pairs and remember where each card is located."},
    {"name": "Go Fish", "min": 2, "max": 6, "time": 15, "category": "Card Game", "complexity": "Low", "vibes": "Social, Quick", "description": "Ask other players for card ranks and collect matching sets."},
    {"name": "Old Maid", "min": 2, "max": 6, "time": 15, "category": "Card Game", "complexity": "Low", "vibes": "Luck, Funny", "description": "Draw and exchange cards to make pairs while avoiding the unpaired Old Maid card."},
    {"name": "Crazy Eights", "min": 2, "max": 7, "time": 15, "category": "Card Game", "complexity": "Low", "vibes": "Quick, Social", "description": "Match the top card by suit or rank and use eights to change the suit."},
    {"name": "War", "min": 2, "max": 2, "time": 10, "category": "Card Game", "complexity": "Low", "vibes": "Luck, Quick", "description": "Reveal cards simultaneously and let the higher card win each round."},
    {"name": "Spoons", "min": 3, "max": 8, "time": 15, "category": "Card Game", "complexity": "Low", "vibes": "Fast, Funny", "description": "Collect four cards of one rank and grab a spoon before the other players."},
    {"name": "President", "min": 4, "max": 8, "time": 20, "category": "Card Game", "complexity": "Low", "vibes": "Competitive, Social", "description": "Play card combinations to get rid of your hand and improve your rank in the next round."},
        # ============================================================
    # 100 ADDITIONAL BOARD GAMES
    # ============================================================

    {"name":"7 Wonders Duel", "min":2,"max":2,"time":30,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive",
     "description":"A two-player civilization-building card game. Players draft cards across three ages to develop science, military strength and infrastructure. Victory can come through military dominance, scientific progress or points."},

    {"name":"Agricola", "min":1,"max":4,"time":90,"category":"Strategy","complexity":"Hard","vibes":"Strategic, Competitive",
     "description":"Players manage a farming family, collecting resources, building rooms, ploughing fields and raising animals. They must feed their family while expanding their farm and scoring points."},

    {"name":"Alhambra", "min":2,"max":6,"time":60,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Family Friendly, Competitive",
     "description":"Players collect money cards and purchase different building tiles to construct their own Alhambra. Careful tile placement and managing several currencies are important for scoring."},

    {"name":"Anomia", "min":3,"max":6,"time":30,"category":"Party Game","complexity":"Easy","vibes":"Fun & Party, Quick & Casual, Social",
     "description":"Players reveal cards containing symbols and categories. When matching symbols appear, the players involved race to name something belonging to the opponent's category."},

    {"name":"Ark Nova", "min":1,"max":4,"time":150,"category":"Strategy","complexity":"Hard","vibes":"Strategic, Competitive",
     "description":"Players design and manage modern zoos by building enclosures, playing animal cards, supporting conservation projects and attracting visitors. They balance conservation and appeal to achieve victory."},

    {"name":"Bananagrams", "min":1,"max":8,"time":15,"category":"Word Game","complexity":"Easy","vibes":"Quick & Casual, Competitive, Family Friendly",
     "description":"Players race to arrange letter tiles into connected crossword-style word grids. Everyone plays simultaneously, rearranging their words as new tiles are drawn until one player uses all their letters."},

    {"name":"Battleship", "min":2,"max":2,"time":30,"category":"Strategy","complexity":"Easy","vibes":"Strategic, Competitive, Family Friendly",
     "description":"Two players secretly position ships on ocean grids and take turns calling coordinates to attack. The goal is to locate and sink all the opponent's ships before they sink yours."},

    {"name":"Betrayal at House on the Hill", "min":3,"max":6,"time":60,"category":"Adventure Game","complexity":"Medium","vibes":"Cooperative, Social Deduction, Strategic",
     "description":"Players explore a haunted mansion together, discovering rooms and collecting items. During the game a haunting begins, turning one player into a traitor in many scenarios with unique objectives."},

    {"name":"Blokus", "min":2,"max":4,"time":30,"category":"Abstract","complexity":"Easy","vibes":"Strategic, Competitive, Family Friendly",
     "description":"Players place coloured geometric pieces on a shared board. Each new piece must touch another piece of the same colour only at the corners. The aim is to place as many pieces as possible."},

    {"name":"Blood Rage", "min":2,"max":4,"time":90,"category":"Strategy","complexity":"Hard","vibes":"Strategic, Competitive",
     "description":"Players control Viking clans competing for glory during Ragnarok. They draft cards, recruit warriors, complete quests and battle over territories before the world ends."},

    {"name":"Camel Up", "min":3,"max":8,"time":30,"category":"Family Game","complexity":"Easy","vibes":"Fun & Party, Competitive, Family Friendly",
     "description":"Players bet on racing camels moving around a track. Camels can stack on top of one another and carry other camels forward. Players predict race outcomes to earn the most money."},

    {"name":"Captain Sonar", "min":2,"max":8,"time":45,"category":"Team Game","complexity":"Medium","vibes":"Cooperative, Strategic, Competitive",
     "description":"Two teams operate submarines in real time or turn-based mode. Each team has different roles such as captain, engineer and radio operator. They communicate to locate and destroy the opposing submarine."},

    {"name":"Cascadia", "min":1,"max":4,"time":45,"category":"Abstract","complexity":"Easy","vibes":"Strategic, Family Friendly, Quick & Casual",
     "description":"Players build habitats and arrange wildlife tokens in the Pacific Northwest. They score by creating suitable patterns for animals and connecting large habitat regions."},

    {"name":"Castles of Burgundy", "min":2,"max":4,"time":90,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive",
     "description":"Players develop estates in medieval Burgundy using dice to acquire buildings, animals, ships and mines. They plan tile placement and complete regions to earn victory points."},

    {"name":"Century: Spice Road", "min":2,"max":5,"time":45,"category":"Strategy","complexity":"Easy","vibes":"Strategic, Competitive, Quick & Casual",
     "description":"Players trade and upgrade coloured spice cubes using merchant cards. They use combinations of actions to collect valuable spices and fulfil point-scoring orders."},

    {"name":"Clank!", "min":2,"max":4,"time":60,"category":"Adventure Game","complexity":"Medium","vibes":"Strategic, Competitive, Fun & Party",
     "description":"Players explore a dragon's dungeon, collecting treasures and building a deck of cards. Making noise creates Clank cubes that increase the risk of dragon attacks while escaping with valuable loot."},

    {"name":"Clank! Catacombs", "min":2,"max":4,"time":90,"category":"Adventure Game","complexity":"Medium","vibes":"Strategic, Competitive",
     "description":"Players explore a changing underground dungeon by placing room tiles. They build their decks, fight monsters, collect treasures and try to escape before the dungeon becomes too dangerous."},

    {"name":"Cockroach Poker", "min":2,"max":6,"time":20,"category":"Card Game","complexity":"Easy","vibes":"Bluffing, Fun & Party, Social",
     "description":"Players pass cards face down while claiming they contain insects such as cockroaches or rats. The receiver must decide whether to believe the claim or challenge it. The goal is to avoid collecting too many matching cards."},

    {"name":"Concept", "min":2,"max":12,"time":40,"category":"Party Game","complexity":"Easy","vibes":"Fun & Party, Cooperative, Creative",
     "description":"Players communicate words or phrases using icons on a shared board. They place markers on symbols representing concepts such as colour, size, action and objects while others guess the answer."},

    {"name":"Cosmic Encounter", "min":3,"max":5,"time":90,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive, Social",
     "description":"Players control alien civilizations, each with a unique special power. They negotiate alliances and battle for colonies on other planets while using cards and abilities to change the outcome."},

    {"name":"Cryptid", "min":3,"max":5,"time":50,"category":"Deduction","complexity":"Medium","vibes":"Strategic, Competitive, Social",
     "description":"Players investigate a map to discover the hidden location of a mysterious creature. Each player has a clue about its habitat and must use deduction while preventing opponents from solving the puzzle first."},

    {"name":"Deception: Murder in Hong Kong", "min":4,"max":12,"time":20,"category":"Social Deduction","complexity":"Easy","vibes":"Social Deduction, Fun & Party, Competitive",
     "description":"Players investigate a murder while one player secretly acts as the murderer. The forensic scientist provides clues using evidence tiles, and investigators try to identify the killer and murder weapon."},

    {"name":"Dominion", "min":2,"max":4,"time":30,"category":"Card Game","complexity":"Medium","vibes":"Strategic, Competitive",
     "description":"Players build their own decks by purchasing treasure, action and victory cards. They improve their deck over several turns and try to collect the most victory points by the end."},

    {"name":"Downforce", "min":2,"max":6,"time":30,"category":"Racing Game","complexity":"Easy","vibes":"Competitive, Fun & Party, Quick & Casual",
     "description":"Players bid on racing cars, play cards to move vehicles and place bets on which cars will finish in the top positions. Winning requires both smart card play and successful betting."},

    {"name":"Everdell", "min":1,"max":4,"time":60,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Creative, Family Friendly",
     "description":"Players build a woodland city populated by forest creatures. They place workers to collect resources and play combinations of construction and character cards to create an efficient city."},

    {"name":"Five Tribes", "min":2,"max":4,"time":90,"category":"Strategy","complexity":"Hard","vibes":"Strategic, Competitive",
     "description":"Players move coloured meeples across a modular board using a mancala-style movement mechanism. They collect resources, control tribes, summon djinns and compete to gain the most points."},

    {"name":"Flamecraft", "min":1,"max":5,"time":60,"category":"Family Game","complexity":"Easy","vibes":"Family Friendly, Strategic, Creative",
     "description":"Players become Flamekeepers helping friendly dragons work in magical shops. They gather resources, enchant shops and attract dragons to earn reputation and rewards."},

    {"name":"Flamme Rouge", "min":2,"max":4,"time":45,"category":"Racing Game","complexity":"Easy","vibes":"Strategic, Competitive, Quick & Casual",
     "description":"Players control two bicycle racers, a Rouleur and a Sprinteur, using cards to move them along a race track. They must manage fatigue and position their riders to cross the finish line first."},

    {"name":"Forbidden Desert", "min":2,"max":5,"time":45,"category":"Cooperative","complexity":"Medium","vibes":"Cooperative, Strategic, Family Friendly",
     "description":"Players work together to survive in a shifting desert, collecting parts of a flying machine before a sandstorm overwhelms them. Each character has a special ability that helps the team."},

    {"name":"Galaxy Trucker", "min":2,"max":4,"time":60,"category":"Strategy","complexity":"Medium","vibes":"Fun & Party, Strategic, Competitive",
     "description":"Players quickly build spaceships from available tiles and send them on dangerous journeys. Their ships face meteorites, enemies and other hazards while transporting cargo and earning money."},

    {"name":"Ganz Schön Clever", "min":1,"max":4,"time":30,"category":"Dice Game","complexity":"Medium","vibes":"Strategic, Quick & Casual, Competitive",
     "description":"Players roll coloured dice and choose numbers to fill sections on a scoring sheet. Clever combinations trigger bonuses and extra turns, creating opportunities for high scores."},

    {"name":"Gloomhaven", "min":1,"max":4,"time":120,"category":"Adventure Game","complexity":"Hard","vibes":"Cooperative, Strategic",
     "description":"A campaign-based tactical fantasy adventure. Players control unique mercenaries, explore scenarios, fight monsters and make decisions that influence an evolving world."},

    {"name":"Hanamikoji", "min":2,"max":2,"time":20,"category":"Card Game","complexity":"Medium","vibes":"Strategic, Competitive, Quick & Casual",
     "description":"Two players compete to win the favour of seven geisha by collecting matching gift cards. Each player has limited actions for offering, discarding and selecting cards, making every decision important."},

    {"name":"Heat: Pedal to the Metal", "min":1,"max":6,"time":60,"category":"Racing Game","complexity":"Medium","vibes":"Strategic, Competitive, Fun & Party",
     "description":"Players race cars around tracks using a hand of cards to control speed. They manage heat in their engines, handle corners and improve their cars while trying to finish first."},

    {"name":"Hive", "min":2,"max":2,"time":20,"category":"Abstract","complexity":"Medium","vibes":"Strategic, Competitive, Quick & Casual",
     "description":"A two-player abstract strategy game played with insect tiles instead of a board. Players move different insects with unique abilities and try to surround the opponent's queen bee."},

    {"name":"Jaipur", "min":2,"max":2,"time":30,"category":"Card Game","complexity":"Easy","vibes":"Strategic, Competitive, Quick & Casual",
     "description":"Two merchants compete to trade goods such as spices, cloth and precious stones. Players collect and exchange cards, sell goods in sets and earn bonuses for valuable trades."},

    {"name":"Karuba", "min":2,"max":4,"time":40,"category":"Family Game","complexity":"Easy","vibes":"Strategic, Family Friendly",
     "description":"Players build paths through a jungle to guide explorers towards hidden temples. They place tiles to create routes while collecting valuable treasures along the way."},

    {"name":"King of Tokyo", "min":2,"max":6,"time":30,"category":"Dice Game","complexity":"Easy","vibes":"Fun & Party, Competitive, Quick & Casual",
     "description":"Players control giant monsters fighting to become the King of Tokyo. They roll dice to attack, heal, gain energy and score points while purchasing special power cards."},

    {"name":"King of New York", "min":2,"max":6,"time":40,"category":"Dice Game","complexity":"Medium","vibes":"Fun & Party, Competitive, Strategic",
     "description":"Players control monsters battling for control of New York City. Dice determine attacks, energy, destruction and healing, while players compete for victory points and dominance."},

    {"name":"Letter Jam", "min":2,"max":6,"time":45,"category":"Word Game","complexity":"Medium","vibes":"Cooperative, Creative, Social",
     "description":"Players hold hidden letter cards that only other players can see. They give word clues to help teammates identify their own letters and eventually reconstruct their secret words."},

    {"name":"Lost Cities", "min":2,"max":2,"time":30,"category":"Card Game","complexity":"Easy","vibes":"Strategic, Competitive, Quick & Casual",
     "description":"Two players lead expeditions by playing numbered cards in ascending order across different colours. They must decide when to invest in expeditions and manage the risk of losing points."},

    {"name":"Machi Koro", "min":2,"max":4,"time":30,"category":"Dice Game","complexity":"Easy","vibes":"Family Friendly, Strategic, Quick & Casual",
     "description":"Players build a city by purchasing establishments that generate income when dice are rolled. They compete to construct important landmarks before the other players."},

    {"name":"Magic Maze", "min":1,"max":8,"time":15,"category":"Cooperative","complexity":"Medium","vibes":"Cooperative, Fun & Party, Quick & Casual",
     "description":"Players work together to guide fantasy characters through a shopping mall to steal equipment and escape. Each player can perform only specific movement actions, and communication is restricted."},

    {"name":"Memoir '44", "min":2,"max":2,"time":60,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive",
     "description":"A two-player historical battle game using miniature units and scenario maps. Players issue command cards to move infantry, armour and artillery while trying to achieve battlefield objectives."},

    {"name":"MicroMacro: Crime City", "min":1,"max":4,"time":30,"category":"Deduction","complexity":"Easy","vibes":"Cooperative, Deduction, Family Friendly",
     "description":"Players investigate crime cases on a large illustrated city map. They follow characters across different locations and moments to reconstruct events and answer investigation questions."},

    {"name":"Modern Art", "min":3,"max":5,"time":45,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive, Social",
     "description":"Players act as art dealers buying and selling paintings by different artists. They use auctions to influence market values and earn money from artworks that become popular."},

    {"name":"Munchkin", "min":3,"max":6,"time":60,"category":"Card Game","complexity":"Easy","vibes":"Fun & Party, Competitive, Social",
     "description":"Players explore dungeons, fight monsters, collect treasure and equip powerful items. They can negotiate or interfere with opponents while racing to reach the required level."},

    {"name":"Onitama", "min":2,"max":2,"time":20,"category":"Abstract","complexity":"Easy","vibes":"Strategic, Competitive, Quick & Casual",
     "description":"A two-player martial arts strategy game. Players move students and a master using shared movement cards. They win by capturing the opponent's master or reaching the opponent's temple."},

    {"name":"Patchwork", "min":2,"max":2,"time":30,"category":"Abstract","complexity":"Easy","vibes":"Strategic, Competitive, Quick & Casual",
     "description":"Two players select fabric pieces of different shapes and sew them onto personal quilt boards. They manage buttons as currency and time as a resource while trying to fill their boards efficiently."},

    {"name":"Photosynthesis", "min":2,"max":4,"time":60,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive, Family Friendly",
     "description":"Players grow trees in a shared forest and collect sunlight as the sun moves around the board. Trees can shade other trees, and mature trees are harvested for points."},

    {"name":"Point Salad", "min":2,"max":6,"time":30,"category":"Card Game","complexity":"Easy","vibes":"Strategic, Family Friendly, Quick & Casual",
     "description":"Players draft vegetable cards and scoring cards to create combinations that earn points. Different scoring conditions reward different vegetables, encouraging flexible strategies."},

    {"name":"Qwirkle", "min":2,"max":4,"time":45,"category":"Abstract","complexity":"Easy","vibes":"Strategic, Family Friendly, Competitive",
     "description":"Players place coloured tiles with different shapes into rows and columns. Each line must contain either matching colours or matching shapes without duplicates, and completing six-tile lines earns bonuses."},

    {"name":"Quacks of Quedlinburg", "min":2,"max":4,"time":45,"category":"Bag Building","complexity":"Easy","vibes":"Fun & Party, Strategic, Competitive",
     "description":"Players draw ingredient tokens from personal bags to brew potions in their cauldrons. They push their luck for better rewards but risk an explosion if too many dangerous ingredients are drawn."},

    {"name":"Ra", "min":2,"max":5,"time":45,"category":"Auction Game","complexity":"Medium","vibes":"Strategic, Competitive",
     "description":"Players participate in auctions to collect sets of tiles representing civilizations, monuments and disasters in ancient Egypt. They manage limited bidding tokens and try to score the most points."},

    {"name":"Railroad Ink", "min":1,"max":6,"time":30,"category":"Roll and Write","complexity":"Easy","vibes":"Strategic, Quick & Casual, Family Friendly",
     "description":"Players draw road and railway routes on personal boards using dice results. They try to connect exits, build networks and avoid unfinished routes while completing objectives."},

    {"name":"Red7", "min":2,"max":4,"time":30,"category":"Card Game","complexity":"Medium","vibes":"Strategic, Competitive, Quick & Casual",
     "description":"Players compete under changing rules determined by coloured cards. The active player must be winning the current rule at the end of their turn or they are eliminated."},

    {"name":"Res Arcana", "min":2,"max":4,"time":60,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive",
     "description":"Players use magical artifacts, essences and powerful combinations to claim places of power and monuments. Efficient resource management and card combinations are central to winning."},

    {"name":"Rummikub", "min":2,"max":4,"time":45,"category":"Tile Game","complexity":"Easy","vibes":"Strategic, Family Friendly, Competitive",
     "description":"Players arrange numbered tiles into sets and runs on the table. They can rearrange existing combinations to play more tiles and aim to empty their racks first."},

    {"name":"Santorini", "min":2,"max":4,"time":20,"category":"Abstract","complexity":"Easy","vibes":"Strategic, Competitive, Quick & Casual",
     "description":"Players move workers around a three-dimensional building grid and construct towers. The objective is to move a worker onto the third level of a building while using special god powers."},

    {"name":"Scythe", "min":1,"max":5,"time":115,"category":"Strategy","complexity":"Hard","vibes":"Strategic, Competitive",
     "description":"Players lead factions in an alternate-history 1920s setting. They explore, gather resources, construct buildings, deploy mechs and expand their influence across a shared map."},

    {"name":"Sea Salt & Paper", "min":2,"max":4,"time":30,"category":"Card Game","complexity":"Easy","vibes":"Strategic, Quick & Casual, Competitive",
     "description":"Players collect origami-themed cards to create combinations and score points. They decide whether to end a round immediately or give opponents another chance to improve their scores."},

    {"name":"Sequence", "min":2,"max":12,"time":30,"category":"Strategy","complexity":"Easy","vibes":"Competitive, Family Friendly, Social",
     "description":"Players use playing cards to place chips on matching spaces on a board. They aim to create rows of five connected chips while blocking opponents from completing their sequences."},

    {"name":"Sheriff of Nottingham", "min":3,"max":5,"time":60,"category":"Bluffing","complexity":"Medium","vibes":"Bluffing, Social Deduction, Fun & Party",
     "description":"Players act as merchants bringing goods into a city while one player plays the sheriff. Merchants may declare honest goods or smuggle contraband, and the sheriff decides whom to inspect."},

    {"name":"Small World", "min":2,"max":5,"time":80,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive, Family Friendly",
     "description":"Players control fantasy races with special powers to conquer territories on a crowded map. As their civilizations decline, they choose new races and continue competing for territory and points."},

    {"name":"Sagrada", "min":1,"max":4,"time":45,"category":"Abstract","complexity":"Medium","vibes":"Strategic, Creative, Family Friendly",
     "description":"Players construct colourful stained-glass windows using dice. They follow placement restrictions based on colour and number while trying to complete public and private scoring objectives."},

    {"name":"Star Realms", "min":2,"max":2,"time":20,"category":"Deck Building","complexity":"Easy","vibes":"Strategic, Competitive, Quick & Casual",
     "description":"Two players build space-faring decks by purchasing ships and bases from a shared trade row. They use combat abilities and faction combinations to reduce the opponent's authority to zero."},

    {"name":"Stone Age", "min":2,"max":4,"time":60,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive, Family Friendly",
     "description":"Players manage prehistoric tribes by assigning workers to collect food, wood, stone and gold. They build huts, develop tools and gather resources to earn points."},

    {"name":"Suburbia", "min":1,"max":4,"time":90,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive",
     "description":"Players develop their own towns by purchasing and placing residential, commercial, industrial and civic tiles. Tile interactions affect income, reputation and population."},

    {"name":"Takenoko", "min":2,"max":4,"time":45,"category":"Family Game","complexity":"Easy","vibes":"Family Friendly, Strategic, Creative",
     "description":"Players cultivate a bamboo garden for a hungry panda and a gardener. They place land tiles, irrigate plots and complete objectives involving bamboo growth and panda feeding."},

    {"name":"Targi", "min":2,"max":2,"time":60,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive",
     "description":"Two players compete as desert traders by placing tribe markers around a grid of cards. They collect goods, acquire tribe cards and build valuable combinations."},

    {"name":"The Mind", "min":2,"max":4,"time":20,"category":"Card Game","complexity":"Easy","vibes":"Cooperative, Quick & Casual, Social",
     "description":"Players work together to play numbered cards in ascending order without communicating. They must sense when to play their cards and complete increasingly difficult levels."},

    {"name":"The Quest for El Dorado", "min":2,"max":4,"time":60,"category":"Racing Game","complexity":"Medium","vibes":"Strategic, Competitive, Family Friendly",
     "description":"Players build decks of explorer cards to move through a changing jungle route. They purchase stronger cards and manage obstacles while racing to reach the legendary city of El Dorado."},

    {"name":"The Search for Planet X", "min":1,"max":4,"time":60,"category":"Deduction","complexity":"Medium","vibes":"Strategic, Deduction, Competitive",
     "description":"Players act as astronomers searching for a hidden planet using logical deduction and scanning actions. They gather information about objects in different sectors and submit theories."},

    {"name":"Tichu", "min":4,"max":4,"time":60,"category":"Card Game","complexity":"Hard","vibes":"Strategic, Competitive, Social",
     "description":"A partnership card game where teammates try to empty their hands using combinations such as pairs, sequences and bombs. Players make declarations and coordinate to score points."},

    {"name":"Tokaido", "min":2,"max":5,"time":45,"category":"Family Game","complexity":"Easy","vibes":"Family Friendly, Strategic, Relaxed",
     "description":"Players travel along the famous Japanese East Sea Road, visiting villages, temples, farms and scenic locations. They collect experiences and souvenirs to score points during the journey."},

    {"name":"Trails of Tucana", "min":1,"max":8,"time":15,"category":"Roll and Write","complexity":"Easy","vibes":"Quick & Casual, Strategic, Family Friendly",
     "description":"Players draw paths between locations on island maps as terrain cards are revealed. They connect villages, landmarks and ports to complete routes and score points."},

    {"name":"Tsuro", "min":2,"max":8,"time":20,"category":"Abstract","complexity":"Easy","vibes":"Family Friendly, Quick & Casual, Competitive",
     "description":"Players place path tiles to extend routes for their stones on a shared board. They try to keep their stones on the board while forcing opponents to move off the edges."},

    {"name":"Tzolk'in: The Mayan Calendar", "min":2,"max":4,"time":90,"category":"Strategy","complexity":"Hard","vibes":"Strategic, Competitive",
     "description":"Players place workers on rotating gears representing different Mayan locations. Workers become more powerful as the gears turn, allowing players to gather resources, construct buildings and advance technology."},

    {"name":"Undaunted: Normandy", "min":2,"max":2,"time":45,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive",
     "description":"Two players command opposing forces during World War II scenarios. They use deck-building mechanics to move units, control objectives and engage in tactical combat."},

    {"name":"Unlock!", "min":1,"max":6,"time":60,"category":"Puzzle Game","complexity":"Easy","vibes":"Cooperative, Deduction, Creative",
     "description":"Players work together to solve escape-room-style puzzles using cards, clues and a companion app. They explore scenarios, combine objects and solve challenges before time runs out."},

    {"name":"Villainous", "min":2,"max":6,"time":60,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive, Creative",
     "description":"Each player takes control of a famous fictional villain with a unique objective, deck and game board. Players use abilities and interfere with opponents while pursuing their own victory condition."},

    {"name":"Welcome To...", "min":1,"max":100,"time":25,"category":"Roll and Write","complexity":"Easy","vibes":"Strategic, Quick & Casual, Family Friendly",
     "description":"Players act as architects designing a suburban neighbourhood. They assign house numbers, build parks and pools, and complete public objectives using shared card combinations."},

    {"name":"Wingspan", "min":1,"max":5,"time":70,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Family Friendly, Relaxed",
     "description":"Players attract birds to wildlife habitats by playing bird cards. They collect food, lay eggs and activate combinations of bird abilities to build an efficient nature reserve."},

    {"name":"Wooden Sudoku", "min":1,"max":1,"time":30,"category":"Puzzle Game","complexity":"Medium","vibes":"Strategic, Relaxed, Quick & Casual",
     "description":"A number-placement puzzle in which players fill a nine-by-nine grid so that every row, column and three-by-three box contains each digit from one to nine exactly once."},

    {"name":"YINSH", "min":2,"max":2,"time":30,"category":"Abstract","complexity":"Hard","vibes":"Strategic, Competitive",
     "description":"A two-player abstract strategy game played with rings and markers. Players move rings, flip markers and try to create rows of five matching markers to remove their rings and win."},

    {"name":"Zendo", "min":3,"max":6,"time":30,"category":"Deduction","complexity":"Medium","vibes":"Creative, Deduction, Social",
     "description":"Players construct structures using coloured blocks while trying to discover a secret rule. One player knows the rule and marks structures as following or not following it."},

    {"name":"Zombicide", "min":1,"max":6,"time":60,"category":"Cooperative","complexity":"Medium","vibes":"Cooperative, Strategic, Fun & Party",
     "description":"Players work together as survivors in a zombie-filled world. They explore locations, collect equipment, complete mission objectives and fight increasingly dangerous groups of zombies."},

    {"name":"Acquire", "min":2,"max":6,"time":90,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive",
     "description":"Players invest in hotel chains by placing tiles on a board and merging companies. They earn money through stock ownership and try to make profitable investments as businesses expand."},

    {"name":"Can't Stop", "min":2,"max":4,"time":30,"category":"Dice Game","complexity":"Easy","vibes":"Quick & Casual, Competitive, Fun & Party",
     "description":"Players roll four dice and combine them into pairs to advance on numbered columns. They push their luck by continuing to roll or stop to secure progress before losing their turn."},

    {"name":"For Sale", "min":3,"max":6,"time":30,"category":"Auction Game","complexity":"Easy","vibes":"Strategic, Competitive, Quick & Casual",
     "description":"Players first bid on properties using money, then sell those properties for cheques. The aim is to buy valuable properties at good prices and sell them for maximum profit."},

    {"name":"High Society", "min":3,"max":5,"time":30,"category":"Auction Game","complexity":"Easy","vibes":"Strategic, Competitive, Quick & Casual",
     "description":"Players bid on luxury items using limited money cards. They try to collect valuable possessions while avoiding penalty cards and ensuring they do not become the poorest player."},

    {"name":"Inis", "min":2,"max":4,"time":90,"category":"Strategy","complexity":"Hard","vibes":"Strategic, Competitive",
     "description":"Players compete to become king of the Celtic lands through area control, card drafting and negotiation. They can pursue victory through territory, clan presence or sacred sites."},

    {"name":"Isle of Skye", "min":2,"max":5,"time":60,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive",
     "description":"Players build territories by selecting landscape tiles and setting prices for opponents. They expand their kingdoms and score points according to changing objectives."},

    {"name":"Just Desserts", "min":2,"max":5,"time":20,"category":"Card Game","complexity":"Easy","vibes":"Fun & Party, Quick & Casual, Family Friendly",
     "description":"Players serve desserts to customers based on their preferences. They collect ingredient cards and match them to customers to earn tips and satisfy orders."},

    {"name":"Karuba: The Card Game", "min":2,"max":6,"time":15,"category":"Card Game","complexity":"Easy","vibes":"Family Friendly, Quick & Casual, Strategic",
     "description":"Players use cards to create paths through a jungle and guide adventurers towards treasures. They plan routes and collect points while managing the available cards."},

    {"name":"No Thanks!", "min":3,"max":7,"time":20,"category":"Card Game","complexity":"Easy","vibes":"Quick & Casual, Competitive, Fun & Party",
     "description":"Players decide whether to take a numbered card or pay a chip to pass it to the next player. The goal is to collect low-scoring sequences while avoiding expensive cards."},

    {"name":"Ohanami", "min":2,"max":4,"time":20,"category":"Card Game","complexity":"Easy","vibes":"Strategic, Relaxed, Quick & Casual",
     "description":"Players draft numbered cards to build ascending gardens across several rounds. Different card colours score differently, and careful drafting helps create valuable sequences."},

    {"name":"PARKS", "min":1,"max":5,"time":50,"category":"Family Game","complexity":"Medium","vibes":"Family Friendly, Strategic, Relaxed",
     "description":"Players hike through national parks, collecting resources, memories and photographs. They visit parks, purchase equipment and complete goals to score points."},

    {"name":"Pax Pamir: Second Edition", "min":1,"max":5,"time":90,"category":"Strategy","complexity":"Hard","vibes":"Strategic, Competitive",
     "description":"Players become nineteenth-century Afghan leaders navigating shifting alliances among competing empires. They build influence, recruit cards and adapt to changing political control."},

    {"name":"Project L", "min":1,"max":4,"time":30,"category":"Abstract","complexity":"Easy","vibes":"Strategic, Quick & Casual, Family Friendly",
     "description":"Players use geometric pieces to complete increasingly complex puzzles. Completing puzzles earns new pieces and rewards, allowing players to build a more efficient collection."},

    {"name":"Regicide", "min":1,"max":4,"time":20,"category":"Card Game","complexity":"Medium","vibes":"Cooperative, Strategic, Quick & Casual",
     "description":"Players cooperate using a standard deck-inspired system to defeat a series of powerful royal enemies. They combine suits and card effects while managing limited health and resources."},

    {"name":"Scout", "min":2,"max":5,"time":20,"category":"Card Game","complexity":"Easy","vibes":"Strategic, Competitive, Quick & Casual",
     "description":"Players build and beat card combinations while being restricted from rearranging their hands. They can scout cards from opponents and play stronger combinations to earn points."},

    {"name":"Skyrise", "min":2,"max":4,"time":45,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive",
     "description":"Players bid for building locations in a fantastical city and construct structures across different districts. They use influence and clever bidding to fulfil objectives and score points."},

    {"name":"The Fox in the Forest", "min":2,"max":2,"time":30,"category":"Card Game","complexity":"Medium","vibes":"Strategic, Competitive, Quick & Casual",
     "description":"A two-player trick-taking card game with special character abilities. Players try to win tricks without winning too many, balancing careful card play and scoring opportunities."},

    {"name":"The Game", "min":1,"max":5,"time":20,"category":"Card Game","complexity":"Easy","vibes":"Cooperative, Quick & Casual, Strategic",
     "description":"Players cooperate to place numbered cards onto ascending and descending piles. They must coordinate limited communication and manage their hands to play as many cards as possible."},

    {"name":"The Isle of Cats", "min":1,"max":4,"time":90,"category":"Puzzle Game","complexity":"Medium","vibes":"Strategic, Family Friendly, Creative",
     "description":"Players rescue cats from an island and arrange them on their boats using polyomino-shaped cat tiles. They complete family patterns and objectives while managing limited space."},

    {"name":"The Resistance", "min":5,"max":10,"time":30,"category":"Social Deduction","complexity":"Easy","vibes":"Social Deduction, Fun & Party, Competitive",
     "description":"Players secretly belong to either the resistance or the spies. Teams are selected for missions, and spies secretly sabotage missions while resistance members try to identify them."},

    {"name":"The Taverns of Tiefenthal", "min":2,"max":4,"time":60,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive",
     "description":"Players manage taverns by attracting guests, hiring staff and improving facilities. They use dice and deck-building mechanics to generate income and develop their establishments."},

    {"name":"Trekking Through History", "min":2,"max":4,"time":30,"category":"Family Game","complexity":"Easy","vibes":"Family Friendly, Strategic, Educational",
     "description":"Players travel through historical events by selecting timeline cards. They manage time tokens, collect experiences and build journeys that score points."},

    {"name":"Unmatched", "min":2,"max":4,"time":30,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive, Quick & Casual",
     "description":"Players control unique heroes with individual decks and abilities on a battlefield. They move, attack and defend using tactical card combinations to defeat opponents."},

    {"name":"Verdant", "min":1,"max":5,"time":45,"category":"Puzzle Game","complexity":"Medium","vibes":"Strategic, Relaxed, Creative",
     "description":"Players arrange houseplants and rooms in a home layout. They manage light conditions, plant needs and furniture placement to create an attractive and thriving indoor garden."},

    {"name":"Wyrmspan", "min":1,"max":5,"time":90,"category":"Strategy","complexity":"Medium","vibes":"Strategic, Competitive, Creative",
     "description":"Players develop dragon sanctuaries by excavating caves and attracting dragons. They manage resources and activate dragon abilities to build powerful combinations and score points."}
]

assert len(GAMES) > 0, "Game catalogue is empty!"

game_names = [game["name"] for game in GAMES]

duplicates = [
    name for name in set(game_names)
    if game_names.count(name) > 1
]

if duplicates:
    print("Duplicate games found:", duplicates)
else:
    print("No duplicate games found!")

print("Total entries:", len(GAMES))
print("Unique games:", len(set(game_names)))


@st.cache_resource(show_spinner="Loading the embedding model and building the 55-game search database...")
def load_search_system():
    embedding_model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2", device="cpu")
    db_path = Path("game_chroma_db")
    db_path.mkdir(exist_ok=True)
    db_client = chromadb.PersistentClient(path=str(db_path))
    game_collection = db_client.get_or_create_collection(name="board_games")
    if game_collection.count() != len(GAMES):
        ids, docs, metas = [], [], []
        for i, game in enumerate(GAMES, start=1):
            ids.append(f"game-{i:03d}")
            docs.append(
                f"{game['name']}. {game['description']} Category: {game['category']}. "
                f"Complexity: {game['complexity']}. Styles: {game['vibes']}. "
                f"Players: {game['min']} to {game['max']}. Typical playing time: {game['time']} minutes."
            )
            metas.append({
                "game_name": game["name"], "players_min": game["min"], "players_max": game["max"],
                "playing_time": game["time"], "game_type": game["category"],
                "complexity": game["complexity"], "vibes": game["vibes"]
            })
        vectors = embedding_model.encode(docs, batch_size=16, show_progress_bar=False).tolist()
        game_collection.upsert(ids=ids, documents=docs, metadatas=metas, embeddings=vectors)
    return embedding_model, game_collection

model, collection = load_search_system()
st.success(f"MeepleMind database ready: {collection.count()} games")

def retrieve_game_context(user_query, number_of_results=8):
    count = collection.count()
    if count == 0:
        return "NO_GAME_DATA: The game catalogue could not be initialized."

    query_embedding = model.encode(user_query).tolist()
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(number_of_results, count),
        include=["documents", "metadatas", "distances"],
    )
    chunks = []
    for i, document in enumerate(results["documents"][0]):
        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]
        chunks.append(
            f"GAME {i+1}\n"
            f"Game Name: {metadata.get('game_name', 'Unknown')}\n"
            f"Player Range: {metadata.get('players_min', '?')} to {metadata.get('players_max', '?')}\n"
            f"Playing Time: {metadata.get('playing_time', '?')} minutes\n"
            f"Game Type: {metadata.get('game_type', 'Unknown')}\n"
            f"Complexity: {metadata.get('complexity', 'Unknown')}\n"
            f"Styles: {metadata.get('vibes', 'Unknown')}\n"
            f"Game Information: {document}\nRetrieval Distance: {distance:.4f}"
        )
    return "\n\n------------------------------\n\n".join(chunks)

# ============================================================
# 3. FEATURE ONE - IDENTIFY A GAME
# ============================================================

def identify_game(user_description):
    if not user_description or not user_description.strip():
        return "⚠️ Please describe the game you remember."

    context = retrieve_game_context(user_description, number_of_results=7)
    prompt = f"""
You are MeepleMind, an intelligent board game identification assistant.
Identify the most likely board/card game using ONLY the retrieved catalogue.

USER DESCRIPTION:
{user_description}

RETRIEVED GAME DATABASE:
{context}

Rules:
- Choose the best supported match and explain the matching clues.
- Give a beginner-friendly explanation of how it works.
- Include player count and typical playing time from the context.
- Mention other plausible retrieved matches only when useful.
- Do not invent game names, rules, player counts or durations.
- If none fits, say the catalogue does not contain a confident match.

Format:
## 🎯 Most Likely Game
## 🧩 Why This Matches
## 🎮 How the Game Works
## 👥 Players and Playing Time
## 🔍 Other Possible Matches
"""
    response = generate_gemini_response(prompt)
    return response.text or "I couldn't generate a result. Please try describing another clue."

# ============================================================
# 4. FEATURE TWO - FILTER AND RECOMMEND GAMES
# ============================================================

def recommend_by_preferences(players, game_type, game_vibes, max_time):
    players = int(players)
    max_time = int(max_time)
    selected_vibes = set(game_vibes or [])

    # Deterministic eligibility filtering prevents RAG from recommending games
    # that cannot support the selected group size or exceed the time limit.
    all_records = collection.get(include=["documents", "metadatas"])
    eligible = []
    for document, metadata in zip(all_records["documents"], all_records["metadatas"]):
        if not (metadata["players_min"] <= players <= metadata["players_max"]):
            continue
        if metadata["playing_time"] > max_time:
            continue
        if game_type != "Any" and metadata["game_type"] != game_type:
            # Related category labels are allowed only for broad matches.
            related = {
                "Family Game": {"Family Game", "Party Game", "Card Game", "Abstract"},
                "Party Game": {"Party Game", "Word Game", "Social Deduction"},
                "Strategy": {"Strategy", "Abstract", "Card Game"},
                "Card Game": {"Card Game"},
                "Cooperative": {"Cooperative"},
                "Abstract": {"Abstract"},
                "Word Game": {"Word Game"},
                "Social Deduction": {"Social Deduction"},
                "Traditional Indian Game": {"Traditional Indian Game"},
            }
            if metadata["game_type"] not in related.get(game_type, {game_type}):
                continue
        game_vibe_set = set(metadata.get("vibes", "").split(", "))
        if selected_vibes and not selected_vibes.intersection(game_vibe_set):
            continue
        eligible.append((metadata, document))

    if not eligible:
        return (
            "## 😕 No exact matches found\n"
            "No game in the current 55-game catalogue meets every selected "
            "player-count, category, style and time requirement. Try increasing "
            "the time limit, choosing Any category, or removing one style."
        )

    # Use semantic similarity to rank the eligible games, not just keyword order.
    query = (
        f"Board games for {players} players, category {game_type}, "
        f"styles {', '.join(sorted(selected_vibes)) or 'any'}, "
        f"maximum {max_time} minutes."
    )
    eligible_docs = [doc for _, doc in eligible]
    query_vector = model.encode(query).tolist()
    doc_vectors = model.encode(eligible_docs, batch_size=16).tolist()
    import numpy as np
    q = np.asarray(query_vector, dtype=float)
    ranked = []
    for (metadata, document), vector in zip(eligible, doc_vectors):
        v = np.asarray(vector, dtype=float)
        denom = float(np.linalg.norm(q) * np.linalg.norm(v))
        similarity = float(np.dot(q, v) / denom) if denom else 0.0
        ranked.append((similarity, metadata, document))
    ranked.sort(key=lambda item: item[0], reverse=True)
    chosen = ranked[:10]

    context = "\n\n".join(
        f"Game: {m['game_name']}\nPlayers: {m['players_min']}-{m['players_max']}\n"
        f"Time: {m['playing_time']} minutes\nCategory: {m['game_type']}\n"
        f"Complexity: {m['complexity']}\nStyles: {m['vibes']}\n"
        f"Description: {doc}\nSemantic relevance: {score:.3f}"
        for score, m, doc in chosen
    )

    prompt = f"""
You are MeepleMind, a board-game recommendation assistant.
User preferences: {query}

These games have ALREADY passed the player-count, time and selected-category/style filters.
Recommend up to five from this candidate list only:
{context}

Explain why each is suitable. Use only the supplied player ranges, durations,
complexity and descriptions. Do not add games outside this list or invent facts.
If fewer than five candidates exist, recommend only those available.
Finish by naming the best starting choice and why.
"""
    response = generate_gemini_response(prompt)
    return response.text or "I couldn't generate recommendations. Please try again."



# ============================================================
# 5. STREAMLIT USER INTERFACE - MEEPLEMIND DESIGN
# ============================================================

# Custom styling inspired by the original Gradio interface.
st.markdown("""
<style>
    .stApp {
        background: #F7F3EA;
        color: #203A30;
    }
    .main .block-container {
        max-width: 1250px;
        padding-top: 2rem;
        padding-bottom: 2rem;
    }
    h1, h2, h3, p, label, .stMarkdown, [data-testid="stCaptionContainer"] {
        color: #203A30;
    }
    #hero {
        background: linear-gradient(120deg, #142D25, #285744);
        border-radius: 24px;
        padding: 34px 38px;
        color: #FFF9EE;
        margin-bottom: 25px;
        box-shadow: 0 10px 28px rgba(20, 45, 37, 0.12);
    }
    #hero h1, #hero h2, #hero p, #hero small, #hero span {
        color: #FFF9EE !important;
    }
    #hero h1 {
        font-size: clamp(2rem, 4vw, 2.8rem);
        font-weight: 850;
        line-height: 1.2;
        margin: 0 0 12px 0;
    }
    #hero h2 {
        font-size: 1.45rem;
        margin: 0;
        letter-spacing: 1px;
    }
    #hero p {
        color: #E4EDE4 !important;
        font-size: 1.08rem;
        line-height: 1.7;
        margin-bottom: 0;
        max-width: 760px;
    }
    #hero small {
        color: #F1C18B !important;
        letter-spacing: 3px;
        font-size: 0.75rem;
    }
    .brand-row {
        display: flex;
        align-items: center;
        gap: 16px;
        margin-bottom: 24px;
    }
    .logo {
        width: 66px;
        height: 66px;
        border-radius: 19px;
        background: #F0A45A;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 40px;
        flex-shrink: 0;
    }
    .hero-content {
        display: flex;
        justify-content: space-between;
        align-items: center;
        gap: 24px;
    }
    .dice-scene {
        width: 125px;
        height: 125px;
        perspective: 600px;
        flex-shrink: 0;
        margin-right: 18px;
    }
    .dice {
        width: 66px;
        height: 66px;
        position: relative;
        transform-style: preserve-3d;
        animation: roll 7s infinite linear;
        margin: 25px;
    }
    .face {
        position: absolute;
        width: 66px;
        height: 66px;
        background: #FFF8E9;
        border: 3px solid #EBA04E;
        border-radius: 12px;
        color: #234C3D !important;
        font-size: 32px;
        font-weight: bold;
        display: flex;
        align-items: center;
        justify-content: center;
        backface-visibility: visible;
    }
    .front  { transform: translateZ(33px); }
    .back   { transform: rotateY(180deg) translateZ(33px); }
    .right  { transform: rotateY(90deg) translateZ(33px); }
    .left   { transform: rotateY(-90deg) translateZ(33px); }
    .top    { transform: rotateX(90deg) translateZ(33px); }
    .bottom { transform: rotateX(-90deg) translateZ(33px); }
    @keyframes roll {
        0% { transform: rotateX(0deg) rotateY(0deg); }
        100% { transform: rotateX(360deg) rotateY(720deg); }
    }
    .choice-heading {
        text-align: center;
        padding: 14px 8px 25px;
    }
    .choice-heading h1 {
        color: #173F30 !important;
        font-size: clamp(1.65rem, 3vw, 2.25rem);
        font-weight: 850;
        margin-bottom: 8px;
    }
    .choice-heading p {
        color: #52665B !important;
        font-size: 1.05rem;
    }
    .section-intro {
        padding: 8px 2px 16px;
    }
    .section-intro h2 {
        color: #194531 !important;
        font-size: 1.8rem;
        font-weight: 850;
        margin-bottom: 8px;
    }
    .section-intro p {
        color: #52665B !important;
        font-size: 1.03rem;
        line-height: 1.75;
    }
    .section-heading {
        color: #214A37 !important;
        font-size: 1.35rem;
        font-weight: 800;
        margin: 18px 0 10px;
    }
    /* Large two-tab navigation */
    div[data-testid="stTabs"] button[role="tab"] {
        background: #E8EDE5;
        border: 1px solid #D8E1D5;
        border-radius: 13px 13px 0 0;
        padding: 16px 22px;
        min-height: 58px;
        color: #294B3B;
        font-size: 1.02rem;
        font-weight: 800;
    }
    div[data-testid="stTabs"] button[role="tab"][aria-selected="true"] {
        background: #285744;
        color: #FFFFFF;
        border-color: #285744;
    }
    div[data-testid="stTabs"] button[role="tab"] p {
        color: inherit !important;
        font-weight: 800;
    }
    div[data-testid="stTabs"] [data-baseweb="tab-highlight"] {
        background: #E9A45E;
    }
    /* Inputs */
    .stTextArea textarea, .stTextInput input, .stSelectbox div[data-baseweb="select"] > div {
        background: #FFFFFF !important;
        color: #203A30 !important;
        border: 1px solid #C9D5C9 !important;
        border-radius: 10px !important;
    }
    .stTextArea textarea::placeholder, .stTextInput input::placeholder {
        color: #718176 !important;
        opacity: 1;
    }
    .stSlider [data-baseweb="slider"] div[role="slider"] {
        background: #285744;
    }
    .stCheckbox label, .stMultiSelect label, .stSelectbox label,
    .stSlider label, .stTextArea label {
        color: #203A30 !important;
        font-weight: 750 !important;
    }
    /* Primary action buttons */
    .stButton > button[kind="primary"] {
        background: #285744 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 14px !important;
        min-height: 58px;
        padding: 10px 22px;
        font-size: 1.05rem;
        font-weight: 850;
        width: 100%;
        transition: 0.2s ease;
    }
    .stButton > button[kind="primary"] p {
        color: #FFFFFF !important;
        font-weight: 850;
    }
    .stButton > button[kind="primary"]:hover {
        background: #E9A45E !important;
        color: #183A2D !important;
        transform: translateY(-2px);
        border: none !important;
    }
    .stButton > button[kind="primary"]:hover p {
        color: #183A2D !important;
    }
    .result-panel {
        background: #FFFFFF;
        border: 1px solid #DCE4D9;
        border-radius: 17px;
        padding: 20px 23px;
        margin-top: 18px;
    }
    .result-panel h2, .result-panel h3 {
        color: #1C543B !important;
    }
    .footer {
        text-align: center;
        padding: 25px 10px 8px;
        margin-top: 30px;
        border-top: 2px solid #DCE4D9;
        color: #52665B;
    }
    .footer h3 {
        color: #285744 !important;
        font-size: 1.45rem;
        margin-bottom: 4px;
    }
    @media (max-width: 700px) {
        #hero { padding: 24px; }
        .dice-scene { display: none; }
        div[data-testid="stTabs"] button[role="tab"] {
            padding: 12px 8px;
            font-size: 0.86rem;
        }
    }
</style>
""", unsafe_allow_html=True)

# ---------------- HERO ----------------
st.markdown("""
<div id="hero">
    <div class="brand-row">
        <div class="logo">🎲</div>
        <div>
            <h2>MEEPLEMIND</h2>
            <small>DISCOVER • IDENTIFY • PLAY</small>
        </div>
    </div>
    <div class="hero-content">
        <div>
            <h1>Every game has a story.</h1>
            <p>Remember a game but forgot its name? Or searching for your next favourite? Let AI help you discover it.</p>
        </div>
        <div class="dice-scene">
            <div class="dice">
                <div class="face front">⚄</div>
                <div class="face back">⚅</div>
                <div class="face right">⚂</div>
                <div class="face left">⚃</div>
                <div class="face top">⚀</div>
                <div class="face bottom">⚁</div>
            </div>
        </div>
    </div>
</div>
<div class="choice-heading">
    <h1>🎯 What would you like to do today?</h1>
    <p>Choose one of the two experiences below. Your next gaming adventure starts here!</p>
</div>
""", unsafe_allow_html=True)

# ---------------- TWO MAIN EXPERIENCES ----------------
identify_tab, recommend_tab = st.tabs(["🔎  Identify a Game", "✨  Discover Games"])

with identify_tab:
    st.markdown("""
    <div class="section-intro">
        <h2>🧩 I Remember the Game, But Not Its Name!</h2>
        <p>Describe anything you remember: rules, cards, actions, board layout, characters or mechanics. Even an incomplete description is fine.</p>
    </div>
    """, unsafe_allow_html=True)

    description = st.text_area(
        "💭 Describe the game you remember",
        height=145,
        placeholder=(
            "Example: I remember a card game where players can reverse direction, "
            "skip turns and make other players draw extra cards..."
        ),
        key="game_description"
    )

    st.markdown('<div class="section-heading">💡 Need some inspiration?</div>', unsafe_allow_html=True)
    examples = [
        "A card game where players reverse direction and skip turns",
        "A game where players work together to stop diseases",
        "A game where players stack wooden blocks without making the tower fall",
        "A game where players secretly identify a traitor",
        "A board game where players roll dice and move tokens",
    ]
    def load_example(example_text):
        # Button callbacks run before the next script execution, so the
        # text-area value can safely be updated before its widget is created.
        st.session_state.game_description = example_text

    example_cols = st.columns(2)
    for index, example in enumerate(examples):
        with example_cols[index % 2]:
            st.button(
                f"💬 {example}",
                key=f"example_{index}",
                use_container_width=True,
                on_click=load_example,
                args=(example,),
            )

    if st.button("🔍  Identify My Game", type="primary", key="identify_btn"):
        if not description.strip():
            st.warning("Please describe the game first.")
        else:
            with st.spinner("Searching the game database and asking MeepleMind..."):
                try:
                    answer = identify_game(description)
                    st.markdown('<div class="result-panel">', unsafe_allow_html=True)
                    st.markdown(answer)
                    st.markdown('</div>', unsafe_allow_html=True)
                except Exception as exc:
                    st.error(f"Identification failed: {type(exc).__name__}: {exc}")

with recommend_tab:
    st.markdown("""
    <div class="section-intro">
        <h2>🎲 Find Your Next Favourite Game!</h2>
        <p>Not sure what to play? Tell us about your group and the kind of experience you want. MeepleMind will suggest games that match your preferences.</p>
    </div>
    """, unsafe_allow_html=True)

    left_col, right_col = st.columns(2, gap="large")
    with left_col:
        st.markdown('<div class="section-heading">👥 Your Group</div>', unsafe_allow_html=True)
        players = st.slider("Number of Players", min_value=1, max_value=20, value=4, step=1)
        st.markdown('<div class="section-heading">🎯 Game Category</div>', unsafe_allow_html=True)
        category_choices = [
            "Any", "Strategy", "Card Game", "Party Game", "Family Game",
            "Cooperative", "Abstract", "Word Game", "Social Deduction",
            "Traditional Indian Game"
        ]
        game_type = st.selectbox("Preferred Game Category", category_choices, index=0)

    with right_col:
        st.markdown('<div class="section-heading">✨ Your Gaming Experience</div>', unsafe_allow_html=True)
        vibe_choices = [
            "Strategic", "Fun & Party", "Cooperative", "Competitive",
            "Social Deduction", "Family Friendly", "Quick & Casual"
        ]
        game_vibes = st.multiselect(
            "What kind of experience do you want?",
            options=vibe_choices,
            help="Choose one or more styles. Leave empty if you have no preference."
        )
        st.markdown('<div class="section-heading">⏱️ Playing Time</div>', unsafe_allow_html=True)
        max_time = st.slider(
            "Maximum Playing Time (minutes)",
            min_value=10, max_value=180, value=60, step=5
        )

    st.markdown("---")
    if st.button("🎲  Discover My Games", type="primary", key="recommend_btn"):
        with st.spinner("Finding suitable games and preparing your recommendations..."):
            try:
                answer = recommend_by_preferences(players, game_type, game_vibes, max_time)
                st.markdown('<div class="result-panel">', unsafe_allow_html=True)
                st.markdown(answer)
                st.markdown('</div>', unsafe_allow_html=True)
            except Exception as exc:
                st.error(f"Recommendation failed: {type(exc).__name__}: {exc}")

# ---------------- FOOTER ----------------
st.markdown("""
<div class="footer">
    <h3>🎲 MeepleMind</h3>
    <p>Find the game. Discover the fun.</p>
    <small>Powered by RAG • ChromaDB • Sentence Transformers • Gemini</small>
</div>
""", unsafe_allow_html=True)
