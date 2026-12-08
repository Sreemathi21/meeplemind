import os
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
]

assert len(GAMES) == 55, f"Expected 55 games, found {len(GAMES)}"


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
    response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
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
    response = client.models.generate_content(model=GEMINI_MODEL, contents=prompt)
    return response.text or "I couldn't generate recommendations. Please try again."



# ---------------- Streamlit interface ----------------
st.markdown("<div style='text-align:center;padding:0.5rem 0 1rem 0'><h1>🎲 MeepleMind</h1><p>Discover board games. Identify forgotten favourites. Find your next game night hit.</p></div>", unsafe_allow_html=True)
st.divider()
identify_tab, recommend_tab, catalogue_tab = st.tabs(["🔎 Identify a Game", "✨ Discover Games", "📚 Game Catalogue"])

with identify_tab:
    st.subheader("What game are you trying to remember?")
    st.write("Describe anything you remember: mechanics, cards, board, roles, objective, or a memorable moment.")
    description = st.text_area("Your memory of the game", height=150, placeholder="Example: Everyone had hidden roles. At night some players secretly opened their eyes, and during the day we discussed and voted...")
    if st.button("Identify My Game", type="primary", key="identify_btn"):
        if not description.strip():
            st.warning("Please describe the game first.")
        else:
            with st.spinner("Searching the 55-game catalogue and asking MeepleMind..."):
                try:
                    st.markdown(identify_game(description))
                except Exception as exc:
                    st.error(f"Identification failed: {type(exc).__name__}: {exc}")

with recommend_tab:
    st.subheader("Find a game for your next game night")
    st.write("Choose your group size, preferred category, play style and maximum duration.")
    c1, c2 = st.columns(2)
    with c1:
        players = st.slider("Number of players", min_value=1, max_value=20, value=4)
        categories = ["Any"] + sorted({g["category"] for g in GAMES})
        game_type = st.selectbox("Game category", categories)
    with c2:
        max_time = st.slider("Maximum playing time (minutes)", min_value=5, max_value=180, value=60, step=5)
        all_vibes = sorted({v.strip() for g in GAMES for v in g["vibes"].split(",")})
        game_vibes = st.multiselect("Preferred styles (optional)", all_vibes)
    if st.button("Recommend Games", type="primary", key="recommend_btn"):
        with st.spinner("Finding suitable games and preparing recommendations..."):
            try:
                st.markdown(recommend_by_preferences(players, game_type, game_vibes, max_time))
            except Exception as exc:
                st.error(f"Recommendation failed: {type(exc).__name__}: {exc}")

with catalogue_tab:
    st.subheader("Explore all 55 games")
    search = st.text_input("Search by game name, category, or description")
    filtered = [g for g in GAMES if search.lower() in (g["name"] + " " + g["category"] + " " + g["description"] + " " + g["vibes"]).lower()]
    st.caption(f"Showing {len(filtered)} of {len(GAMES)} games")
    for game in filtered:
        with st.expander(f"🎲 {game['name']} · {game['min']}–{game['max']} players · ~{game['time']} min"):
            st.write(game["description"])
            st.caption(f"Category: {game['category']}  |  Complexity: {game['complexity']}  |  Styles: {game['vibes']}")

st.divider()
st.caption("MeepleMind · Powered by Sentence Transformers, ChromaDB and Google Gemini")
