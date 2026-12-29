"""
Scout Room API for Render.
Loads the data and trained models exported from the Colab notebook (scout_state.joblib)
and serves the same FastAPI endpoints and dashboard. No training happens here.

Start command (Render runs this for you):
    uvicorn app:app --host 0.0.0.0 --port $PORT
"""
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests

HERE = Path(__file__).parent
globals().update(joblib.load(HERE / "scout_state.joblib"))   # df, models, history, form, SEASON ...
print(f"Loaded {len(df)} players, season {SEASON}")

# ======== helpers (from the notebook) ========
import unicodedata
import pycountry
from sklearn.neighbors import NearestNeighbors

# Country name -> 2-letter code, for the flag image on the dashboard
FLAG_FIX = {"England": "gb-eng", "Scotland": "gb-sct", "Wales": "gb-wls", "Northern Ireland": "gb-nir",
            "Korea, South": "kr", "Korea, North": "kp", "Cote d'Ivoire": "ci", "DR Congo": "cd", "Congo": "cg",
            "Bosnia-Herzegovina": "ba", "Türkiye": "tr", "Turkey": "tr", "Kosovo": "xk", "Czech Republic": "cz",
            "Russia": "ru", "Iran": "ir", "Cape Verde": "cv", "The Gambia": "gm", "Curacao": "cw", "Neth. Antilles": "cw",
            "Chinese Taipei": "tw", "Moldova": "md", "Syria": "sy", "Venezuela": "ve", "Bolivia": "bo", "Tanzania": "tz",
            "Vietnam": "vn", "Laos": "la", "Palestine": "ps", "St. Kitts & Nevis": "kn", "Hongkong": "hk"}


def flag_code(country):
    country = str(country or "").strip()
    if not country:
        return ""
    if country in FLAG_FIX:
        return FLAG_FIX[country]
    try:
        return pycountry.countries.lookup(country).alpha_2.lower()
    except LookupError:
        try:
            return pycountry.countries.search_fuzzy(country)[0].alpha_2.lower()
        except LookupError:
            return ""


FLAGS = {c: flag_code(c) for c in df.country.unique()}

LABELS = {"club_level": "Club", "position": "Position", "sub_position": "Role", "foot": "Strong foot",
          "league": "League", "age": "Age", "height_cm": "Height", "apps": "Appearances", "minutes": "Minutes",
          "goals": "Goals", "assists": "Assists", "yellow": "Yellow cards", "red": "Red cards",
          "goals_p90": "Goals per 90", "assists_p90": "Assists per 90", "cl_apps": "UCL appearances",
          "cl_minutes": "UCL minutes", "cl_goals": "UCL goals", "cl_assists": "UCL assists",
          "contract_years": "Contract left", "caps": "International caps", "intl_goals": "International goals"}

GROUP_NAMES = {"Attack": "attackers", "Midfield": "midfielders", "Defender": "defenders", "Goalkeeper": "goalkeepers"}

# ---------- Season impact rating (0-100), judged against the same position ----------
RATING_WEIGHTS = {
    "Attack":     {"goals_p90": 0.40, "assists_p90": 0.25, "minutes": 0.20, "cl_minutes": 0.15},
    "Midfield":   {"goals_p90": 0.20, "assists_p90": 0.30, "minutes": 0.30, "cl_minutes": 0.20},
    "Defender":   {"minutes": 0.45, "cl_minutes": 0.30, "assists_p90": 0.15, "goals_p90": 0.10},
    "Goalkeeper": {"minutes": 0.60, "cl_minutes": 0.40}}


def percentile(group, col, value):
    values = np.sort(df.loc[df.position == group, col].values)
    return float(np.searchsorted(values, value, side="right") / max(len(values), 1))


def season_rating(p):
    weights = RATING_WEIGHTS.get(p["position"], RATING_WEIGHTS["Midfield"])
    return round(100 * sum(w * percentile(p["position"], c, p[c]) for c, w in weights.items()))


df["rating"] = [season_rating(r) for r in df.to_dict("records")]

# ---------- Similar players: nearest neighbours inside the same position ----------
SIM_COLS = ["age", "minutes", "goals_p90", "assists_p90", "cl_minutes", "club_level"]
sim_mean, sim_std = df[SIM_COLS].mean(), df[SIM_COLS].std().replace(0, 1)


def similar_players(p, exclude_id=None, k=5):
    pool = df[df.position == p["position"]]
    if exclude_id is not None:
        pool = pool[pool.player_id != exclude_id]
    nn = NearestNeighbors(n_neighbors=min(k, len(pool))).fit((pool[SIM_COLS] - sim_mean) / sim_std)
    query = (pd.DataFrame([{c: p[c] for c in SIM_COLS}]) - sim_mean) / sim_std
    idx = nn.kneighbors(query, return_distance=False)[0]
    return [{"player_id": int(r.player_id), "name": r["name"], "club": r.club, "age": float(r.age),
             "position": r.position, "sub_position": r.sub_position, "value_m": float(r.value_m),
             "rating": int(r.rating), "country": r.country, "flag": FLAGS.get(r.country, "")}
            for _, r in pool.iloc[idx].iterrows()]


# ---------- Explanations: what pushes the value up or down (Shapley-style, in €m) ----------
_rng = np.random.default_rng(7)
EXPLAIN_BASE = df[FEATURES].sample(50, random_state=1).reset_index(drop=True)
EXPLAIN_ORDERS = [_rng.permutation(len(FEATURES)) for _ in range(len(EXPLAIN_BASE))]
AVERAGE_VALUE = float(np.exp(model.predict(EXPLAIN_BASE)).mean())


def explain(p):
    rows = []
    for (_, base), order in zip(EXPLAIN_BASE.iterrows(), EXPLAIN_ORDERS):
        current = base.to_dict()
        rows.append(dict(current))
        for j in order:
            current[FEATURES[j]] = p[FEATURES[j]]
            rows.append(dict(current))
    preds = np.exp(model.predict(pd.DataFrame(rows)[FEATURES])).reshape(len(EXPLAIN_BASE), len(FEATURES) + 1)
    contrib = np.zeros(len(FEATURES))
    for k, order in enumerate(EXPLAIN_ORDERS):
        contrib[order] += np.diff(preds[k])
    contrib /= len(EXPLAIN_BASE)
    out = sorted([{"feature": f, "label": LABELS[f], "impact_m": round(float(c), 2)} for f, c in zip(FEATURES, contrib)],
                 key=lambda x: -abs(x["impact_m"]))
    return out[:8], round(float(sum(x["impact_m"] for x in out[8:])), 2)


# ---------- The main scouting function ----------
def shirt_number(player_id):
    if player_id is None:
        return ""
    r = df[df.player_id == int(player_id)]
    return "" if r.empty else str(r.iloc[0].get("number", "") or "")


def scout(p, asking_price_m=None, player_id=None):
    p = dict(p)
    p["goals_p90"] = round(p["goals"] * 90 / max(p["minutes"], 1), 3)
    p["assists_p90"] = round(p["assists"] * 90 / max(p["minutes"], 1), 3)
    p["club_level"] = CLUB_LEVEL.get(p.get("club"), float(np.mean(list(CLUB_LEVEL.values()))))
    row = pd.DataFrame([p])[FEATURES]
    value = float(np.exp(model.predict(row)[0]))
    low, high = sorted([float(np.exp(low_model.predict(row)[0])), float(np.exp(high_model.predict(row)[0]))])
    low, high = min(low, value), max(high, value)

    known = df[df.player_id == player_id].iloc[0] if player_id is not None and (df.player_id == player_id).any() else None
    if asking_price_m:
        compare_to, price = "asking price", float(asking_price_m)
    elif known is not None:
        compare_to, price = "Transfermarkt value", float(known.value_m)
    else:
        compare_to, price = None, None
    verdict = None
    if price:
        ratio = price / value
        verdict = "Undervalued" if ratio < 0.8 else "Overpriced" if ratio > 1.25 else "Fair price"

    drivers, other = explain(p)
    group = df[df.position == p["position"]]
    rating = season_rating(p)
    return {
        "name": p.get("name") or "Unnamed player", "club": p.get("club", ""), "position": p["position"],
        "sub_position": p["sub_position"], "age": p["age"],
        "country": p.get("country", ""), "flag": FLAGS.get(p.get("country", ""), flag_code(p.get("country", ""))),
        "number": shirt_number(player_id),
        "value_m": round(value, 1), "low_m": round(low, 1), "high_m": round(high, 1),
        "average_value_m": round(AVERAGE_VALUE, 1),
        "compare_to": compare_to, "compare_value_m": price, "verdict": verdict,
        "rating": rating, "rating_text": f"Better season than {rating}% of {GROUP_NAMES.get(p['position'], 'players')} in the {SEASON} UCL",
        "per90": [{"label": l, "player": round(float(p[c]), 2), "position_median": round(float(group[c].median()), 2)}
                  for c, l in [("goals_p90", "Goals per 90"), ("assists_p90", "Assists per 90"),
                               ("minutes", "Minutes"), ("cl_minutes", "UCL minutes")]],
        "drivers": drivers, "other_impact_m": other,
        "similar": similar_players(p, exclude_id=player_id)}


# ---------- Search and player lookup ----------
def plain(text):
    return unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().lower()


df["search_name"] = df.name.map(plain)
FORM_FIELDS = ["club", "league", "position", "sub_position", "foot", "age", "height_cm", "apps", "minutes",
               "goals", "assists", "yellow", "red", "cl_apps", "cl_minutes", "cl_goals", "cl_assists",
               "contract_years", "caps", "intl_goals", "country"]


def search_players(q, limit=8):
    hits = df[df.search_name.str.contains(plain(q), regex=False)] if q else df
    hits = hits.sort_values("value_m", ascending=False).head(limit)
    return [{"player_id": int(r.player_id), "name": r["name"], "club": r.club, "position": r.position,
             "sub_position": r.sub_position, "age": float(r.age), "value_m": float(r.value_m),
             "country": r.country, "flag": FLAGS.get(r.country, "")} for _, r in hits.iterrows()]


def player_record(player_id):
    r = df[df.player_id == player_id]
    if r.empty:
        return None
    r = r.iloc[0]
    out = {f: (r[f].item() if hasattr(r[f], "item") else r[f]) for f in FORM_FIELDS}
    out.update({"player_id": int(r.player_id), "name": r["name"], "value_m": float(r.value_m),
                "flag": FLAGS.get(r.country, ""), "number": str(r.get("number", "") or "")})
    return out


# ---------- Market and model summaries for the dashboard ----------
def market_stats():
    d = df.copy()
    d["age_year"] = d.age.round().astype(int)
    age = d[(d.age_year >= 17) & (d.age_year <= 36)].groupby("age_year").value_m.median()
    age = age.rolling(3, center=True, min_periods=1).mean()          # smooth the small age groups
    def rows(series, n=None):
        s = series.sort_values(ascending=False)
        s = s.head(n) if n else s
        return [{"label": str(k), "value": round(float(v), 2)} for k, v in s.items()]
    gaps = d[d.value_m >= 2]
    pick = lambda g: [{"player_id": int(r.player_id), "name": r["name"], "club": r.club, "age": float(r.age),
                       "position": r.position, "sub_position": r.sub_position, "value_m": float(r.value_m),
                       "model_value_m": float(r.model_value_m), "flag": FLAGS.get(r.country, "")}
                      for _, r in g.iterrows()]
    return {
        "players": len(d), "clubs": int(d.club.nunique()), "total_value_m": round(float(d.value_m.sum())),
        "median_value_m": round(float(d.value_m.median()), 1),
        "by_role": rows(d.groupby("sub_position").value_m.median()),
        "age_curve": [{"age": int(k), "value": round(float(v), 2)} for k, v in age.items()],
        "top_clubs": rows(d.groupby("club").value_m.sum(), 12),
        "by_league": rows(d.groupby("league").value_m.median()),
        "top_players": pick(d.sort_values("value_m", ascending=False).head(10)),
        "undervalued": pick(gaps.sort_values("gap_ratio", ascending=False).head(8)),
        "overpriced": pick(gaps.sort_values("gap_ratio").head(8))}


def model_stats():
    return {
        "name": "Gradient boosting regressor", "trees": 300, "players": len(df), "test_players": len(X_test),
        "r2_log": round(metrics["r2_log"], 3), "median_pct_error": round(metrics["median_pct_error"], 3),
        "within_30": round(metrics["within_30"], 3), "mae_m": round(metrics["mae_m"], 1),
        "range_coverage": round(in_range, 3),
        "baseline": {"name": "Ridge regression", "r2_log": round(base_metrics["r2_log"], 3),
                     "median_pct_error": round(base_metrics["median_pct_error"], 3),
                     "within_30": round(base_metrics["within_30"], 3)},
        "scatter": [[float(a), float(b), r] for a, b, r in zip(df.value_m, df.model_value_m, df.position)],
        "importance": sorted([{"label": LABELS[f], "value": round(v, 3)} for f, v in importance.items()],
                             key=lambda x: -x["value"])}


OPTIONS = {"club": sorted(CLUB_LEVEL), "league": sorted(df.league.unique()), "position": ["Goalkeeper", "Defender", "Midfield", "Attack"],
           "sub_position": {g: sorted(df[df.position == g].sub_position.unique()) for g in ["Goalkeeper", "Defender", "Midfield", "Attack"]},
           "foot": ["right", "left", "both"],
           "club_league": df.groupby("club").league.agg(lambda s: s.mode()[0]).to_dict()}

# Quick check with the most valuable player
top = df.sort_values("value_m", ascending=False).iloc[0]
report = scout(player_record(int(top.player_id)), player_id=int(top.player_id))
print(f"{report['name']} ({report['club']}): model €{report['value_m']}m "
      f"(range €{report['low_m']}–{report['high_m']}m), Transfermarkt €{report['compare_value_m']}m -> {report['verdict']}")
print("Rating:", report["rating"], "|", report["rating_text"])
print("Similar:", [s["name"] for s in report["similar"]])


# ======== more scouting tools ========
# ---------- More scouting tools: find, compare, clubs, value history, recent form, contract watch ----------
COMP_NAMES = dict(LEAGUES)
COMP_NAMES.update({"CL": "Champions League", "EL": "Europa League", "UCOL": "Conference League", "FAC": "FA Cup",
                   "CGB": "EFL Cup", "CDR": "Copa del Rey", "DFB": "DFB-Pokal", "CIT": "Coppa Italia",
                   "FRC": "Coupe de France", "GBCS": "Community Shield", "SUC": "Supercopa", "DFL": "Supercup",
                   "SCI": "Supercoppa", "POSU": "Super Cup", "USC": "UEFA Super Cup", "KLUB": "Club World Cup"})


def num(v):
    try:
        return None if v is None or str(v).strip() == "" else float(v)
    except ValueError:
        return None


def player_row(r):
    return {"player_id": int(r.player_id), "name": r["name"], "club": r.club, "league": r.league,
            "position": r.position, "sub_position": r.sub_position, "age": float(r.age), "country": r.country,
            "flag": FLAGS.get(r.country, ""), "value_m": float(r.value_m), "model_value_m": float(r.model_value_m),
            "gap_pct": round((float(r.model_value_m) / float(r.value_m) - 1) * 100), "rating": int(r.rating),
            "minutes": int(r.minutes), "goals": int(r.goals), "assists": int(r.assists),
            "contract_years": float(r.contract_years), "contract_end": r.contract_end}


def find_players(position=None, role=None, min_age=None, max_age=None, max_value=None, min_value=None,
                 league=None, club=None, foot=None, min_minutes=None, sort="gap", limit=20):
    d = df
    if position: d = d[d.position.str.lower() == str(position).lower()]
    if role: d = d[d.sub_position.str.lower().str.contains(str(role).lower(), regex=False)]
    if league: d = d[d.league.str.lower().str.contains(str(league).lower(), regex=False)]
    if club: d = d[d.club.str.lower().str.contains(str(club).lower(), regex=False)]
    if foot: d = d[d.foot.str.lower() == str(foot).lower()]
    for col, lo, hi in [("age", num(min_age), num(max_age)), ("value_m", num(min_value), num(max_value))]:
        if lo is not None: d = d[d[col] >= lo]
        if hi is not None and hi > 0: d = d[d[col] <= hi]
    if num(min_minutes): d = d[d.minutes >= num(min_minutes)]
    order = {"gap": ("gap_ratio", False), "value": ("value_m", False), "rating": ("rating", False),
             "age": ("age", True), "cheapest": ("value_m", True)}.get(str(sort or "gap").lower(), ("gap_ratio", False))
    d = d.sort_values(order[0], ascending=order[1])
    limit = int(num(limit) or 20)
    return {"count": int(len(d)), "players": [player_row(r) for _, r in d.head(max(1, min(limit, 50))).iterrows()]}


RADAR = [("goals_p90", "Goals per 90"), ("assists_p90", "Assists per 90"), ("minutes", "Minutes"),
         ("cl_minutes", "UCL minutes"), ("caps", "International caps"), ("contract_years", "Contract left")]


def compare_players(ids):
    ids = [int(float(i)) for i in str(ids).replace(" ", "").split(",") if i][:3]
    rows = df[df.player_id.isin(ids)].set_index("player_id").reindex(ids).dropna(subset=["name"]).reset_index()
    out = []
    for _, r in rows.iterrows():
        p = player_row(r)
        p.update({"apps": int(r.apps), "goals_p90": float(r.goals_p90), "assists_p90": float(r.assists_p90),
                  "cl_apps": int(r.cl_apps), "cl_minutes": int(r.cl_minutes), "cl_goals": int(r.cl_goals),
                  "cl_assists": int(r.cl_assists), "caps": int(r.caps),
                  "radar": [round(100 * float((df[c] <= r[c]).mean())) for c, _ in RADAR]})
        out.append(p)
    return {"players": out, "radar_axes": [l for _, l in RADAR],
            "note": f"Radar values are percentiles against all {SEASON} UCL players (100 = best)."}


def club_list():
    g = df.groupby("club").agg(players=("value_m", "size"), value_m=("value_m", "sum"), league=("league", "first"))
    return [{"club": c, "players": int(r.players), "value_m": round(float(r.value_m), 1), "league": r.league}
            for c, r in g.sort_values("value_m", ascending=False).iterrows()]


def club_squad(name):
    clubs = df.club.unique()
    match = [c for c in clubs if c.lower() == str(name).lower()] or [c for c in clubs if str(name).lower() in c.lower()]
    if not match:
        return {"error": f"No club matching '{name}' played in the {SEASON} Champions League.", "clubs": sorted(clubs)}
    d = df[df.club == match[0]]
    by_group = d.groupby("position").value_m.sum().reindex(["Goalkeeper", "Defender", "Midfield", "Attack"]).fillna(0)
    return {"club": match[0], "league": d.league.mode()[0], "players": int(len(d)),
            "squad_value_m": round(float(d.value_m.sum()), 1), "average_age": round(float(d.age.mean()), 1),
            "value_by_position": [{"label": k, "value": round(float(v), 1)} for k, v in by_group.items()],
            "expiring_within_1_year": int((d.contract_years <= 1).sum()),
            "squad": [player_row(r) for _, r in d.sort_values("value_m", ascending=False).iterrows()],
            "most_undervalued": [player_row(r) for _, r in d[d.value_m >= 1].sort_values("gap_ratio", ascending=False).head(3).iterrows()],
            "most_overvalued": [player_row(r) for _, r in d[d.value_m >= 1].sort_values("gap_ratio").head(3).iterrows()]}


def value_history(player_id):
    r = df[df.player_id == int(player_id)]
    if r.empty:
        return {"error": "Player not found"}
    h = history[history.player_id == int(player_id)].sort_values("date")
    pts = [{"date": d.strftime("%Y-%m-%d"), "value_m": round(v / 1e6, 2)} for d, v in zip(h.date, h.market_value_in_eur)]
    out = {"player_id": int(player_id), "name": r.iloc[0]["name"], "points": pts}
    if pts:
        peak = max(pts, key=lambda p: p["value_m"])
        year_ago = [p for p in pts if p["date"] <= str((VALUE_DATE - pd.Timedelta(days=365)).date())]
        out.update({"peak": peak, "latest": pts[-1],
                    "change_12m_m": round(pts[-1]["value_m"] - year_ago[-1]["value_m"], 2) if year_ago else None})
    return out


def recent_form(player_id, n=10):
    r = df[df.player_id == int(player_id)]
    if r.empty:
        return {"error": "Player not found"}
    f = form[form.player_id == int(player_id)].tail(int(n))
    return {"player_id": int(player_id), "name": r.iloc[0]["name"],
            "matches": [{"date": d.strftime("%Y-%m-%d"), "competition": COMP_NAMES.get(c, "Other"), "is_ucl": c == "CL",
                         "minutes": int(m), "goals": int(g), "assists": int(a), "yellow": int(y), "red": int(rc)}
                        for d, c, m, g, a, y, rc in zip(f.date, f.competition_id, f.minutes_played, f.goals,
                                                        f.assists, f.yellow_cards, f.red_cards)]}


def contract_watch(max_years=1, position=None, min_value=None, limit=30):
    d = df[df.contract_years <= (num(max_years) if num(max_years) is not None else 1)]
    if position: d = d[d.position.str.lower() == str(position).lower()]
    if num(min_value): d = d[d.value_m >= num(min_value)]
    d = d.sort_values("value_m", ascending=False)
    return {"count": int(len(d)), "total_value_m": round(float(d.value_m.sum()), 1),
            "players": [player_row(r) for _, r in d.head(int(num(limit) or 30)).iterrows()]}


print("Find:", find_players(position="Attack", max_age=23, sort="gap", limit=3)["players"][0]["name"])
print("Clubs:", len(club_list()), "| Contract watch:", contract_watch()["count"], "players with 1 year or less")


# ======== API ========
import re, secrets, subprocess, threading, time, requests, uvicorn
from typing import Optional
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, Field

API_KEY = os.environ.get("API_KEY", "")
DEMO_KEY = os.environ.get("DEMO_KEY")
PORT = 8060


def same(a, b):
    return bool(a) and bool(b) and secrets.compare_digest(a.encode(), b.encode())


def check_key(x_api_key: str = Header(default="")):
    if not (same(x_api_key, API_KEY) or same(x_api_key, DEMO_KEY)):
        raise HTTPException(status_code=401, detail="Invalid API key")


def check_owner_key(x_api_key: str = Header(default="")):     # the chatbot uses Gemini, so only the owner key
    if same(x_api_key, DEMO_KEY) and not same(x_api_key, API_KEY):
        raise HTTPException(status_code=403, detail="The demo key works for every page, but the chatbot is for the owner only. Message the owner for a live chat demo.")
    if not same(x_api_key, API_KEY):
        raise HTTPException(status_code=401, detail="Invalid API key")


class Player(BaseModel):
    player_id: Optional[int] = None            # set when the player is from the database
    name: str = ""
    club: str = ""
    league: str = "Premier League"
    position: str = "Midfield"                 # Goalkeeper, Defender, Midfield, Attack
    sub_position: str = "Central Midfield"
    foot: str = "right"
    age: float = Field(24, ge=15, le=45)
    height_cm: float = Field(180, ge=150, le=210)
    apps: int = Field(30, ge=1, le=80)
    minutes: int = Field(2200, ge=1, le=7000)
    goals: int = Field(3, ge=0, le=80)
    assists: int = Field(4, ge=0, le=60)
    yellow: int = Field(4, ge=0, le=30)
    red: int = Field(0, ge=0, le=10)
    cl_apps: int = Field(6, ge=0, le=20)
    cl_minutes: int = Field(450, ge=0, le=2000)
    cl_goals: int = Field(0, ge=0, le=30)
    cl_assists: int = Field(1, ge=0, le=30)
    contract_years: float = Field(2, ge=0, le=8)
    caps: int = Field(5, ge=0, le=250)
    intl_goals: int = Field(0, ge=0, le=150)
    country: str = ""
    asking_price_m: Optional[float] = Field(None, ge=0, le=500)


app = FastAPI(title="Scout Room: Champions League player value API")

# Lets the GitHub Pages copy of the dashboard call this API from another address.
# Every data endpoint still needs the x-api-key header, so the key is what protects it.
from fastapi.middleware.cors import CORSMiddleware
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])


@app.get("/")
def dashboard():
    html = (HERE / "scout_room.html").read_text(encoding="utf-8")
    html = html.replace("trycloudflare\\.com$|", "trycloudflare\\.com$|onrender\\.com$|")   # served here, so no link needed
    return HTMLResponse(html)


@app.get("/health")
def health():
    return {"status": "online", "players": len(df)}


@app.get("/api/meta", dependencies=[Depends(check_key)])
def meta():
    return {"options": OPTIONS, "players": len(df), "season": SEASON, "as_of": f"{AS_OF:%d %b %Y}"}


@app.get("/api/search", dependencies=[Depends(check_key)])
def search(q: str = ""):
    return search_players(q)


@app.get("/api/player/{player_id}", dependencies=[Depends(check_key)])
def player(player_id: int):
    rec = player_record(player_id)
    if rec is None:
        raise HTTPException(status_code=404, detail="Player not found")
    return rec


@app.post("/predict", dependencies=[Depends(check_key)])
def predict(p: Player):
    data = p.model_dump()
    if data["position"] not in OPTIONS["sub_position"]:
        raise HTTPException(status_code=400, detail="position must be Goalkeeper, Defender, Midfield or Attack")
    if data["sub_position"] not in OPTIONS["sub_position"][data["position"]]:
        data["sub_position"] = OPTIONS["sub_position"][data["position"]][0]
    data["cl_minutes"] = min(data["cl_minutes"], data["minutes"])
    pid, price = data.pop("player_id"), data.pop("asking_price_m")
    return scout(data, asking_price_m=price, player_id=pid)


@app.get("/api/market", dependencies=[Depends(check_key)])
def market():
    return MARKET


@app.get("/api/model", dependencies=[Depends(check_key)])
def model_info():
    return MODEL_STATS


# ---------- More scouting tools ----------
@app.get("/api/find", dependencies=[Depends(check_key)])
def find(position: str = "", role: str = "", min_age: str = "", max_age: str = "", min_value: str = "",
         max_value: str = "", league: str = "", club: str = "", foot: str = "", min_minutes: str = "",
         sort: str = "gap", limit: str = "20"):
    return find_players(position or None, role or None, min_age, max_age, max_value, min_value,
                        league or None, club or None, foot or None, min_minutes, sort, limit)


@app.get("/api/compare", dependencies=[Depends(check_key)])
def compare(ids: str):
    result = compare_players(ids)
    if not result["players"]:
        raise HTTPException(status_code=404, detail="None of these player_ids are in the database")
    return result


@app.get("/api/clubs", dependencies=[Depends(check_key)])
def clubs():
    return club_list()


@app.get("/api/club", dependencies=[Depends(check_key)])
def club(name: str):
    return club_squad(name)


@app.get("/api/history/{player_id}", dependencies=[Depends(check_key)])
def history_of(player_id: int):
    return value_history(player_id)


@app.get("/api/form/{player_id}", dependencies=[Depends(check_key)])
def form_of(player_id: int):
    return recent_form(player_id)


@app.get("/api/contracts", dependencies=[Depends(check_key)])
def contracts(max_years: str = "1", position: str = "", min_value: str = "", limit: str = "30"):
    return contract_watch(max_years, position or None, min_value, limit)


# ---------- Chatbot: the website asks your n8n chat agent, which uses the Scout Room MCP server ----------
def secret(name):
    try:
        return os.environ.get(name)
    except Exception:
        return None


class ChatIn(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000)
    session: str = Field("web", max_length=100)


@app.post("/api/chat", dependencies=[Depends(check_owner_key)])
def chat(c: ChatIn):
    chat_url = secret("N8N_CHAT_URL")
    if not chat_url:
        raise HTTPException(status_code=503, detail="Chat is not set up: add N8N_CHAT_URL, N8N_CHAT_USER and N8N_CHAT_PASSWORD in Colab Secrets (with notebook access on), then ask again.")
    user, password = secret("N8N_CHAT_USER"), secret("N8N_CHAT_PASSWORD")
    try:
        r = requests.post(chat_url, json={"action": "sendMessage", "sessionId": "scout-" + c.session, "chatInput": c.message},
                          auth=(user, password) if user and password else None, timeout=150)
    except requests.exceptions.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Could not reach the n8n chat: {e.__class__.__name__}")
    if r.status_code != 200:
        raise HTTPException(status_code=502, detail=f"n8n chat answered {r.status_code}: {r.text[:200]}")
    data = r.json()
    if isinstance(data, list):
        data = data[0] if data else {}
    return {"reply": data.get("output") or data.get("text") or "The agent sent an empty answer."}


MARKET, MODEL_STATS = market_stats(), model_stats()          # work these out once

# Cell dobara chale to purana server aur tunnel band karo
