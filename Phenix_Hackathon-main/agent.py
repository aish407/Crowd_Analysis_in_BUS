"""
agents.py
Multi-Agent Bus Recommendation System
---------------------------------------
Each agent has ONE responsibility. An Orchestrator coordinates them
to answer: "Which bus should I board right now?"

Agents:
  1. RouteMatchAgent   -> finds all buses that go from start -> destination
  2. CrowdAgent        -> fetches live crowd level for each candidate bus
  3. LocationAgent     -> computes distance/ETA of each candidate bus from the user
  4. RecommenderAgent  -> scores & ranks candidates, picks the best one
  5. ExplainAgent      -> (optional) uses Gemini to turn the decision into natural language
"""

import sqlite3
import json
import math

DB_PATH = "track.db"


# ---------------------------------------------------------------
# Utility
# ---------------------------------------------------------------
def haversine(lat1, lon1, lat2, lon2):
    R = 6371  # km
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def get_db():
    con = sqlite3.connect(DB_PATH)
    con.row_factory = sqlite3.Row
    return con


# ---------------------------------------------------------------
# AGENT 1 - Route Matching Agent
# ---------------------------------------------------------------
class RouteMatchAgent:
    """Finds every bus whose route covers start -> destination, in order."""

    def run(self, start, destination):
        start = start.strip().lower()
        destination = destination.strip().lower()

        con = get_db()
        cur = con.cursor()
        buses = cur.execute("SELECT * FROM buses").fetchall()
        con.close()

        candidates = []

        for bus in buses:
            stops = json.loads(bus["stops"])

            all_stops = (
                [{"name": bus["start_location"],
                  "lat": stops[0]["lat"] if stops else None,
                  "lon": stops[0]["lon"] if stops else None}]
                + stops +
                [{"name": bus["destination"],
                  "lat": stops[-1]["lat"] if stops else None,
                  "lon": stops[-1]["lon"] if stops else None}]
            )

            names = [s["name"].strip().lower() for s in all_stops]

            if start in names and destination in names:
                si, di = names.index(start), names.index(destination)
                if si < di:
                    candidates.append({
                        "bus_no": bus["bus_no"],
                        "type": bus["type"],
                        "route_stops": all_stops[si:di + 1]
                    })

        return candidates


# ---------------------------------------------------------------
# AGENT 2 - Crowd Agent
# ---------------------------------------------------------------
class CrowdAgent:
    """Reads latest crowd data for each candidate bus."""

    def __init__(self, bus_crowd_data: dict):
        # bus_crowd_data is the SAME in-memory dict already maintained in app.py
        # (updated by /update_occupancy). Passed by reference, always fresh.
        self.bus_crowd_data = bus_crowd_data

    def run(self, candidates):
        for c in candidates:
            data = self.bus_crowd_data.get(c["bus_no"])
            if data:
                c["passenger_count"] = data.get("passenger_count", 0)
                c["crowd_status"] = data.get("status", "Unknown")
            else:
                c["passenger_count"] = None
                c["crowd_status"] = "Unknown"
        return candidates


# ---------------------------------------------------------------
# AGENT 3 - Location / ETA Agent
# ---------------------------------------------------------------
class LocationAgent:
    """Finds each bus's latest GPS ping and computes distance/ETA to the user."""

    AVG_SPEED_KMPH = 25  # assume average city bus speed

    def run(self, candidates, user_lat, user_lon):
        con = get_db()
        cur = con.cursor()

        for c in candidates:
            row = cur.execute(
                """SELECT lat, lon, time FROM bus_location
                   WHERE bus_no=? ORDER BY id DESC LIMIT 1""",
                (c["bus_no"],)
            ).fetchone()

            if row:
                dist = haversine(user_lat, user_lon, row["lat"], row["lon"])
                eta_min = round((dist / self.AVG_SPEED_KMPH) * 60, 1)
                c["distance_km"] = round(dist, 2)
                c["eta_minutes"] = eta_min
                c["last_gps_time"] = row["time"]
            else:
                c["distance_km"] = None
                c["eta_minutes"] = None
                c["last_gps_time"] = None

        con.close()
        return candidates


# ---------------------------------------------------------------
# AGENT 4 - Recommender Agent (scoring)
# ---------------------------------------------------------------
class RecommenderAgent:
    """
    Scores every candidate bus using a weighted formula:
        lower crowd  -> better
        lower ETA    -> better
    Buses with unknown crowd/ETA are penalized (deprioritized) but not excluded.
    """

    # Tune these weights to change what matters more.
    # e.g. increase W_CROWD if avoiding crowding matters more than speed.
    W_CROWD = 0.6
    W_ETA = 0.4

    STATUS_PENALTY = {
        "Low": 0,
        "Medium": 40,
        "High": 80,
        "High / Crowded": 80,
        "Unknown": 50   # unknown crowd treated as medium risk
    }

    def _score(self, c):
        # crowd score: prefer the raw passenger_count if available, else use status
        if c["passenger_count"] is not None:
            crowd_score = c["passenger_count"]
        else:
            crowd_score = self.STATUS_PENALTY.get(c["crowd_status"], 50)

        # eta score: unknown ETA (bus GPS offline) = large penalty
        eta_score = c["eta_minutes"] if c["eta_minutes"] is not None else 60

        total = (self.W_CROWD * crowd_score) + (self.W_ETA * eta_score)
        return round(total, 2)

    def run(self, candidates):
        for c in candidates:
            c["score"] = self._score(c)

        # lower score = better (less crowded + closer)
        ranked = sorted(candidates, key=lambda c: c["score"])
        return ranked


# ---------------------------------------------------------------
# AGENT 5 (optional) - Explanation Agent using Gemini
# ---------------------------------------------------------------
class ExplainAgent:
    """Turns the ranked list into a short human-readable recommendation."""

    def __init__(self, gemini_model):
        self.gemini_model = gemini_model

    def run(self, ranked, requested_bus_no=None):
        if not ranked:
            return "No buses found for this route right now."

        best = ranked[0]

        # keep the prompt payload small - only the fields the model needs
        slim = [
            {
                "bus_no": c["bus_no"],
                "crowd_status": c["crowd_status"],
                "passenger_count": c["passenger_count"],
                "eta_minutes": c["eta_minutes"],
                "distance_km": c["distance_km"],
            }
            for c in ranked
        ]

        prompt = f"""
You are a smart transit assistant. A passenger asked about bus {requested_bus_no or "their route"}.

Here are candidate buses on the SAME route, ranked best-to-worst:
{json.dumps(slim, indent=2, default=str)}

In under 40 words, tell the passenger which bus to board and why
(mention crowd level and ETA). If the bus they asked about is not the best
option, clearly recommend the better one instead.
"""
        try:
            response = self.gemini_model.generate_content(prompt)
            return response.text.strip()
        except Exception:
            # fallback: rule-based text if Gemini call fails
            return (f"Bus {best['bus_no']} is recommended - "
                    f"crowd level {best['crowd_status']}, "
                    f"arriving in ~{best['eta_minutes']} min.")


# ---------------------------------------------------------------
# ORCHESTRATOR - coordinates all agents
# ---------------------------------------------------------------
class BusRecommendationOrchestrator:
    def __init__(self, bus_crowd_data, gemini_model=None):
        self.route_agent = RouteMatchAgent()
        self.crowd_agent = CrowdAgent(bus_crowd_data)
        self.location_agent = LocationAgent()
        self.recommender_agent = RecommenderAgent()
        self.explain_agent = ExplainAgent(gemini_model) if gemini_model else None

    def recommend(self, start, destination, user_lat, user_lon, requested_bus_no=None):
        candidates = self.route_agent.run(start, destination)

        if not candidates:
            return {
                "requested_bus": requested_bus_no,
                "recommended_bus": None,
                "switch_suggested": False,
                "message": "No buses found for this route.",
                "candidates": []
            }

        candidates = self.crowd_agent.run(candidates)
        candidates = self.location_agent.run(candidates, user_lat, user_lon)
        ranked = self.recommender_agent.run(candidates)

        best = ranked[0]

        explanation = None
        if self.explain_agent:
            explanation = self.explain_agent.run(ranked, requested_bus_no)

        # was the bus the user originally asked about actually the best one?
        switch_suggested = (
            requested_bus_no is not None
            and str(requested_bus_no) != str(best["bus_no"])
        )

        return {
            "requested_bus": requested_bus_no,
            "recommended_bus": best["bus_no"],
            "switch_suggested": switch_suggested,
            "reason": explanation or (
                f"Bus {best['bus_no']} has crowd level '{best['crowd_status']}' "
                f"and ETA {best['eta_minutes']} min - best option on this route."
            ),
            "candidates": ranked
        }