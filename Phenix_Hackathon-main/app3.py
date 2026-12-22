from flask import Flask, jsonify, render_template, request, session, redirect, url_for
from flask_cors import CORS
import sqlite3
import json
from datetime import datetime
import os
import math
import random
import threading
import time
import base64
import site
try:
    import ollama
    import google.generativeai as genai
except ImportError:
    ollama = None
    genai = None
try:
    # PyTorch on Windows needs its bundled DLL folder registered before import.
    if os.name == "nt":
        for package_dir in site.getsitepackages():
            torch_dll_dir = os.path.join(package_dir, "torch", "lib")
            if os.path.isdir(torch_dll_dir):
                os.add_dll_directory(torch_dll_dir)
    from ultralytics import YOLO
    import cv2
    import numpy as np
except ImportError:
    YOLO = None
    cv2 = None
    np = None
from functools import wraps
from werkzeug.security import generate_password_hash, check_password_hash

# Keep credentials outside source control; set GEMINI_API_KEY before running the app.
if genai:
    gemini_api_key = os.environ.get("GEMINI_API_KEY")
    gemini_model = genai.GenerativeModel("gemini-3.5-flash-lite") if gemini_api_key else None
    if gemini_api_key:
        genai.configure(api_key=gemini_api_key)
else:
    gemini_model = None

app = Flask(__name__)
# Change this in deployment.  A stable secret is required for login sessions.
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET_KEY", "change-this-hackathon-secret-before-deploying")
CORS(app)

# =========================
# DATABASE INITIALIZATION
# =========================
bus_crowd_data = {}  

# Live passenger counting state (in-memory, process-level).
passenger_count = 0
is_counting = False
counter_thread = None
counter_lock = threading.Lock()

# Per-bus, in-memory people tracker.  A track is deliberately kept through a
# short detection gap so an occluded passenger does not disappear immediately.
bus_person_tracks = {}
track_lock = threading.Lock()
TRACK_MAX_MISSED_FRAMES = 160  # 10 x 1.5 s camera samples = roughly 15 seconds
TRACK_SESSION_TIMEOUT_SECONDS = 30


def _box_iou(first, second):
    left, top = max(first["x1"], second["x1"]), max(first["y1"], second["y1"])
    right, bottom = min(first["x2"], second["x2"]), min(first["y2"], second["y2"])
    intersection = max(0, right - left) * max(0, bottom - top)
    first_area = max(1, first["x2"] - first["x1"]) * max(1, first["y2"] - first["y1"])
    second_area = max(1, second["x2"] - second["x1"]) * max(1, second["y2"] - second["y1"])
    return intersection / (first_area + second_area - intersection)


def _box_center_distance(first, second):
    first_x = (first["x1"] + first["x2"]) / 2
    first_y = (first["y1"] + first["y2"]) / 2
    second_x = (second["x1"] + second["x2"]) / 2
    second_y = (second["y1"] + second["y2"]) / 2
    return math.hypot(first_x - second_x, first_y - second_y)


def _update_person_tracks(bus_no, detections):
    """Assign stable IDs using IoU + distance matching and retain occlusions."""
    now = time.time()
    with track_lock:
        state = bus_person_tracks.setdefault(bus_no, {"next_id": 1, "tracks": [], "last_frame": now})
        if now - state["last_frame"] > TRACK_SESSION_TIMEOUT_SECONDS:
            state = {"next_id": 1, "tracks": [], "last_frame": now}
            bus_person_tracks[bus_no] = state
        state["last_frame"] = now
        tracks = state["tracks"]
        candidates = []
        for track_index, track in enumerate(tracks):
            for detection_index, detection in enumerate(detections):
                overlap = _box_iou(track, detection)
                distance = _box_center_distance(track, detection)
                size = max(track["x2"] - track["x1"], track["y2"] - track["y1"],
                           detection["x2"] - detection["x1"], detection["y2"] - detection["y1"])
                # The distance fallback helps reconnect a person after a brief occlusion.
                if overlap >= 0.08 or distance <= max(60, size * 0.9):
                    candidates.append((overlap - distance / 10000, track_index, detection_index))
        used_tracks, used_detections = set(), set()
        for _, track_index, detection_index in sorted(candidates, reverse=True):
            if track_index in used_tracks or detection_index in used_detections:
                continue
            track, detection = tracks[track_index], detections[detection_index]
            # Light smoothing prevents the displayed box from jumping frame to frame.
            for key in ("x1", "y1", "x2", "y2"):
                track[key] = 0.35 * track[key] + 0.65 * detection[key]
            track["confidence"] = detection["confidence"]
            track["missed_frames"] = 0
            track["visible"] = True
            used_tracks.add(track_index)
            used_detections.add(detection_index)
        for track_index, track in enumerate(tracks):
            if track_index not in used_tracks:
                track["missed_frames"] += 1
                track["visible"] = False
        for detection_index, detection in enumerate(detections):
            if detection_index not in used_detections:
                tracks.append({"track_id": state["next_id"], **detection, "missed_frames": 0, "visible": True})
                state["next_id"] += 1
        state["tracks"] = [track for track in tracks if track["missed_frames"] <= TRACK_MAX_MISSED_FRAMES]
        visible = [track.copy() for track in state["tracks"] if track["visible"]]
        occluded = sum(1 for track in state["tracks"] if not track["visible"])
        return visible, len(state["tracks"]), occluded


def _crowd_status_from_count(count):
    if count <= 15:
        return "Low"
    if count <= 30:
        return "Medium"
    return "High"


def _count_worker():
    """Background worker that updates the shared passenger count."""
    global passenger_count, is_counting

    while True:
        with counter_lock:
            if not is_counting:
                break
            passenger_count += random.randint(1, 3)

        time.sleep(random.uniform(2, 5))

def init_db():
    con = sqlite3.connect("track.db")
    cur = con.cursor()

    # Bus route table
    cur.execute('''
    CREATE TABLE IF NOT EXISTS buses(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        type TEXT,
        bus_no TEXT,
        start_location TEXT,
        stops TEXT,
        destination TEXT
    )
    ''')
    # Operational data is persisted so the government dashboard works after a restart.
    cur.execute('''
    CREATE TABLE IF NOT EXISTS crowd_observation(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        bus_no TEXT NOT NULL,
        passenger_count INTEGER NOT NULL,
        capacity INTEGER NOT NULL DEFAULT 55,
        observed_at DATETIME NOT NULL
    )
    ''')
    cur.execute('''
    CREATE TABLE IF NOT EXISTS government_users(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        role TEXT NOT NULL DEFAULT 'officer',
        is_approved INTEGER NOT NULL DEFAULT 1,
        created_at DATETIME NOT NULL
    )
    ''')
    cur.execute('''
    CREATE TABLE IF NOT EXISTS operational_actions(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        bus_no TEXT NOT NULL,
        action TEXT NOT NULL,
        notes TEXT,
        officer_email TEXT NOT NULL,
        created_at DATETIME NOT NULL
    )
    ''')
    # A demo officer lets judges use the complete protected flow immediately.
    # Replace these environment values before public deployment.
    default_email = os.environ.get("GOVERNMENT_DEMO_EMAIL", "officer@tnmobility.gov.in")
    default_password = os.environ.get("GOVERNMENT_DEMO_PASSWORD", "govdemo2026")
    if not cur.execute("SELECT 1 FROM government_users WHERE email=?", (default_email,)).fetchone():
        cur.execute("INSERT INTO government_users(name,email,password_hash,role,is_approved,created_at) VALUES(?,?,?,?,?,?)",
                    ("Demo Transport Officer", default_email, generate_password_hash(default_password), "officer", 1, datetime.now()))

    # Bus GPS location table
    cur.execute('''
    CREATE TABLE IF NOT EXISTS bus_location(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        bus_no TEXT,
        lat REAL,
        lon REAL,
        time DATETIME
    )
    ''')
    cur.execute('''
    CREATE TABLE IF NOT EXISTS feedback(
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        name TEXT,
        gender TEXT,
        location TEXT,
        rating INTEGER,
        comment TEXT,
        created_at DATETIME
    )
    ''')
    con.commit()
    con.close()

init_db()


def require_government(view):
    """Restrict operational screens and APIs to approved government accounts."""
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not session.get("government_user"):
            if request.path.startswith("/government/api"):
                return jsonify({"error": "Government login required"}), 401
            return redirect(url_for("government_login"))
        return view(*args, **kwargs)
    return wrapped


def _capacity_for_bus(bus_type):
    return 45 if (bus_type or "").lower() == "deluxe" else 55


def _risk_for_percentage(occupancy):
    if occupancy >= 95:
        return "critical"
    if occupancy >= 75:
        return "high"
    if occupancy >= 50:
        return "moderate"
    return "normal"


def _demo_passenger_count(bus_no, capacity):
    """Deterministic fallback keeps the hackathon dashboard demonstrable before cameras report."""
    return int(capacity * (35 + sum(ord(char) for char in bus_no) % 61) / 100)


def _government_bus_snapshot():
    con = sqlite3.connect("track.db")
    con.row_factory = sqlite3.Row
    cur = con.cursor()
    buses = cur.execute("SELECT bus_no, type, start_location, stops, destination FROM buses GROUP BY bus_no ORDER BY bus_no").fetchall()
    snapshots = []
    for bus in buses:
        bus_no = bus["bus_no"]
        capacity = _capacity_for_bus(bus["type"])
        observation = cur.execute("SELECT passenger_count, observed_at FROM crowd_observation WHERE bus_no=? ORDER BY id DESC LIMIT 1", (bus_no,)).fetchone()
        recent = cur.execute("SELECT passenger_count FROM crowd_observation WHERE bus_no=? ORDER BY id DESC LIMIT 3", (bus_no,)).fetchall()
        current = observation["passenger_count"] if observation else bus_crowd_data.get(bus_no, {}).get("passenger_count")
        source = "live" if current is not None else "demo"
        current = int(current if current is not None else _demo_passenger_count(bus_no, capacity))
        growth = 0
        if len(recent) >= 2:
            growth = max(-2, min(5, recent[0]["passenger_count"] - recent[-1]["passenger_count"]))
        elif source == "demo":
            growth = 1 + sum(ord(char) for char in bus_no) % 4
        forecasts = [max(0, current + growth * step) for step in (1, 2, 3)]
        occupancy = round(current / capacity * 100)
        stops = json.loads(bus["stops"] or "[]")
        latest_location = cur.execute("SELECT lat,lon FROM bus_location WHERE bus_no=? ORDER BY id DESC LIMIT 1", (bus_no,)).fetchone()
        point = latest_location or (stops[len(stops)//2] if stops else None)
        snapshots.append({
            "bus_no": bus_no, "type": bus["type"], "start": bus["start_location"], "destination": bus["destination"],
            "location_name": (stops[len(stops)//2].get("name") if stops else bus["start_location"]),
            "lat": float(point["lat"]) if point and point["lat"] else None,
            "lon": float(point["lon"]) if point and point["lon"] else None,
            "passengers": current, "capacity": capacity, "occupancy": occupancy,
            "forecast_5": forecasts[0], "forecast_10": forecasts[1], "forecast_15": forecasts[2],
            "risk": _risk_for_percentage(max(occupancy, round(forecasts[1] / capacity * 100))),
            "source": source, "updated_at": observation["observed_at"] if observation else None
        })
    con.close()
    return snapshots

# =========================
# HOME PAGE
# =========================

@app.route("/")
def home():
    return render_template("index.html")


# =========================
# DRIVER PAGE
# =========================

@app.route("/driver")
def driver():
    return render_template("driver.html")


@app.route("/start_count", methods=["POST"])
def start_count():
    bus_no = (request.get_json(silent=True) or {}).get("bus_no")
    # A new driver camera session must not inherit stale occluded tracks.
    if bus_no:
        with track_lock:
            bus_person_tracks.pop(bus_no, None)
    return jsonify({"status": "ready", "message": "Send frames to /update_occupancy."})

@app.route("/stop_count", methods=["POST"])
def stop_count():
    bus_no = (request.get_json(silent=True) or {}).get("bus_no")
    if bus_no:
        with track_lock:
            bus_person_tracks.pop(bus_no, None)
    return jsonify({"status": "stopped", "message": "Counting stopped."})

@app.route("/get_count", methods=["GET"])
def get_count():
    bus_no = request.args.get("bus_no", "unknown")
    if bus_no in bus_crowd_data:
        data = bus_crowd_data[bus_no]
        return jsonify({"count": data["passenger_count"], "status": data["status"]})
    return jsonify({"count": 0, "status": "Unknown"})

# =========================
# ADMIN PAGE
# =========================

@app.route("/admin")
@require_government
def admin():
    return render_template("admin.html")


# =========================
# GOVERNMENT OPERATIONS PORTAL
# =========================

@app.route("/government/login", methods=["GET", "POST"])
def government_login():
    if session.get("government_user"):
        return redirect(url_for("government_dashboard"))
    error = None
    if request.method == "POST":
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        con = sqlite3.connect("track.db")
        con.row_factory = sqlite3.Row
        user = con.execute("SELECT * FROM government_users WHERE email=?", (email,)).fetchone()
        con.close()
        if user and user["is_approved"] and check_password_hash(user["password_hash"], password):
            session["government_user"] = {"email": user["email"], "name": user["name"], "role": user["role"]}
            return redirect(url_for("government_dashboard"))
        error = "Invalid credentials or this account has not been approved."
    return render_template("government_login.html", error=error)


@app.route("/government/register", methods=["POST"])
def government_register():
    """Controlled account creation: an organisation-issued access code is required."""
    data = request.get_json(silent=True) or request.form
    access_code = data.get("access_code", "")
    required_code = os.environ.get("GOVERNMENT_ACCESS_CODE", "TNGOV-2026")
    if access_code != required_code:
        return jsonify({"error": "An organisation access code is required."}), 403
    name = data.get("name", "").strip()
    email = data.get("email", "").strip().lower()
    password = data.get("password", "")
    if not name or "@" not in email or len(password) < 8:
        return jsonify({"error": "Provide a name, valid email, and a password of at least 8 characters."}), 400
    try:
        con = sqlite3.connect("track.db")
        con.execute("INSERT INTO government_users(name,email,password_hash,role,is_approved,created_at) VALUES(?,?,?,?,?,?)",
                    (name, email, generate_password_hash(password), "officer", 1, datetime.now()))
        con.commit()
        con.close()
    except sqlite3.IntegrityError:
        return jsonify({"error": "An account already exists for this email."}), 409
    return jsonify({"message": "Government account created. You can now sign in."}), 201


@app.route("/government/logout", methods=["POST"])
def government_logout():
    session.pop("government_user", None)
    return jsonify({"message": "Signed out"})


@app.route("/government")
@require_government
def government_dashboard():
    return render_template("government_dashboard.html", officer=session["government_user"])


@app.route("/government/api/dashboard")
@require_government
def government_dashboard_data():
    buses = _government_bus_snapshot()
    risk_counts = {risk: sum(1 for bus in buses if bus["risk"] == risk) for risk in ("normal", "moderate", "high", "critical")}
    alerts = []
    for bus in buses:
        predicted_occupancy = round(bus["forecast_10"] / bus["capacity"] * 100)
        if bus["risk"] in ("high", "critical"):
            alerts.append({
                "bus_no": bus["bus_no"], "location": bus["location_name"], "current_occupancy": bus["occupancy"],
                "predicted_occupancy": predicted_occupancy,
                "severity": bus["risk"],
                "recommendation": "Deploy an additional bus" if bus["risk"] == "critical" else "Monitor and notify passengers"
            })
    alerts.sort(key=lambda item: item["predicted_occupancy"], reverse=True)
    return jsonify({
        "generated_at": datetime.now().isoformat(), "demo_mode": any(bus["source"] == "demo" for bus in buses),
        "kpis": {"total": len(buses), "active": len(buses), "passengers": sum(bus["passengers"] for bus in buses), **risk_counts},
        "buses": buses, "alerts": alerts[:6]
    })


@app.route("/government/api/analytics")
@require_government
def government_analytics():
    buses = _government_bus_snapshot()
    # Twelve time buckets; live observations are used when present, otherwise a clear demo-shaped baseline is returned.
    con = sqlite3.connect("track.db")
    rows = con.execute("SELECT strftime('%H:00', observed_at) as hour, SUM(passenger_count) as passengers FROM crowd_observation WHERE observed_at >= datetime('now','-1 day') GROUP BY hour ORDER BY hour").fetchall()
    con.close()
    if rows:
        volume = [{"time": row[0], "passengers": row[1]} for row in rows]
        source = "live"
    else:
        base = max(40, sum(bus["passengers"] for bus in buses) // max(1, len(buses)))
        volume = [{"time": f"{hour:02}:00", "passengers": base * factor} for hour, factor in zip(range(7, 19), [1, 2, 4, 7, 8, 6, 5, 4, 5, 6, 4, 2])]
        source = "demo"
    congested = sorted(buses, key=lambda bus: bus["forecast_10"] / bus["capacity"], reverse=True)[:5]
    return jsonify({"volume": volume, "congested": congested, "source": source})


@app.route("/government/api/actions", methods=["POST"])
@require_government
def government_take_action():
    data = request.get_json(silent=True) or {}
    bus_no = data.get("bus_no", "").strip()
    action = data.get("action", "Deploy additional bus").strip()
    notes = data.get("notes", "").strip()
    if not bus_no:
        return jsonify({"error": "Bus number is required."}), 400
    con = sqlite3.connect("track.db")
    con.execute("INSERT INTO operational_actions(bus_no,action,notes,officer_email,created_at) VALUES(?,?,?,?,?)",
                (bus_no, action, notes, session["government_user"]["email"], datetime.now()))
    con.commit()
    con.close()
    return jsonify({"message": f"Action recorded for Bus {bus_no}.", "bus_no": bus_no, "action": action})


# =========================
# ADD BUS ROUTE (ADMIN)
# =========================

@app.route("/add_bus", methods=["POST"])
@require_government
def add_bus():

    data = request.json

    type = data["type"]
    bus_no = data["busNo"]
    start = data["start"]
    stops = json.dumps(data["stops"])
    destination = data["destination"]

    con = sqlite3.connect("track.db")
    cur = con.cursor()

    cur.execute('''
    INSERT INTO buses(type,bus_no,start_location,stops,destination)
    VALUES(?,?,?,?,?)
    ''',(type,bus_no,start,stops,destination))

    con.commit()
    con.close()

    return jsonify({"message":"Bus added successfully"})


# =========================
# GET ALL BUSES
# =========================

@app.route("/buses")
def get_buses():

    con = sqlite3.connect("track.db")
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    buses = cur.execute("SELECT * FROM buses").fetchall()

    result = []

    for bus in buses:
        result.append({
            "bus_no": bus["bus_no"],
            "type": bus["type"],
            "start": bus["start_location"],
            "stops": json.loads(bus["stops"]),
            "destination": bus["destination"]
        })

    con.close()

    return jsonify(result)


# =========================
# SEARCH BUS BY ROUTE
# =========================

@app.route("/search_bus", methods=["POST"])
def search_bus():

    data = request.json
    bus_no = data.get("bus_no")
    start = data.get("start")
    destination = data.get("destination")

    con = sqlite3.connect("track.db")
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    buses = cur.execute("SELECT * FROM buses").fetchall()

    matched = []

    for bus in buses:

        stops = json.loads(bus["stops"])

        route = [bus["start_location"]]

        for s in stops:
            route.append(s["name"])

        route.append(bus["destination"])

        # Search by bus number
        if bus_no and bus_no.lower() in bus["bus_no"].lower():
            matched.append({
                "bus_no": bus["bus_no"],
                "type": bus["type"],
                "start": bus["start_location"],
                "destination": bus["destination"]
            })
            continue

        # Search by destination
        if destination and destination in route:
            matched.append({
                "bus_no": bus["bus_no"],
                "type": bus["type"],
                "start": bus["start_location"],
                "destination": bus["destination"]
            })
            continue

        # Search by start and destination
        if start and destination:
            if start in route and destination in route:
                if route.index(start) < route.index(destination):
                    matched.append({
                        "bus_no": bus["bus_no"],
                        "type": bus["type"],
                        "start": bus["start_location"],
                        "destination": bus["destination"]
                    })

    con.close()

    return jsonify(matched)


@app.route("/register_driver_bus", methods=["POST"])
def register_driver_bus():
    """Let a driver publish the route that makes their live count searchable."""
    data = request.get_json(silent=True) or {}
    bus_no = (data.get("bus_no") or "").strip()
    start = (data.get("start") or "").strip()
    destination = (data.get("destination") or "").strip()
    if not bus_no or not start or not destination:
        return jsonify({"error": "Bus number, start, and destination are required."}), 400
    if start.casefold() == destination.casefold():
        return jsonify({"error": "Start and destination must be different."}), 400

    con = sqlite3.connect("track.db")
    cur = con.cursor()
    row = cur.execute("SELECT id FROM buses WHERE lower(bus_no)=lower(?) ORDER BY id DESC LIMIT 1", (bus_no,)).fetchone()
    if row:
        # Keep existing stop details, but allow drivers to correct endpoints.
        cur.execute("UPDATE buses SET start_location=?, destination=? WHERE id=?", (start, destination, row[0]))
    else:
        cur.execute(
            "INSERT INTO buses(type,bus_no,start_location,stops,destination) VALUES(?,?,?,?,?)",
            ("MTC", bus_no, start, json.dumps([]), destination)
        )
    con.commit()
    con.close()
    return jsonify({"status": "saved", "bus_no": bus_no, "start": start, "destination": destination})


def _route_names(bus):
    """Return a normalized, ordered route for one bus database row."""
    stops = json.loads(bus["stops"] or "[]")
    return [bus["start_location"], *[stop["name"] for stop in stops], bus["destination"]]


def _latest_crowd_for_bus(bus_no):
    """Prefer a current live driver reading; otherwise report no live value."""
    live = bus_crowd_data.get(bus_no)
    if live is not None:
        count = int(live["passenger_count"])
        return count, _crowd_status_from_count(count), "live"
    return None, "Unknown", "unavailable"


@app.route("/suggest_bus", methods=["POST"])
def suggest_bus():
    """Rank buses covering a requested trip by their current passenger count."""
    data = request.get_json(silent=True) or {}
    requested = (data.get("requested_bus_no") or "").strip()
    start = (data.get("start") or "").strip()
    destination = (data.get("destination") or "").strip()

    con = sqlite3.connect("track.db")
    con.row_factory = sqlite3.Row
    buses = con.execute("SELECT bus_no, type, start_location, stops, destination FROM buses").fetchall()
    con.close()

    requested_bus = next((bus for bus in buses if bus["bus_no"].lower() == requested.lower()), None)
    # A passenger searching by bus number may have an automatically filled
    # current-location field, but no destination.  That should not prevent a
    # same-destination recommendation.  Use strict directional matching only
    # when the passenger explicitly provides both endpoints.
    if requested_bus and not destination:
        destination = requested_bus["destination"]
        start = ""

    start_key, destination_key = start.casefold(), destination.casefold()
    candidates = []
    for bus in buses:
        route = _route_names(bus)
        route_keys = [name.casefold() for name in route]
        if start_key and destination_key:
            if start_key not in route_keys or destination_key not in route_keys:
                continue
            if route_keys.index(start_key) >= route_keys.index(destination_key):
                continue
        elif destination_key and destination_key not in route_keys:
            continue
        elif start_key and start_key not in route_keys:
            continue
        elif requested and bus["bus_no"].lower() != requested.lower():
            # Do not claim unrelated buses are alternatives when no route data
            # is available for the requested bus.
            continue

        count, status, source = _latest_crowd_for_bus(bus["bus_no"])
        candidates.append({
            "bus_no": bus["bus_no"], "type": bus["type"],
            "passenger_count": count, "status": status, "source": source
        })

    # Live readings first, then the lowest passenger count.  Unknown buses are
    # displayed but are never recommended over a bus with a real live reading.
    candidates.sort(key=lambda item: (item["passenger_count"] is None,
                                      item["passenger_count"] if item["passenger_count"] is not None else float("inf"),
                                      item["bus_no"]))

    recommended = next((item for item in candidates if item["passenger_count"] is not None), None)
    if not candidates:
        reason = "No buses were found that serve this route in the selected direction."
    elif not recommended:
        reason = "Matching buses were found, but none is currently sending a live crowd count."
    elif requested and recommended["bus_no"].casefold() != requested.casefold():
        reason = (f"Choose Bus {recommended['bus_no']} — it has {recommended['passenger_count']} passengers "
                  f"({recommended['status']}) and is the least crowded bus on this route.")
    else:
        reason = (f"Bus {recommended['bus_no']} is currently the least crowded live option: "
                  f"{recommended['passenger_count']} passengers ({recommended['status']}).")

    return jsonify({
        "requested_bus": requested or None,
        "start": start or None,
        "destination": destination or None,
        "recommended_bus": recommended["bus_no"] if recommended else None,
        "reason": reason,
        "candidates": candidates
    })


# =========================
# UPDATE BUS GPS LOCATION
# =========================

@app.route("/update_location", methods=["POST"])
def update_location():

    data = request.json

    bus_no = data["bus_no"]
    iow  = float(data["lat"])
    lon = float(data["lon"])

    con = sqlite3.connect("track.db")
    cur = con.cursor()

    cur.execute('''
    INSERT INTO bus_location(bus_no,lat,lon,time)
    VALUES(?,?,?,?)
    ''',(bus_no,lat,lon,datetime.now()))

    con.commit()
    con.close()

    return jsonify({"status":"location updated"})


# =========================
# GET LIVE BUS LOCATION
# =========================

@app.route("/bus_location/<bus_no>")
def bus_location(bus_no):

    con = sqlite3.connect("track.db")
    cur = con.cursor()

    cur.execute("""
    SELECT lat,lon FROM bus_location
    WHERE bus_no=?
    ORDER BY id DESC
    LIMIT 1
    """,(bus_no,))

    row = cur.fetchone()

    con.close()

    if row:
        return jsonify({
            "lat":row[0],
            "lon":row[1]
        })
    else:
        return jsonify({"error":"No location found"})
# @app.route("/bus/<bus_no>")
# def bus_details(bus_no):

#     con = sqlite3.connect("track.db")
#     con.row_factory = sqlite3.Row
#     cur = con.cursor()

#     bus = cur.execute(
#         "SELECT * FROM buses WHERE bus_no=?",
#         (bus_no,)
#     ).fetchone()

#     con.close()

#     if bus:

#         return render_template(
#             "bus_details.html",
#             bus_no=bus["bus_no"],
#             type=bus["type"],
#             start=bus["start_location"],
#             stops=json.loads(bus["stops"]),
#             destination=bus["destination"]
#         )

#     return "Bus not found"

# ✅ KEEP ONLY THIS — delete the other @app.route("/bus/<bus_no>")
@app.route("/bus/<bus_no>")
def bus_details(bus_no):

    con = sqlite3.connect("track.db")
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    bus = cur.execute(
        "SELECT * FROM buses WHERE bus_no=?",
        (bus_no,)
    ).fetchone()

    con.close()

    if bus:
        return render_template(        # ← add return
            "bus_track.html",          # ← your actual template filename
            bus_no=bus["bus_no"],
            type=bus["type"],
            start=bus["start_location"],
            stops=json.loads(bus["stops"]),   # ← pass as list, NOT json.dumps
            destination=bus["destination"]
        )

    return "Bus not found"

# @app.route("/nearest_stop", methods=["POST"])
# def nearest_stop():

#     data = request.json
#     user_lat = float(data["lat"])
#     user_lon = float(data["lon"])

#     con = sqlite3.connect("track.db")
#     con.row_factory = sqlite3.Row
#     cur = con.cursor()

#     buses = cur.execute("SELECT * FROM buses").fetchall()

#     nearest_stop = None
#     nearest_bus = None
#     min_distance = 999999

#     for bus in buses:

#         stops = json.loads(bus["stops"])

#         for s in stops:

#             stop_lat = float(s["lat"])
#             stop_lon = float(s["lon"])

#             # Haversine distance
#             R = 6371

#             dlat = math.radians(stop_lat - user_lat)
#             dlon = math.radians(stop_lon - user_lon)

#             a = math.sin(dlat/2)**2 + math.cos(math.radians(user_lat)) * math.cos(math.radians(stop_lat)) * math.sin(dlon/2)**2
#             c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

#             distance = R * c

#             if distance < min_distance:
#                 min_distance = distance
#                 nearest_stop = s["name"]
#                 nearest_bus = bus["bus_no"]
    
          

#     con.close()

#     if nearest_stop:

#         return jsonify({
#             "bus_no": nearest_bus,
#             "stop": nearest_stop,
#             "distance_km": round(min_distance, 2)
#         })

#     else:
#         return jsonify({
#             "error": "No stops found"
#         })

@app.route("/nearest_stop", methods=["POST"])
def nearest_stop():
    user_start_lat = float(request.args.get("start_lat"))
    user_start_lon = float(request.args.get("start_lon"))
    user_dest_lat = float(request.args.get("dest_lat"))
    user_dest_lon = float(request.args.get("dest_lon"))

    con = sqlite3.connect("track.db")
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    buses = cur.execute("SELECT * FROM buses").fetchall()
    result = []

    R = 6371  # Earth radius

    def haversine(lat1, lon1, lat2, lon2):
        lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = math.sin(dlat/2)**2 + math.cos(lat1)*math.cos(lat2)*math.sin(dlon/2)**2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))
        return R * c

    for bus in buses:
        stops = json.loads(bus["stops"])

        # Find closest stop to start
        start_distances = [haversine(user_start_lat, user_start_lon, s["lat"], s["lon"]) for s in stops]
        end_distances = [haversine(user_dest_lat, user_dest_lon, s["lat"], s["lon"]) for s in stops]

        start_idx = start_distances.index(min(start_distances))
        end_idx = end_distances.index(min(end_distances))

        # Ensure correct direction
        if start_idx > end_idx:
            start_idx, end_idx = end_idx, start_idx

        # Consider only stops along the route from start to destination
        segment_stops = stops[start_idx:end_idx+1]

        # Find nearest stop along this segment to the user's starting point
        nearest_stop = min(
            segment_stops,
            key=lambda s: haversine(user_start_lat, user_start_lon, s["lat"], s["lon"])
        )

        result.append({
            "bus_no": bus["bus_no"],
            "nearest_stop": {
                "name": nearest_stop["name"],
                "lat": nearest_stop["lat"],
                "lon": nearest_stop["lon"],
                "distance_km": round(haversine(user_start_lat, user_start_lon, nearest_stop["lat"], nearest_stop["lon"]), 4)
            }
        })

    con.close()
    return jsonify(result)

@app.route("/route_suggestions", methods=["POST"])
def route_suggestions():

    data = request.json

    user_lat = float(data["lat"])
    user_lon = float(data["lon"])
    destination = data["destination"]

    con = sqlite3.connect("track.db")
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    buses = cur.execute("SELECT * FROM buses").fetchall()

    fastest = None
    cheapest = None

    min_time = 999999
    min_cost = 999999

    for bus in buses:

        stops = json.loads(bus["stops"])

        for s in stops:

            stop_lat = float(s["lat"])
            stop_lon = float(s["lon"])

            # distance calculation
            R = 6371

            dlat = math.radians(stop_lat - user_lat)
            dlon = math.radians(stop_lon - user_lon)

            a = math.sin(dlat/2)**2 + math.cos(math.radians(user_lat)) * math.cos(math.radians(stop_lat)) * math.sin(dlon/2)**2
            c = 2 * math.atan2(math.sqrt(a), math.sqrt(1-a))

            distance = R * c

            # assume bus speed 30km/h
            time_minutes = (distance / 30) * 60

            # assume ₹5 per km
            cost = distance * 5

            if time_minutes < min_time:
                min_time = time_minutes
                fastest = {
                    "bus": bus["bus_no"],
                    "time": round(time_minutes)
                }

            if cost < min_cost:
                min_cost = cost
                cheapest = {
                    "bus": bus["bus_no"],
                    "cost": round(cost)
                }

    con.close()

    return jsonify({
        "fastest": fastest,
        "cheapest": cheapest
    })
# @app.route("/plan_trip", methods=["POST"])
# def plan_trip():

#     data = request.json

#     start = data["start"].strip().lower()
#     destination = data["destination"].strip().lower()

#     con = sqlite3.connect("track.db")
#     con.row_factory = sqlite3.Row
#     cur = con.cursor()

#     buses = cur.execute("SELECT * FROM buses").fetchall()

#     direct_routes = []
#     transfer_routes = []

#     # Convert buses to route lists
#     routes = []

#     for bus in buses:

#         stops = json.loads(bus["stops"])

#         route = [bus["start_location"].lower()]

#         for s in stops:
#             route.append(s["name"].lower())

#         route.append(bus["destination"].lower())

#         routes.append({
#             "bus": bus["bus_no"],
#             "route": route
#         })

#     # DIRECT BUS
#     for r in routes:

#         if start in r["route"] and destination in r["route"]:

#             if r["route"].index(start) < r["route"].index(destination):

#                 direct_routes.append({
#                     "bus": r["bus"]
#                 })

#     # TRANSFER BUS
#     for r1 in routes:

#         if start in r1["route"]:

#             for transfer in r1["route"]:

#                 for r2 in routes:

#                     if transfer in r2["route"] and destination in r2["route"]:

#                         if r2["route"].index(transfer) < r2["route"].index(destination):

#                             transfer_routes.append({
#                                 "bus1": r1["bus"],
#                                 "bus2": r2["bus"],
#                                 "transfer": transfer
#                             })

#     con.close()

#     return jsonify({
#         "direct": direct_routes,
#         "transfer": transfer_routes
#     })
# @app.route("/ai_chat", methods=["POST"])
# def ai_chat():

#     data=request.json
#     message=data["message"]

#     con=sqlite3.connect("track.db")
#     con.row_factory=sqlite3.Row
#     cur=con.cursor()

#     buses=cur.execute("SELECT * FROM buses").fetchall()

#     routes=[]

#     for bus in buses:

#         stops=json.loads(bus["stops"])

#         route=[bus["start_location"]]

#         for s in stops:
#             route.append(s["name"])

#         route.append(bus["destination"])

#         routes.append({
#             "bus":bus["bus_no"],
#             "route":route
#         })

#     prompt=f"""
# You are a bus travel assistant.

# Bus routes:
# {routes}

# User question:
# {message}

# Explain how the user can travel using buses.
# If no direct bus exists suggest nearest stop and transfer.
# """

#     response=ollama.chat(
#         model="phi3",
#         messages=[{"role":"user","content":prompt}]
#     )

#     return jsonify({
#         "reply":response["message"]["content"]
#     })
# @app.route("/ai_page")
# def ai_page():

#     message = request.args.get("message")

#     con = sqlite3.connect("track.db")
#     con.row_factory = sqlite3.Row
#     cur = con.cursor()

#     buses = cur.execute("SELECT * FROM buses").fetchall()

#     routes = []

#     for bus in buses:

#         stops = json.loads(bus["stops"])

#         route = [bus["start_location"]]

#         for s in stops:
#             route.append(s["name"])

#         route.append(bus["destination"])

#         routes.append({
#             "bus": bus["bus_no"],
#             "route": route
#         })

#     prompt=f"""
# You are a smart bus assistant.

# Bus routes:
# {routes}

# User question:
# {message}

# Explain clearly how the user can travel.
# If no direct bus exists suggest transfer buses.
# """

#     response = ollama.chat(
#         model="phi3",
#         messages=[{"role":"user","content":prompt}]
#     )

#     answer = response["message"]["content"]

#     return render_template(
#         "ai.html",
#         question=message,
#         answer=answer

#     )


# @app.route("/askAi", methods=["POST"])
# def askAi():

#     data = request.json
#     message = data["message"]

#     con = sqlite3.connect("track.db")
#     con.row_factory = sqlite3.Row
#     cur = con.cursor()

#     buses = cur.execute("SELECT * FROM buses").fetchall()

#     routes = []

#     for bus in buses:

#         stops = json.loads(bus["stops"])

#         route = [bus["start_location"]]

#         for s in stops:
#             route.append(s["name"])

#         route.append(bus["destination"])

#         routes.append({
#             "bus": bus["bus_no"],
#             "route": route
#         })

#     prompt = f"""
# You are a smart bus assistant.

# Bus routes:
# {routes}

# User question:
# {message}

# Explain clearly how the user can travel.
# If no direct bus exists suggest transfer buses.
# """

#     response = model.generate_content(prompt)

#     return jsonify({
#         "reply": response.text
#     })


# def text_to_speech(text):
#     client = texttospeech.TextToSpeechClient()

#     synthesis_input = texttospeech.SynthesisInput(text=text)

#     voice = texttospeech.VoiceSelectionParams(
#         language_code="en-IN",
#         name="en-IN-Wavenet-D"   # 🔥 natural voice
#     )

#     audio_config = texttospeech.AudioConfig(
#         audio_encoding=texttospeech.AudioEncoding.MP3
#     )

#     response = client.synthesize_speech(
#         input=synthesis_input,
#         voice=voice,
#         audio_config=audio_config
#     )

#     return base64.b64encode(response.audio_content).decode("utf-8")
@app.route("/askAi", methods=["POST"])
def askAi():

    data = request.json
    message = data.get("message","")

    con = sqlite3.connect("track.db")
    con.row_factory = sqlite3.Row
    cur = con.cursor()

    buses = cur.execute("SELECT * FROM buses").fetchall()

    routes = []

    for bus in buses:

        stops = json.loads(bus["stops"])

        route = [bus["start_location"]]

        for s in stops:
            route.append(s["name"])

        route.append(bus["destination"])

        routes.append({
            "bus": bus["bus_no"],
            "route": route
        })

    prompt = f"""
You are a smart bus assistant.

Bus routes:
{routes}

User question:
{message}

Give a SHORT and CLEAR answer.

Rules:
- No long explanations
- No extra details
- Be direct and simple
- Use bullet points if needed

Output format (STRICTLY follow this):
🚌 Bus Option 1
Bus No: <bus number>
Route: <From> → <To>
'\\n\\n'
Stops: <stop1 → stop2 → stop3 → ...>
'\\n\\n'

🚌 Bus Option 2
Bus No: <bus number>
Route: <From> → <To>
Stops: <stop1 → stop2 → ...>
(blank line)

🚌 Bus Option 3
Bus No: <bus number>
Route: <From> → <To>
Stops: <...>

(continue for all buses)

🔁 If transfer required:
Transfer at: <stop name>

   1️⃣ Bus No: <bus number>
   Route: <From> → <To>

   2️⃣ Bus No: <bus number>
   Route: <From> → <To>

Important:
- Do NOT limit number of buses
- Show all matching buses
- Keep stops minimal (only important stops)
- Maintain clean spacing between options
- No extra explanation text

If no route found:
❌ No direct or simple route available

"""

    try:

        response = gemini_model.generate_content(prompt)

        reply = response.text if response.text else "I couldn't generate a response."

    except Exception as e:
        reply = "AI error: " + str(e)
     

    return jsonify({
        "reply": reply,

    })    
    
 
yolo_model = YOLO("yolov8n.pt") if YOLO else None

@app.route("/update_occupancy", methods=["POST"])
def update_occupancy():
    try:
        if not yolo_model or cv2 is None or np is None:
            return jsonify({"error": "Camera dependencies are not installed. Run: python -m pip install -r requirements.txt", "passenger_count": 0, "status": "Error"}), 503
        if 'image' not in request.files:
            return jsonify({"error": "No image uploaded"}), 400

        bus_no = request.form.get("bus_no", "unknown")
        file = request.files['image']

        # Convert image to OpenCV format
        img_bytes = file.read()
        nparr = np.frombuffer(img_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

        if img is None:
            return jsonify({"error": "Could not decode image"}), 400

        # Run YOLO inference
        results = yolo_model.predict(
            source=img,
            classes=[0],
            conf=0.20,
            iou=0.40,
            imgsz=640,
            device="cpu",
            verbose=False
        )

        boxes = results[0].boxes
        frame_height, frame_width = img.shape[:2]
        detections = []
        if boxes is not None:
            for box, confidence in zip(boxes.xyxy.cpu().tolist(), boxes.conf.cpu().tolist()):
                x1, y1, x2, y2 = box
                detections.append({
                    "x1": max(0, x1), "y1": max(0, y1),
                    "x2": min(frame_width, x2), "y2": min(frame_height, y2),
                    "confidence": round(float(confidence), 2)
                })

        visible_tracks, passenger_count, occluded_count = _update_person_tracks(bus_no, detections)
        tracked_boxes = [{
            "track_id": track["track_id"],
            "x1": round(track["x1"] / frame_width, 5), "y1": round(track["y1"] / frame_height, 5),
            "x2": round(track["x2"] / frame_width, 5), "y2": round(track["y2"] / frame_height, 5),
            "confidence": track["confidence"]
        } for track in visible_tracks]

        if passenger_count <= 15:
            status = "Low"
        elif passenger_count <= 30:
            status = "Medium"
        else:
            status = "High / Crowded"

        bus_crowd_data[bus_no] = {
            "passenger_count": passenger_count,
            "status": status
        }
        # Store each real camera reading for forecasts and historical analytics.
        con = sqlite3.connect("track.db")
        bus_type = con.execute("SELECT type FROM buses WHERE bus_no=? LIMIT 1", (bus_no,)).fetchone()
        capacity = _capacity_for_bus(bus_type[0] if bus_type else "MTC")
        con.execute("INSERT INTO crowd_observation(bus_no,passenger_count,capacity,observed_at) VALUES(?,?,?,?)",
                    (bus_no, passenger_count, capacity, datetime.now()))
        con.commit()
        con.close()

        return jsonify({
            "bus_no": bus_no,
            "passenger_count": passenger_count,
            "status": status,
            "boxes": tracked_boxes,
            "visible_count": len(visible_tracks),
            "occluded_count": occluded_count,
            "tracking_grace_frames": TRACK_MAX_MISSED_FRAMES
        })

    except Exception as e:
        # Always return JSON, never HTML
        return jsonify({"error": str(e), "passenger_count": 0, "status": "Error"}), 500


@app.route("/bus_status/<bus_no>")
def bus_status(bus_no):
        if bus_no in bus_crowd_data:
            return jsonify(bus_crowd_data[bus_no])
        return jsonify({
    "passenger_count": 0,
    "status": "Unknown"
    })
 
 
@app.route("/plan_trip", methods=["POST"])
def plan_trip():
    import sqlite3, json, math
    from flask import request, jsonify

    # ---- HAVERSINE FUNCTION ----
    def haversine(lat1, lon1, lat2, lon2):
        R = 6371  # km
        dlat = math.radians(lat2 - lat1)
        dlon = math.radians(lon2 - lon1)
        a = math.sin(dlat/2)**2 + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon/2)**2
        c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
        return R * c

    # ---- FARE FUNCTION ----
    def calculate_fare(distance, bus_type):
        distance = float(distance or 0)
        bus_type = (bus_type or "ordinary").lower()

        if bus_type == "ordinary":
            rate = 5
        elif bus_type == "express":
            rate = 8
        else:
            rate = 6

        return round(distance * rate)

    # ---- INPUT ----
    data = request.json
    start = data["start"].strip().lower()
    destination = data["destination"].strip().lower()

    # ---- DB ----
    con = sqlite3.connect("track.db")
    con.row_factory = sqlite3.Row
    cur = con.cursor()
    buses = cur.execute("SELECT * FROM buses").fetchall()

    direct_routes = []
    transfer_routes = []
    routes = []

    # ---- PREPARE ROUTES ----
    for bus in buses:
        stops = json.loads(bus["stops"])

        all_stops = (
            [{"name": bus["start_location"], "lat": stops[0]["lat"] if stops else 0, "lon": stops[0]["lon"] if stops else 0}]
            + stops +
            [{"name": bus["destination"], "lat": stops[-1]["lat"] if stops else 0, "lon": stops[-1]["lon"] if stops else 0}]
        )

        route_names = [s["name"].strip().lower() for s in all_stops]

        routes.append({
            "bus": bus["bus_no"],
            "type": bus["type"],
            "route": route_names,
            "all_stops": all_stops
        })

    # =========================
    # 🚍 DIRECT BUS
    # =========================
    for r in routes:
        if start in r["route"] and destination in r["route"]:
            si = r["route"].index(start)
            di = r["route"].index(destination)

            if si < di:
                segment = r["all_stops"][si:di+1]

                total_km = 0.0
                for i in range(len(segment)-1):
                    a, b = segment[i], segment[i+1]
                    try:
                        total_km += haversine(float(a["lat"]), float(a["lon"]),
                                              float(b["lat"]), float(b["lon"]))
                    except:
                        pass

                fare = calculate_fare(total_km, r["type"])
                est_mins = round((total_km / 30) * 60)

                # direct_routes.append({
                #     "bus": r["bus"],
                #     "type": r["type"],
                #     "distance": round(total_km, 2),
                #     "fare": fare,
                #     "est_mins": est_mins,
                #     "from": r["all_stops"][si]["name"],
                #     "to": r["all_stops"][di]["name"]
                # })
                direct_routes.append({
                    "bus": r["bus"],
                    "distance": total_km,
                    "fare": round(total_km * 1),   # ₹1 per km (as you wanted earlier)
                    "est_mins": est_mins
                    })

    # =========================
    # 🔁 TRANSFER BUS
    # =========================
    for r1 in routes:
        if start not in r1["route"]:
            continue

        si1 = r1["route"].index(start)

        for transfer_name in r1["route"][si1:]:
            for r2 in routes:

                if r1["bus"] == r2["bus"]:
                    continue

                if transfer_name not in r2["route"] or destination not in r2["route"]:
                    continue

                ti2 = r2["route"].index(transfer_name)
                di2 = r2["route"].index(destination)

                if ti2 >= di2:
                    continue

                # ---- LEG 1 ----
                segment1 = r1["all_stops"][si1 : r1["route"].index(transfer_name)+1]
                dist1 = 0.0

                for i in range(len(segment1)-1):
                    a, b = segment1[i], segment1[i+1]
                    try:
                        dist1 += haversine(float(a["lat"]), float(a["lon"]),
                                           float(b["lat"]), float(b["lon"]))
                    except:
                        pass

                fare1 = calculate_fare(dist1, r1["type"])

                # ---- LEG 2 ----
                segment2 = r2["all_stops"][ti2 : di2+1]
                dist2 = 0.0

                for i in range(len(segment2)-1):
                    a, b = segment2[i], segment2[i+1]
                    try:
                        dist2 += haversine(float(a["lat"]), float(a["lon"]),
                                           float(b["lat"]), float(b["lon"]))
                    except:
                        pass

                fare2 = calculate_fare(dist2, r2["type"])

                total_distance = round(dist1 + dist2, 2)
                total_fare = fare1 + fare2

                #est_time = round((total_km / 30) * 60) if total_km else 0
                est_time = round((total_distance / 30) * 60)

                transfer_routes.append({
                    "bus1": r1["bus"],
                    "bus2": r2["bus"],
                    "transfer": transfer_name,
                    "distance": total_distance,
                    "total_fare": round(total_distance * 1),  # ₹1 per km
                    "est_mins": est_time
})
                # est_mins = round((total_distance / 30) * 60)

                # transfer_routes.append({
                #     "bus1": r1["bus"],
                #     "bus2": r2["bus"],
                #     "transfer": transfer_name,
                #     "distance": total_distance,
                #     "total_fare": total_fare,
                #     "est_mins": est_mins
                # })

    con.close()

    return jsonify({
        "direct": direct_routes,
        "transfer": transfer_routes
    }) 
@app.route("/submit_feedback", methods=["POST"])
def submit_feedback():
    data     = request.json
    name     = data.get("name", "").strip()
    gender   = data.get("gender", "").strip()
    location = data.get("location", "").strip()
    rating   = int(data.get("rating", 0))
    comment  = data.get("comment", "").strip()

    if not name or not rating:
        return jsonify({"error": "Name and rating are required"}), 400

    con = sqlite3.connect("track.db")
    cur = con.cursor()
    cur.execute(
        "INSERT INTO feedback(name,gender,location,rating,comment,created_at) VALUES(?,?,?,?,?,?)",
        (name, gender, location, rating, comment, datetime.now())
    )
    con.commit()
    con.close()
    return jsonify({"message": "Feedback submitted successfully"})


@app.route("/get_feedback")
def get_feedback():
    con = sqlite3.connect("track.db")
    con.row_factory = sqlite3.Row
    cur = con.cursor()
    rows = cur.execute("SELECT * FROM feedback ORDER BY created_at DESC").fetchall()
    con.close()
    return jsonify([{
        "id": r["id"], "name": r["name"], "gender": r["gender"],
        "location": r["location"], "rating": r["rating"],
        "comment": r["comment"], "created_at": str(r["created_at"])
    } for r in rows])

    

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
