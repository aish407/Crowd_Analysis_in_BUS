from flask import Flask, jsonify, render_template, request
from flask_cors import CORS
import sqlite3
import json
from datetime import datetime
import math
import random
import threading
import time
import ollama
import google.generativeai as genai
from ultralytics import YOLO
from haversine import haversine
from google.cloud import texttospeech
import base64
import cv2
import numpy as np
from ultralytics.trackers import BYTETracker
from types import SimpleNamespace
from flask import Response

gemini_api_key = os.environ.get("GEMINI_API_KEY")
if gemini_api_key:
    genai.configure(api_key=gemini_api_key)
    gemini_model = genai.GenerativeModel("gemini-2.5-flash-lite")
else:
    gemini_model = None

app = Flask(__name__)
CORS(app)

# =========================
# DATABASE INITIALIZATION
# =========================
bus_crowd_data = {}  

# Latest annotated JPEG per bus, for viewers who aren't the driver
bus_frames = {}
bus_frames_lock = threading.Lock()
# Live passenger counting state (in-memory, process-level).
passenger_count = 0
is_counting = False
counter_thread = None
counter_lock = threading.Lock()


def list_available_cameras(max_tested=5):
    available_indices = []
    for index in range(max_tested):
        cap = cv2.VideoCapture(index)
        if cap.isOpened():
            ret, _ = cap.read()
            if ret:
                available_indices.append(index)
            cap.release()
    return available_indices

print("Available Camera Indices:", list_available_cameras())

# ByteTrack config (mirrors ultralytics/cfg/trackers/bytetrack.yaml defaults)
def make_tracker_args():
    return SimpleNamespace(
        track_high_thresh=0.5,
        track_low_thresh=0.1,
        new_track_thresh=0.6,
        # The browser sends a continuous video sequence.  Keeping tracks for a
        # little longer stops an ID being discarded when a passenger is hidden
        # behind somebody else for a few frames.
        track_buffer=60,
        match_thresh=0.8,
        fuse_score=True
    )

# Per-bus tracker state
bus_trackers = {}
bus_trackers_lock = threading.Lock()

def get_bus_tracker(bus_no):
    """Get (or create) an isolated ByteTrack tracker for this bus."""
    with bus_trackers_lock:
        if bus_no not in bus_trackers:
            bus_trackers[bus_no] = {
                "tracker": BYTETracker(make_tracker_args(), frame_rate=10),
                # ByteTrack IDs are internal and can be replaced after an
                # occlusion.  These structures provide the stable IDs shown
                # to drivers and passengers instead.
                "raw_to_stable": {},
                "stable_tracks": {},
                "next_stable_id": 1,
                "lock": threading.Lock()
            }
        return bus_trackers[bus_no]

# At the normal camera rate this is roughly 10–15 seconds.  A passenger is
# still counted during that period, but is removed if they genuinely leave.
OCCLUSION_PATIENCE_FRAMES = 30

def _iou(box_a, box_b):
    """Intersection over union for two [x1, y1, x2, y2] boxes."""
    ax1, ay1, ax2, ay2 = box_a
    bx1, by1, bx2, by2 = box_b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    intersection = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = max(0, ax2 - ax1) * max(0, ay2 - ay1) - intersection
    return intersection / union if union else 0.0

def _same_person_score(box_a, box_b):
    """Score nearby boxes to reconnect a ByteTrack replacement ID."""
    overlap = _iou(box_a, box_b)
    ax, ay = (box_a[0] + box_a[2]) / 2, (box_a[1] + box_a[3]) / 2
    bx, by = (box_b[0] + box_b[2]) / 2, (box_b[1] + box_b[3]) / 2
    diagonal = max(1.0, np.hypot(box_a[2] - box_a[0], box_a[3] - box_a[1]))
    distance_score = max(0.0, 1.0 - np.hypot(ax - bx, ay - by) / (diagonal * 2.5))
    return 0.7 * overlap + 0.3 * distance_score
def _crowd_status_from_count(count):
    if count <= 15:
        return "Low"
    if count <= 30:
        return "Medium"
    return "High"


def _count_worker():
    """Background worker — kept as stub for API compat; real counting is in /update_occupancy."""
    global is_counting
    while True:
        with counter_lock:
            if not is_counting:
                break
        time.sleep(1)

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
    bus_no = request.args.get("bus_no", "unknown")
    with bus_trackers_lock:
        bus_trackers.pop(bus_no, None)
    # Do not show an old session's occupancy while the new camera warms up.
    bus_crowd_data.pop(bus_no, None)
    return jsonify({"status": "ready", "message": "Send frames to /update_occupancy."})
@app.route("/stop_count", methods=["POST"])
def stop_count():
    return jsonify({"status": "stopped", "message": "Counting stopped."})

@app.route("/get_count", methods=["GET"])
def get_count():
    bus_no = request.args.get("bus_no", "unknown")
    if bus_no in bus_crowd_data:
        data = bus_crowd_data[bus_no].copy()
        data["count"] = data["passenger_count"]
        return jsonify(data)
    return jsonify({"count": 0, "status": "Unknown"})

@app.route("/all_bus_status", methods=["GET"])
def all_bus_status():
    """Live occupancy for the government/admin dashboard."""
    return jsonify([
        {"bus_no": bus_no, **data}
        for bus_no, data in sorted(bus_crowd_data.items())
    ])

# =========================
# ADMIN PAGE
# =========================

@app.route("/admin")
def admin():
    return render_template("admin.html")


# =========================
# ADD BUS ROUTE (ADMIN)
# =========================

@app.route("/add_bus", methods=["POST"])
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


# =========================
# UPDATE BUS GPS LOCATION
# =========================

@app.route("/update_location", methods=["POST"])
def update_location():

    data = request.json

    bus_no = data["bus_no"]
    lat = float(data["lat"])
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
    
 
yolo_model = YOLO("yolov8n.pt")  # correct model name — auto-downloads if not present

@app.route("/update_occupancy", methods=["POST"])
def update_occupancy():
    try:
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

        # Resize for consistent YOLO input
        img = cv2.resize(img, (640, 640))

        # Run YOLO detection (person class only)
        results = yolo_model.predict(
            source=img,
            classes=[0],
            conf=0.20,
            iou=0.40,
            imgsz=640,
            device="cpu",
            verbose=False
        )

        # Get (or create) this bus's own ByteTrack instance
        bus_state = get_bus_tracker(bus_no)

        with bus_state["lock"]:
            tracks = bus_state["tracker"].update(results[0].boxes, img)
            stable_tracks = bus_state["stable_tracks"]
            raw_to_stable = bus_state["raw_to_stable"]
            detected_tracks = []

            if tracks is not None and len(tracks) > 0:
                for row in tracks:
                    raw_id = int(row[4])
                    box = [float(row[0]), float(row[1]), float(row[2]), float(row[3])]
                    detected_tracks.append((raw_id, box))

            # Age every remembered person first.  Detected people are reset to
            # zero below; hidden people remain counted until the patience limit.
            for state in stable_tracks.values():
                state["missed_frames"] += 1

            used_stable_ids = set()
            display_tracks = []
            for raw_id, box in detected_tracks:
                stable_id = raw_to_stable.get(raw_id)
                if stable_id in used_stable_ids:
                    stable_id = None
                elif stable_id in stable_tracks and _same_person_score(box, stable_tracks[stable_id]["box"]) < 0.15:
                    # Protect against the rare case where the underlying
                    # tracker itself swaps two raw IDs in a dense crowd.
                    stable_id = None

                # A new raw ID may be the same person returning from an
                # occlusion.  Match it to a recent box before assigning a new
                # displayed ID, so the label does not jump from ID 1 to ID 2.
                if stable_id is None or stable_id not in stable_tracks:
                    candidates = [
                        (candidate_id, _same_person_score(box, state["box"]))
                        for candidate_id, state in stable_tracks.items()
                        if candidate_id not in used_stable_ids
                        and state["missed_frames"] <= OCCLUSION_PATIENCE_FRAMES
                    ]
                    best_id, best_score = (None, 0.0)
                    if candidates:
                        best_id, best_score = max(candidates, key=lambda item: item[1])
                    stable_id = best_id if best_score >= 0.35 else None

                if stable_id is None:
                    stable_id = bus_state["next_stable_id"]
                    bus_state["next_stable_id"] += 1

                raw_to_stable[raw_id] = stable_id
                stable_tracks[stable_id] = {"box": box, "missed_frames": 0}
                used_stable_ids.add(stable_id)
                display_tracks.append((*box, stable_id))

            # Purge only people absent for longer than the occlusion window.
            expired_ids = [
                stable_id for stable_id, state in stable_tracks.items()
                if state["missed_frames"] > OCCLUSION_PATIENCE_FRAMES
            ]
            for stable_id in expired_ids:
                stable_tracks.pop(stable_id, None)
            for raw_id, stable_id in list(raw_to_stable.items()):
                if stable_id in expired_ids:
                    raw_to_stable.pop(raw_id, None)

            current_count = len(stable_tracks)
            total_unique_count = bus_state["next_stable_id"] - 1

        status = _crowd_status_from_count(current_count)

        bus_crowd_data[bus_no] = {
            "passenger_count": current_count,
            "total_unique_count": total_unique_count,
            "active_track_ids": sorted(stable_tracks),
            "status": status,
            "updated_at": datetime.now().isoformat(timespec="seconds")
        }

        # Draw boxes + track IDs on the frame
        debug_img = img.copy()
        if display_tracks:
            for x1, y1, x2, y2, track_id in display_tracks:
                x1, y1, x2, y2, track_id = int(x1), int(y1), int(x2), int(y2), int(track_id)
                cv2.rectangle(debug_img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    debug_img, f"ID {track_id}", (x1, max(y1 - 8, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2
                )

        cv2.putText(
            debug_img, f"Passengers: {current_count}", (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2
        )
        _, buffer = cv2.imencode('.jpg', debug_img)
        annotated_b64 = base64.b64encode(buffer).decode('utf-8')

        # NEW: cache raw jpeg bytes so /bus_frame/<bus_no> can serve them
        with bus_frames_lock:
            bus_frames[bus_no] = buffer.tobytes()

        return jsonify({
            "bus_no": bus_no,
            "passenger_count": current_count,
            "total_unique_count": total_unique_count,
            "status": status,
            "annotated_image": annotated_b64
        })

    except Exception as e:
        return jsonify({"error": str(e), "passenger_count": 0, "status": "Error"}), 500
# =========================
# MULTI-AGENT BUS SUGGESTION
# =========================

def _route_overlap(route1, route2):
    """Return the set of stop names shared between two routes (case-insensitive)."""
    return set(s.lower() for s in route1) & set(s.lower() for s in route2)

def _stop_names(bus_row):
    stops = json.loads(bus_row["stops"])
    return (
        [bus_row["start_location"]]
        + [s["name"] for s in stops]
        + [bus_row["destination"]]
    )

@app.route("/suggest_bus", methods=["POST"])
def suggest_bus():
    """
    Multi-agent bus recommendation:
    - Agent 1 (Route Agent): find all buses that cover start → destination.
    - Agent 2 (Crowd Agent): read live crowd levels from bus_crowd_data.
    - Agent 3 (Decision Agent): pick the least crowded bus that serves the route;
      if the requested bus is already optimal, confirm it; otherwise suggest the better one.
    """
    data = request.json or {}
    start       = (data.get("start") or "").strip().lower()
    destination = (data.get("destination") or "").strip().lower()
    requested   = (data.get("requested_bus_no") or "").strip()

    # ── AGENT 1: Route Agent ────────────────────────────────────────────────
    con = sqlite3.connect("track.db")
    con.row_factory = sqlite3.Row
    cur = con.cursor()
    all_buses = cur.execute("SELECT * FROM buses").fetchall()
    con.close()

    # If start/dest not given but a specific bus was requested, use that bus's route
    if (not start or not destination) and requested:
        for bus in all_buses:
            if bus["bus_no"].lower() == requested.lower():
                start = bus["start_location"].lower()
                destination = bus["destination"].lower()
                break

    if not start or not destination:
        return jsonify({"recommended_bus": None, "reason": "Need a route to compare.", "candidates": []})

    candidate_buses = []
    for bus in all_buses:
        route = [s.lower() for s in _stop_names(bus)]
        if start in route and destination in route:
            si = route.index(start)
            di = route.index(destination)
            if si < di:
                candidate_buses.append({
                    "bus_no": bus["bus_no"],
                    "type":   bus["type"],
                    "route":  route
                })
        elif start in route and bus["destination"].lower() == destination:
            candidate_buses.append({
                "bus_no": bus["bus_no"],
                "type":   bus["type"],
                "route":  route
            })
        elif bus["start_location"].lower() == start and destination in route:
            candidate_buses.append({
                "bus_no": bus["bus_no"],
                "type":   bus["type"],
                "route":  route
            })

    if not candidate_buses:
        return jsonify({
            "recommended_bus": None,
            "reason": "No other buses found on this route.",
            "candidates": []
        })

    # ── AGENT 2: Crowd Agent ────────────────────────────────────────────────
    CROWD_SCORE = {"Low": 0, "Medium": 1, "High": 2, "High / Crowded": 2}

    def get_crowd(bus_no):
        info = bus_crowd_data.get(bus_no, {})
        count  = info.get("passenger_count", -1)   # -1 = no data
        status = info.get("status", "Unknown")
        score  = CROWD_SCORE.get(status, 1)         # unknown → treat as medium
        return count, status, score

    enriched = []
    for b in candidate_buses:
        count, status, score = get_crowd(b["bus_no"])
        enriched.append({**b, "passenger_count": count, "status": status, "crowd_score": score})

    # ── AGENT 3: Decision Agent ─────────────────────────────────────────────
    # Sort by crowd_score ASC, then passenger_count ASC (least crowded first)
    def sort_key(b):
        pc = b["passenger_count"] if b["passenger_count"] >= 0 else 999
        return (b["crowd_score"], pc)

    ranked = sorted(enriched, key=sort_key)
    best   = ranked[0]

    # Check what the requested bus looks like (if any)
    requested_info = next((b for b in enriched if b["bus_no"] == requested), None)

    def pc_display(b):
        return str(b["passenger_count"]) if b["passenger_count"] >= 0 else "no data"

    def crowd_label(b):
        if b["passenger_count"] < 0:
            return f"Bus {b['bus_no']} (no live data yet)"
        return f"Bus {b['bus_no']} — {b['status']} crowd ({b['passenger_count']} passengers)"

    # Build a compact summary of all candidates for transparency
    summary_parts = []
    for b in ranked:
        pc_str = str(b["passenger_count"]) if b["passenger_count"] >= 0 else "?"
        summary_parts.append(f"Bus {b['bus_no']}: {b['status']} ({pc_str})")
    all_summary = " · ".join(summary_parts)

    # Decision logic
    num_candidates = len(ranked)

    if requested_info and requested_info["crowd_score"] > best["crowd_score"]:
        reason = (
            f"⚠️ Bus {requested} has {requested_info['status']} crowd "
            f"({pc_display(requested_info)} passengers). "
            f"Switch to Bus {best['bus_no']} — {best['status']} crowd "
            f"({pc_display(best)} passengers) on the same route!"
        )
        recommended = best["bus_no"]
    elif requested_info and requested_info["bus_no"] == best["bus_no"]:
        if num_candidates > 1:
            others = [b for b in ranked if b["bus_no"] != best["bus_no"]]
            other_info = ", ".join(f"Bus {b['bus_no']} ({b['status']}, {pc_display(b)} passengers)" for b in others)
            reason = (
                f"✅ Bus {best['bus_no']} is the best option! "
                f"{best['status']} crowd ({pc_display(best)} passengers). "
                f"Other buses on this route: {other_info}."
            )
        else:
            reason = f"✅ Bus {best['bus_no']} — {best['status']} crowd ({pc_display(best)} passengers)."
        recommended = best["bus_no"]
    elif requested_info and requested_info["crowd_score"] == best["crowd_score"]:
        if best["passenger_count"] >= 0 and requested_info["passenger_count"] >= 0 and best["passenger_count"] < requested_info["passenger_count"]:
            reason = (
                f"Both buses have {best['status']} crowd. "
                f"Bus {best['bus_no']} has fewer passengers "
                f"({pc_display(best)}) vs Bus {requested} ({pc_display(requested_info)}). "
                f"Recommended: Bus {best['bus_no']}."
            )
            recommended = best["bus_no"]
        else:
            reason = (
                f"Both buses have {requested_info['status']} crowd. "
                f"Bus {requested}: {pc_display(requested_info)} passengers · "
                f"Bus {best['bus_no']}: {pc_display(best)} passengers. "
                f"Either bus works!"
            )
            recommended = requested or best["bus_no"]
    else:
        reason = (
            f"🚍 Recommended: Bus {best['bus_no']} — {best['status']} crowd ({pc_display(best)} passengers)."
        )
        recommended = best["bus_no"]

    # Strip route list from response (not needed by frontend, can be large)
    clean_candidates = [{
        "bus_no": b["bus_no"],
        "type": b["type"],
        "passenger_count": b["passenger_count"] if b["passenger_count"] >= 0 else -1,
        "status": b["status"],
        "crowd_score": b["crowd_score"]
    } for b in ranked]

    return jsonify({
        "recommended_bus": recommended,
        "reason":          reason,
        "candidates":      clean_candidates,
        "requested_bus":   requested or None
    })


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

@app.route("/bus_frame/<bus_no>")
def bus_frame(bus_no):
    with bus_frames_lock:
        frame = bus_frames.get(bus_no)

    if frame is None:
        return jsonify({"error": "No frame available yet"}), 404

    return Response(frame, mimetype="image/jpeg")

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
