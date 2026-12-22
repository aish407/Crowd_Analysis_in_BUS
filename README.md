# 🚌 AI-Powered Bus Crowd Monitoring System

An intelligent public transportation monitoring system that leverages **YOLOv8, Computer Vision, Multi-Object Tracking, GPS, Flask, and SQLite** to estimate real-time passenger occupancy inside buses, minimize duplicate counting, and recommend less crowded buses.

## 🚀 Overview

The system uses onboard bus cameras to detect and monitor passengers inside a moving vehicle.

By integrating YOLOv8 object detection with multi-object tracking, the system maintains consistent tracking IDs across video frames, reducing repeated passenger detection and improving occupancy estimation.

The Flask backend processes passenger counts and GPS coordinates, while SQLite stores structured occupancy records for monitoring and analytics.

## ✨ Key Features

- **Real-Time Passenger Detection:** Detects passengers from onboard camera feeds using YOLOv8.
- **Multi-Object Tracking:** Maintains passenger tracking IDs across consecutive frames.
- **Duplicate Counting Reduction:** Minimizes repeated counting using persistent object identities.
- **Crowd Occupancy Estimation:** Calculates the estimated number of passengers inside each bus.
- **GPS Integration:** Associates passenger occupancy with live bus location and route information.
- **SQLite Database:** Stores bus details, occupancy records, GPS coordinates, and timestamps.
- **Flask REST API:** Connects the computer vision pipeline with the backend and frontend.
- **Least-Crowded Bus Recommendation:** Suggests buses with relatively lower occupancy.
- **Multilingual AI Assistant:** Integrates Gemini-powered assistance for passenger queries.

## 🏗️ System Architecture

```text
        ONBOARD BUS CAMERA
                |
                v
          VIDEO STREAM
                |
                v
       OPENCV FRAME EXTRACTION
                |
                v
          YOLOv8 DETECTION
                |
                v
       MULTI-OBJECT TRACKING
                |
                v
       UNIQUE TRACKING IDS
                |
                v
       PASSENGER COUNTING
                |
                v
        CROWD ESTIMATION
                |
          +-----+------+
          |            |
          v            v
       GPS DATA     TIMESTAMP
          |            |
          +-----+------+
                |
                v
          FLASK REST API
                |
                v
          SQLITE DATABASE
                |
          +-----+------+
          |            |
          v            v
    LIVE MONITORING  BUS RECOMMENDER
       DASHBOARD
```

## 🛠️ Tech Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Deep Learning | YOLOv8 |
| Computer Vision | OpenCV |
| Object Tracking | Multi-Object Tracking |
| Backend | Flask |
| Database | SQLite |
| Location Tracking | GPS |
| API Communication | REST API, JSON |
| Generative AI | Gemini API |
| Frontend | Web Dashboard |

## ⚙️ How It Works

1. **Video Acquisition:** The onboard camera captures the interior of the bus.
2. **Frame Extraction:** OpenCV extracts frames from the incoming video stream.
3. **Object Detection:** YOLOv8 identifies passengers in individual frames.
4. **Object Tracking:** The tracking component assigns IDs to detected passengers and maintains identities across consecutive frames.
5. **Occupancy Estimation:** The system uses valid tracked objects to estimate passenger occupancy.
6. **GPS Synchronization:** Occupancy information is associated with bus GPS coordinates and timestamps.
7. **Backend Processing:** Flask receives and processes occupancy updates.
8. **Data Persistence:** SQLite stores structured passenger and location information.
9. **Recommendation:** The system compares bus occupancy and identifies relatively less crowded buses.

## 🔄 Duplicate Counting Reduction

A conventional object detection system may detect the same passenger repeatedly across consecutive frames.

Multi-object tracking helps maintain consistent IDs, allowing the system to distinguish between repeated detections and newly observed passengers.

Example:

| Frame | Tracking IDs |
|---|---|
| Frame 1 | 101, 102 |
| Frame 2 | 101, 102 |
| Frame 3 | 101, 102, 103 |
| Frame 4 | 101, 102, 103 |

**Estimated unique tracked passengers: 3**

Tracking IDs can change when passengers become occluded or leave the camera's field of view. Additional entry/exit tracking logic can improve occupancy accuracy.

## 🗄️ Database Design

SQLite maintains structured records for bus information and passenger occupancy.

### Buses Table

| Field | Description |
|---|---|
| bus_id | Unique bus identifier |
| bus_number | Bus registration number |
| route_id | Assigned route |

### Occupancy Table

| Field | Description |
|---|---|
| occupancy_id | Unique occupancy record |
| bus_id | Associated bus |
| passenger_count | Estimated passenger count |
| latitude | GPS latitude |
| longitude | GPS longitude |
| timestamp | Occupancy update time |

### Sample SQL Queries

Retrieve buses with lower occupancy:

```sql
SELECT bus_id, passenger_count
FROM occupancy
WHERE passenger_count < 30;
```

Calculate average occupancy for each bus:

```sql
SELECT bus_id, AVG(passenger_count)
FROM occupancy
GROUP BY bus_id;
```

## 📍 GPS-Based Bus Monitoring

GPS integration enables geographical tracking of buses alongside their estimated passenger occupancy.

The system associates location metadata with occupancy updates to support:

- Bus location monitoring.
- Route-based occupancy tracking.
- Geographical visualization.
- Location-aware bus recommendations.

## 🧠 Least-Crowded Bus Recommendation

The recommendation module compares occupancy records from different buses.

Example:

| Bus Number | Passenger Count |
|---|---:|
| Bus 101 | 42 |
| Bus 102 | 18 |
| Bus 103 | 35 |

The system recommends Bus 102 based on its relatively lower passenger occupancy.

For practical deployment, recommendations should also consider each bus's passenger capacity.

## 🔐 Data Management

- Stores structured occupancy and GPS information in SQLite.
- Avoids unnecessary continuous raw-video storage.
- Uses REST APIs for backend communication.
- Supports timestamp-based historical occupancy records.
- Can be extended with access controls and secure cloud storage.

## 🔮 Future Enhancements

- Passenger entry and exit detection using virtual counting lines.
- Improved tracking under heavy passenger occlusion.
- Capacity-based crowd classification.
- Historical occupancy analytics.
- Predictive passenger density estimation.
- Cloud-based fleet monitoring.
- Advanced route-aware recommendations.

## 🎯 Project Objective

To improve public transportation monitoring through computer vision and intelligent data processing by providing passenger occupancy estimates, reducing duplicate counting, integrating GPS information, and supporting smarter travel decisions.

---

**Built with Python, YOLOv8, OpenCV, Flask, SQLite and Gemini AI.**
