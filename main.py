
import cv2
import csv
import json
import os
from datetime import datetime
from ultralytics import YOLO

# ==========================================
# 1. CONFIGURATION
# ==========================================

MODEL_PATH = "yolov8s.pt"

CSV_FILE = "vehicle_report.csv"

LIVE_FILE = "live_data.json"

TEMP_FILE = "live_data.tmp"

FRAME_FILE = "live_frame.jpg"

TEMP_FRAME = "live_frame.tmp.jpg"

CAMERA_INDEX = 0

vehicle_classes = [1, 2, 3, 5, 7]

vehicle_names = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

# ==========================================
# 2. LOAD YOLO MODEL
# ==========================================

print("Loading YOLOv8 model...")

model = YOLO(MODEL_PATH)

print("YOLOv8 model loaded successfully!")

# ==========================================
# 3. START CAMERA
# ==========================================

camera = cv2.VideoCapture(CAMERA_INDEX)

if not camera.isOpened():

    print("ERROR: Camera could not be opened!")

    raise SystemExit

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)

camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

print("Camera started successfully!")

# ==========================================
# 4. COUNTING VARIABLES
# ==========================================

counted_ids = set()

previous_positions = {}

vehicle_count = 0

vehicle_counts = {
    "bicycle": 0,
    "car": 0,
    "motorcycle": 0,
    "bus": 0,
    "truck": 0
}

line_y = None

# ==========================================
# 5. CSV REPORT HEADER
# ==========================================

csv_header = [
    "Date",
    "Time",
    "Total",
    "Bicycle",
    "Car",
    "Motorcycle",
    "Bus",
    "Truck"
]

# ==========================================
# 6. UPDATE DASHBOARD DATA
# ==========================================

def update_dashboard():

    live_data = {
        "total": vehicle_count,
        "bicycle": vehicle_counts["bicycle"],
        "car": vehicle_counts["car"],
        "motorcycle": vehicle_counts["motorcycle"],
        "bus": vehicle_counts["bus"],
        "truck": vehicle_counts["truck"]
    }

    try:

        with open(TEMP_FILE, "w") as file:

            json.dump(live_data, file)

        os.replace(TEMP_FILE, LIVE_FILE)

    except OSError as error:

        print("Dashboard update error:", error)


# ==========================================
# 7. UPDATE LIVE CAMERA FEED
# ==========================================

def update_camera_feed(frame):

    try:

        success, encoded_frame = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 80]
        )

        if success:

            with open(TEMP_FRAME, "wb") as file:

                file.write(encoded_frame.tobytes())

            os.replace(TEMP_FRAME, FRAME_FILE)

    except OSError as error:

        print("Camera feed error:", error)


# ==========================================
# 8. SAVE CSV REPORT
# ==========================================

def save_report():

    file_exists = (
        os.path.exists(CSV_FILE)
        and os.path.getsize(CSV_FILE) > 0
    )

    now = datetime.now()

    try:

        with open(
            CSV_FILE,
            "a",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            if not file_exists:

                writer.writerow(csv_header)

            writer.writerow([

                now.strftime("%Y-%m-%d"),

                now.strftime("%H:%M:%S"),

                vehicle_count,

                vehicle_counts["bicycle"],

                vehicle_counts["car"],

                vehicle_counts["motorcycle"],

                vehicle_counts["bus"],

                vehicle_counts["truck"]

            ])

        print("CSV report saved successfully!")

    except OSError as error:

        print("CSV saving error:", error)


# ==========================================
# 9. RESET COUNTERS
# ==========================================

def reset_counters():

    global vehicle_count

    vehicle_count = 0

    for vehicle in vehicle_counts:

        vehicle_counts[vehicle] = 0

    counted_ids.clear()

    previous_positions.clear()

    update_dashboard()

    print("Vehicle counters reset!")


# ==========================================
# 10. MAIN PROGRAM
# ==========================================

print("\n================================")

print(" SMART VEHICLE DETECTION SYSTEM")

print("================================")

print("Press R to reset counters")

print("Press Q to quit")

print("================================\n")

try:

    while True:

        # ==================================
        # READ CAMERA FRAME
        # ==================================

        ret, frame = camera.read()

        if not ret:

            print("Camera frame not received!")

            break

        if line_y is None:

            line_y = frame.shape[0] // 2

        # ==================================
        # YOLO DETECTION AND TRACKING
        # ==================================

        results = model.track(

            frame,

            persist=True,

            classes=vehicle_classes,

            conf=0.10,

            imgsz=960,

            tracker="bytetrack.yaml",

            verbose=False

        )

        result = results[0]

        output = result.plot()

        # ==================================
        # DRAW RED COUNTING LINE
        # ==================================

        cv2.line(

            output,

            (0, line_y),

            (output.shape[1], line_y),

            (0, 0, 255),

            3

        )

        cv2.putText(

            output,

            "COUNTING LINE",

            (20, line_y - 15),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.7,

            (0, 0, 255),

            2

        )

        # ==================================
        # VEHICLE CROSSING DETECTION
        # ==================================

        if result.boxes is not None:

            boxes = result.boxes

            if boxes.id is not None:

                tracking_ids = (
                    boxes.id.int().cpu().tolist()
                )

                class_ids = (
                    boxes.cls.int().cpu().tolist()
                )

                coordinates = (
                    boxes.xyxy.cpu().tolist()
                )

                for track_id, class_id, box in zip(

                    tracking_ids,

                    class_ids,

                    coordinates

                ):

                    if class_id not in vehicle_names:

                        continue

                    vehicle_type = vehicle_names[class_id]

                    x1, y1, x2, y2 = map(int, box)

                    center_x = (x1 + x2) // 2

                    center_y = (y1 + y2) // 2

                    # Check whether vehicle crossed line

                    if track_id in previous_positions:

                        previous_y = previous_positions[track_id]

                        crossed_line = (

                            previous_y < line_y

                            and center_y >= line_y

                        )

                        if (

                            crossed_line

                            and track_id not in counted_ids

                        ):

                            vehicle_count += 1

                            vehicle_counts[vehicle_type] += 1

                            counted_ids.add(track_id)

                            print(

                                f"Counted: {vehicle_type} | "

                                f"Total: {vehicle_count}"

                            )

                    previous_positions[track_id] = center_y

        # ==================================
        # UPDATE LIVE DASHBOARD DATA
        # ==================================

        update_dashboard()

        # ==================================
        # DISPLAY COUNTERS ON CAMERA
        # ==================================

        cv2.rectangle(

            output,

            (10, 10),

            (310, 205),

            (0, 0, 0),

            -1

        )

        cv2.putText(

            output,

            f"TOTAL: {vehicle_count}",

            (20, 40),

            cv2.FONT_HERSHEY_SIMPLEX,

            0.8,

            (0, 255, 255),

            2

        )

        display_items = [

            ("Bicycle", "bicycle"),

            ("Car", "car"),

            ("Motorcycle", "motorcycle"),

            ("Bus", "bus"),

            ("Truck", "truck")

        ]

        for index, (label, key) in enumerate(display_items):

            cv2.putText(

                output,

                f"{label}: {vehicle_counts[key]}",

                (20, 75 + index * 25),

                cv2.FONT_HERSHEY_SIMPLEX,

                0.6,

                (255, 255, 255),

                2

            )

        # ==================================
        # SAVE LIVE CAMERA FRAME FOR BROWSER
        # ==================================

        update_camera_feed(output)

        # ==================================
        # DISPLAY CAMERA WINDOW
        # ==================================

        cv2.imshow(

            "SMART VEHICLE DETECTION SYSTEM",

            output

        )

        # ==================================
        # KEYBOARD CONTROLS
        # ==================================

        key = cv2.waitKey(1) & 0xFF

        if key == ord("r") or key == ord("R"):

            reset_counters()

        elif key == ord("q") or key == ord("Q"):

            print("Closing vehicle detection system...")

            break


# ==========================================
# 11. ERROR HANDLING
# ==========================================

except KeyboardInterrupt:

    print("Program interrupted by user.")

except Exception as error:

    print("Unexpected error:", error)


# ==========================================
# 12. CLEANUP
# ==========================================

finally:

    save_report()

    update_dashboard()

    camera.release()

    cv2.destroyAllWindows()

    for temp_file in [TEMP_FILE, TEMP_FRAME]:

        if os.path.exists(temp_file):

            try:

                os.remove(temp_file)

            except OSError:

                pass

    print("\n================================")

    print(" FINAL VEHICLE REPORT")

    print("================================")

    print("Total Vehicles:", vehicle_count)

    for vehicle, count in vehicle_counts.items():

        print(f"{vehicle.capitalize()}: {count}")

    print("================================")

    print("System stopped successfully!")
