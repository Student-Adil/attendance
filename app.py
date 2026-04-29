from flask import Flask, render_template, request
import os
import csv
import numpy as np
from datetime import datetime, timedelta
from pymongo import MongoClient
import os as env_os

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None
    print("OpenCV is not installed. Install opencv-contrib-python to run this app.")

app = Flask(__name__)

# ================= MONGODB ATLAS CONFIG ================= #
# Set MONGO_URI environment variable or paste your connection string here
MONGO_URI = env_os.getenv('MONGO_URI', 'mongodb://localhost:27017/')

try:
    client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=2000)
    client.admin.command('ping')
    db = client['AI_Attendance']
    students_collection = db['students']
    attendance_collection = db['attendance']
    USE_MONGODB = True
    print('Connected to MongoDB')
except:
    print('MongoDB not available, using CSV fallback')
    USE_MONGODB = False
    db = None
    students_collection = None
    attendance_collection = None

# ================= FOLDERS ================= #
DATASET_PATH = "dataset"
ATTENDANCE_DIR = "attendance"
ATTENDANCE_FILE = os.path.join(ATTENDANCE_DIR, "attendance.csv")

for folder in (DATASET_PATH, ATTENDANCE_DIR):
    if not os.path.exists(folder):
        os.makedirs(folder)

CASCADE_FILE = "haar cascade_frontalface_default.xml"
BUILTIN_CASCADE = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"

# ================= HELPERS ================= #

def get_face_detector():
    """Load face cascade classifier with error handling"""
    if cv2 is None:
        return None

    try:
        detector = cv2.CascadeClassifier(BUILTIN_CASCADE)
        if detector.empty():
            raise ValueError("Built-in cascade is empty")
        return detector
    except Exception as e:
        print(f"Warning: Could not load cascade: {e}")
        return None


def extract_face(gray_image, detector):
    """Extract the first face from an image using cascade classifier"""
    if detector is None or detector.empty():
        return None
    
    try:
        faces = detector.detectMultiScale(
            gray_image,
            scaleFactor=1.1,
            minNeighbors=5,
            minSize=(30, 30)
        )
    except Exception as e:
        print(f"Detection error: {e}")
        return None
    
    if len(faces) == 0:
        return None
    
    x, y, w, h = faces[0]
    return gray_image[y:y+h, x:x+w], (x, y, w, h)


def prepare_training_data():
    faces = []
    labels = []
    label_names = {}
    detector = get_face_detector()
    current_label = 0

    for folder_name in sorted(os.listdir(DATASET_PATH)):
        folder_path = os.path.join(DATASET_PATH, folder_name)
        if not os.path.isdir(folder_path):
            continue

        label_names[current_label] = folder_name
        for image_name in sorted(os.listdir(folder_path)):
            image_path = os.path.join(folder_path, image_name)
            image = cv2.imread(image_path)
            if image is None:
                continue
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            result = extract_face(gray, detector)
            if result is None:
                continue
            face_image, _ = result
            faces.append(face_image)
            labels.append(current_label)

        current_label += 1

    return faces, labels, label_names


def train_recognizer():
    if cv2 is None:
        raise RuntimeError(
            "OpenCV is not installed. Please install opencv-contrib-python."
        )

    faces, labels, label_names = prepare_training_data()
    if len(faces) == 0:
        return None, label_names

    if not hasattr(cv2, "face"):
        raise RuntimeError(
            "OpenCV face module is required. Install opencv-contrib-python."
        )

    recognizer = cv2.face.LBPHFaceRecognizer_create()
    recognizer.train(faces, np.array(labels))
    return recognizer, label_names


def save_attendance_csv(student_id, student_name, status="Present"):
    file_exists = os.path.isfile(ATTENDANCE_FILE)
    now = datetime.now()
    date = now.strftime("%Y-%m-%d")
    time = now.strftime("%H:%M:%S")

    with open(ATTENDANCE_FILE, "a", newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["Student ID", "Name", "Date", "Time", "Status"])
        writer.writerow([student_id, student_name, date, time, status])


def save_attendance_mongodb(student_id, student_name, status="Present"):
    if not USE_MONGODB or attendance_collection is None:
        return save_attendance_csv(student_id, student_name, status)

    now = datetime.now()
    attendance_collection.insert_one({
        "student_id": student_id,
        "student_name": student_name,
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "status": status,
        "timestamp": now
    })

    if status == "Present" and students_collection is not None:
        students_collection.update_one(
            {"student_id": student_id},
            {
                "$set": {"student_name": student_name, "last_seen_at": now},
                "$inc": {"days_present": 1}
            },
            upsert=True
        )
    elif status == "Absent" and students_collection is not None:
        students_collection.update_one(
            {"student_id": student_id},
            {
                "$set": {"student_name": student_name},
                "$inc": {"days_absent": 1}
            },
            upsert=True
        )


def save_attendance(student_id, student_name, status="Present"):
    """Save attendance to MongoDB if available, otherwise to CSV"""
    if USE_MONGODB:
        save_attendance_mongodb(student_id, student_name, status)
    else:
        save_attendance_csv(student_id, student_name, status)


def mark_absent_for_non_matched(matched_ids):
    if not USE_MONGODB or attendance_collection is None or students_collection is None:
        return

    now = datetime.now()
    today = now.strftime("%Y-%m-%d")
    threshold = now - timedelta(hours=23)

    for student in students_collection.find({}):
        sid = student.get("student_id")
        name = student.get("student_name", sid)
        if sid in matched_ids:
            continue

        latest = attendance_collection.find_one(
            {"student_id": sid},
            sort=[("timestamp", -1)]
        )

        if latest is None or latest.get("timestamp") is None or latest["timestamp"] < threshold:
            already_absent = attendance_collection.find_one(
                {"student_id": sid, "date": today, "status": "Absent"}
            )
            if already_absent is None:
                save_attendance_mongodb(sid, name, status="Absent")


# ================= HOME ================= #

@app.route("/")
def home():
    student_count = sum(
        1 for item in os.listdir(DATASET_PATH)
        if os.path.isdir(os.path.join(DATASET_PATH, item))
    )
    
    attendance_count = 0
    if USE_MONGODB and attendance_collection:
        attendance_count = attendance_collection.count_documents({})
    elif os.path.isfile(ATTENDANCE_FILE):
        with open(ATTENDANCE_FILE, newline="") as f:
            attendance_count = sum(1 for _ in csv.reader(f)) - 1

    now = datetime.now()
    current_date = now.strftime("%A, %B %d, %Y")
    current_time = now.strftime("%I:%M %p")

    return render_template(
        "index.html",
        student_count=student_count,
        attendance_count=max(attendance_count, 0),
        current_date=current_date,
        current_time=current_time,
        use_mongodb=USE_MONGODB,
    )


# ================= REGISTER ================= #

@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        if cv2 is None:
            return render_template(
                "status.html",
                title="Missing Dependency",
                message="OpenCV is not installed. Run pip install -r requirement.txt and restart the app.",
            )

        student_id = request.form["student_id"].strip()
        student_name = request.form["student_name"].strip()

        if not student_id or not student_name:
            return render_template(
                "status.html",
                title="Invalid Input",
                message="Please enter both Student ID and Student Name.",
            )

        folder_name = f"{student_id}_{student_name}"
        save_path = os.path.join(DATASET_PATH, folder_name)
        if not os.path.exists(save_path):
            os.makedirs(save_path)

        if USE_MONGODB and students_collection:
            students_collection.insert_one({
                "student_id": student_id,
                "student_name": student_name,
                "registered_at": datetime.now()
            })

        cam = cv2.VideoCapture(0)
        if not cam.isOpened():
            return render_template(
                "status.html",
                title="Camera Error",
                message="Unable to access the camera. Make sure it is connected and not blocked by another app.",
            )

        detector = get_face_detector()
        if detector is None:
            cam.release()
            return render_template(
                "status.html",
                title="Face Detector Error",
                message="Face cascade classifier could not be loaded. Verify OpenCV installation.",
            )

        count = 0

        while True:
            ret, frame = cam.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            result = extract_face(gray, detector)
            if result is not None:
                face_image, (x, y, w, h) = result
                count += 1
                file_name = os.path.join(save_path, f"{count}.jpg")
                cv2.imwrite(file_name, face_image)
                cv2.rectangle(frame, (x, y), (x + w, y + h), (24, 165, 255), 2)
                cv2.putText(
                    frame,
                    f"Capturing {count}/50",
                    (20, 40),
                    cv2.FONT_HERSHEY_DUPLEX,
                    1,
                    (255, 255, 255),
                    2,
                )

            cv2.imshow("Register Student", frame)
            if count >= 50:
                break
            if cv2.waitKey(1) == 27:
                break

        cam.release()
        cv2.destroyAllWindows()

        return render_template(
            "status.html",
            title="Registration Complete",
            message=f"Saved 50 face images for {student_name}.",
        )

    return render_template("register.html")


# ================= ATTENDANCE ================= #

@app.route("/attendance")
def attendance():
    try:
        recognizer, label_names = train_recognizer()
    except RuntimeError as error:
        return render_template(
            "status.html",
            title="Setup Needed",
            message=str(error),
        )

    if recognizer is None or len(label_names) == 0:
        return render_template(
            "status.html",
            title="No Registered Students",
            message="Register at least one student before taking attendance.",
        )

    if cv2 is None:
        return render_template(
            "status.html",
            title="Missing Dependency",
            message="OpenCV is not installed. Run pip install -r requirement.txt and restart the app.",
        )

    cam = cv2.VideoCapture(0)
    if not cam.isOpened():
        return render_template(
            "status.html",
            title="Camera Error",
            message="Unable to access the camera. Make sure it is connected and not blocked by another app.",
        )

    detector = get_face_detector()
    if detector is None:
        cam.release()
        return render_template(
            "status.html",
            title="Face Detector Error",
            message="Face cascade classifier could not be loaded. Verify OpenCV installation.",
        )

    marked_students = set()

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        result = extract_face(gray, detector)

        if result is not None:
            face_image, (x, y, w, h) = result
            label, confidence = recognizer.predict(face_image)
            name = label_names.get(label, "Unknown")
            display_name = name.replace("_", " ")

            if confidence < 70:
                student_id = name.split("_")[0] if "_" in name else name
                if student_id not in marked_students:
                    marked_students.add(student_id)
                    save_attendance(student_id, display_name, status="Present")
                cv2.rectangle(frame, (x, y), (x + w, y + h), (34, 197, 94), 2)
                cv2.putText(
                    frame,
                    f"{display_name}",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )
            else:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (219, 39, 119), 2)
                cv2.putText(
                    frame,
                    "Unknown",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.8,
                    (255, 255, 255),
                    2,
                )

        cv2.imshow("AI Attendance System", frame)
        if cv2.waitKey(1) == 27:
            break

    if USE_MONGODB and attendance_collection and students_collection:
        mark_absent_for_non_matched(marked_students)

    cam.release()
    cv2.destroyAllWindows()

    return render_template(
        "status.html",
        title="Attendance Completed",
        message=f"Marked {len(marked_students)} student(s).",
    )


# ================= DASHBOARD ================= #

@app.route("/dashboard")
def dashboard():
    records = []
    
    if USE_MONGODB and attendance_collection:
        records = list(attendance_collection.find({}, {'_id': 0}).sort('timestamp', -1).limit(100))
        # Convert datetime objects to strings for template
        for record in records:
            if isinstance(record.get('timestamp'), datetime):
                record['timestamp'] = record['timestamp'].isoformat()
    else:
        if os.path.isfile(ATTENDANCE_FILE):
            with open(ATTENDANCE_FILE, newline="") as f:
                reader = csv.DictReader(f)
                records = list(reader)

    return render_template("dashboard.html", records=records, use_mongodb=USE_MONGODB)


# ================= SETTINGS ================= #

@app.route("/settings")
def settings():
    return render_template(
        "settings.html",
        mongo_uri=MONGO_URI if MONGO_URI else "",
        use_mongodb=USE_MONGODB
    )


# ================= RUN ================= #

if __name__ == "__main__":
    app.run(debug=True)
