import os
import sqlite3
from datetime import datetime, date, timedelta
from functools import wraps
from flask import Flask, render_template, request, jsonify, session
from werkzeug.security import generate_password_hash, check_password_hash
import torch
from torchvision import models, transforms
from PIL import Image

app = Flask(__name__)
app.secret_key = "nutrivision-local-secret-key-change-me"

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "nutrivision.db")
MODEL_PATH = os.path.join(BASE_DIR, "food_model.pth")

# 1. Model & Nutrition Configuration
CLASS_NAMES = [
    'Alfahm', 'Burger', 'Butter Chicken', 'Chicken Biriyani',
    'Dosa', 'Idli', 'Kerala Sadhya', 'Pizza', 'Porotta', 'Sambar'
]

NUTRIENT_DB_100G = {
    'Alfahm': {'calories': 220, 'protein': 22.0, 'carbs': 3.0, 'fat': 13.0, 'healthy': True},
    'Burger': {'calories': 295, 'protein': 14.0, 'carbs': 25.0, 'fat': 15.0, 'healthy': False},
    'Butter Chicken': {'calories': 180, 'protein': 11.0, 'carbs': 4.0, 'fat': 13.0, 'healthy': True},
    'Chicken Biriyani': {'calories': 200, 'protein': 9.0, 'carbs': 22.0, 'fat': 8.0, 'healthy': True},
    'Dosa': {'calories': 170, 'protein': 4.0, 'carbs': 29.0, 'fat': 4.0, 'healthy': True},
    'Idli': {'calories': 125, 'protein': 4.0, 'carbs': 26.0, 'fat': 0.5, 'healthy': True},
    'Kerala Sadhya': {'calories': 150, 'protein': 3.0, 'carbs': 22.0, 'fat': 5.0, 'healthy': True},
    'Pizza': {'calories': 266, 'protein': 11.0, 'carbs': 33.0, 'fat': 10.0, 'healthy': False},
    'Porotta': {'calories': 320, 'protein': 7.0, 'carbs': 42.0, 'fat': 13.0, 'healthy': False},
    'Sambar': {'calories': 60, 'protein': 2.0, 'carbs': 9.0, 'fat': 1.5, 'healthy': True}
}

device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
model = models.resnet18(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, len(CLASS_NAMES))
model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
model = model.to(device)
model.eval()

transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
])

# 2. SQLite Helpers
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    with get_db() as conn:
        conn.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                daily_cal_goal INTEGER DEFAULT 2000
            );
            CREATE TABLE IF NOT EXISTS meal_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id INTEGER NOT NULL,
                food_name TEXT NOT NULL,
                weight_g REAL NOT NULL,
                calories REAL NOT NULL,
                protein REAL NOT NULL,
                carbs REAL NOT NULL,
                fat REAL NOT NULL,
                is_healthy INTEGER NOT NULL,
                log_date TEXT NOT NULL,
                FOREIGN KEY (user_id) REFERENCES users(id)
            );
        """)

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            return jsonify({"error": "Unauthorized"}), 401
        return f(*args, **kwargs)
    return decorated

def compute_streak_and_title(user_id):
    with get_db() as conn:
        rows = conn.execute(
            "SELECT DISTINCT log_date FROM meal_logs WHERE user_id = ? AND is_healthy = 1 ORDER BY log_date DESC",
            (user_id,)
        ).fetchall()

    healthy_dates = {r["log_date"] for r in rows}
    today = date.today()
    streak = 0
    check_day = today if today.isoformat() in healthy_dates else (today - timedelta(days=1))

    while check_day.isoformat() in healthy_dates:
        streak += 1
        check_day -= timedelta(days=1)

    if streak >= 21:
        title = "NutriVision Grandmaster"
    elif streak >= 14:
        title = "Olive Grove Guardian"
    elif streak >= 7:
        title = "Consistent Cultivator"
    elif streak >= 3:
        title = "Mindful Eater"
    elif streak >= 1:
        title = "Fresh Sprout"
    else:
        title = "Unranked Beginner"

    return streak, title

# 3. Routes
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/register", methods=["POST"])
def register():
    data = request.json
    username = data.get("username", "").strip()
    password = data.get("password", "").strip()
    if not username or not password:
        return jsonify({"error": "Username and password required"}), 400
    try:
        with get_db() as conn:
            cur = conn.execute(
                "INSERT INTO users (username, password_hash) VALUES (?, ?)",
                (username, generate_password_hash(password))
            )
            session["user_id"] = cur.lastrowid
            session["username"] = username
        return jsonify({"username": username})
    except sqlite3.IntegrityError:
        return jsonify({"error": "Username already exists"}), 409

@app.route("/api/login", methods=["POST"])
def login():
    data = request.json
    username = data.get("username", "").strip()
    password = data.get("password", "").strip()
    with get_db() as conn:
        user = conn.execute("SELECT * FROM users WHERE username = ?", (username,)).fetchone()
    if not user or not check_password_hash(user["password_hash"], password):
        return jsonify({"error": "Invalid credentials"}), 401
    session["user_id"] = user["id"]
    session["username"] = user["username"]
    return jsonify({"username": user["username"]})

@app.route("/api/logout", methods=["POST"])
def logout():
    session.clear()
    return jsonify({"ok": True})

@app.route("/api/dashboard")
@login_required
def dashboard():
    user_id = session["user_id"]
    today = date.today()
    week_start = (today - timedelta(days=6)).isoformat()

    with get_db() as conn:
        weekly_logs = conn.execute("""
            SELECT * FROM meal_logs
            WHERE user_id = ? AND log_date >= ?
            ORDER BY id DESC
        """, (user_id, week_start)).fetchall()

        user_row = conn.execute("SELECT daily_cal_goal FROM users WHERE id = ?", (user_id,)).fetchone()

    total_cal = sum(r["calories"] for r in weekly_logs)
    total_prot = sum(r["protein"] for r in weekly_logs)
    total_carbs = sum(r["carbs"] for r in weekly_logs)
    total_fat = sum(r["fat"] for r in weekly_logs)
    healthy_count = sum(1 for r in weekly_logs if r["is_healthy"] == 1)
    total_meals = len(weekly_logs)

    # Daily breakdown for 7-day bar chart
    days = []
    for i in range(6, -1, -1):
        d = (today - timedelta(days=i)).isoformat()
        day_cal = sum(r["calories"] for r in weekly_logs if r["log_date"] == d)
        days.append({"date": d[5:], "calories": round(day_cal, 1)})

    streak, title = compute_streak_and_title(user_id)

    # Weekly reminder message
    if total_meals == 0:
        reminder = "Weekly Reminder: No meals logged in the past 7 days. Upload your next meal photo to start your healthy streak."
    elif healthy_count / total_meals >= 0.7:
        reminder = f"Weekly Summary: {healthy_count}/{total_meals} balanced meals logged ({round(total_cal)} kcal total). Keep your {streak}-day streak alive!"
    else:
        reminder = f"Weekly Reminder: {total_meals - healthy_count} indulgent meals logged this week. Balance your next meal with high-protein or steamed options."

    return jsonify({
        "username": session["username"],
        "streak": streak,
        "title": title,
        "daily_goal": user_row["daily_cal_goal"],
        "weekly": {
            "calories": round(total_cal, 1),
            "protein": round(total_prot, 1),
            "carbs": round(total_carbs, 1),
            "fat": round(total_fat, 1),
            "meals": total_meals,
            "healthy_meals": healthy_count,
            "days": days
        },
        "reminder": reminder,
        "recent_logs": [dict(r) for r in weekly_logs[:8]]
    })

@app.route("/api/predict", methods=["POST"])
@login_required
def predict():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400
    file = request.files["image"]
    weight_g = float(request.form.get("weight", 150))

    img = Image.open(file.stream).convert("RGB")
    tensor = transform(img).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(tensor)
        probs = torch.nn.functional.softmax(outputs[0], dim=0)
        conf, idx = torch.max(probs, 0)

    food_name = CLASS_NAMES[idx.item()]
    base = NUTRIENT_DB_100G[food_name]
    scale = weight_g / 100.0

    result = {
        "food_name": food_name,
        "confidence": round(conf.item() * 100, 2),
        "weight_g": weight_g,
        "calories": round(base["calories"] * scale, 1),
        "protein": round(base["protein"] * scale, 1),
        "carbs": round(base["carbs"] * scale, 1),
        "fat": round(base["fat"] * scale, 1),
        "is_healthy": base["healthy"]
    }
    return jsonify(result)

@app.route("/api/log_meal", methods=["POST"])
@login_required
def log_meal():
    data = request.json
    with get_db() as conn:
        conn.execute("""
            INSERT INTO meal_logs (user_id, food_name, weight_g, calories, protein, carbs, fat, is_healthy, log_date)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            session["user_id"],
            data["food_name"],
            data["weight_g"],
            data["calories"],
            data["protein"],
            data["carbs"],
            data["fat"],
            1 if data["is_healthy"] else 0,
            date.today().isoformat()
        ))
    return jsonify({"ok": True})

if __name__ == "__main__":
    init_db()
    app.run(host="127.0.0.1", port=5000, debug=False)