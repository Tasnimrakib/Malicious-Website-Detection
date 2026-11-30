"""
Malicious Website Detector - with Login, History & Dashboard
Run: python app.py
Then open http://127.0.0.1:5000
"""

import os
import sys
import sqlite3
from datetime import datetime
from functools import wraps
from flask import (Flask, request, render_template_string, redirect, 
                   url_for, session, flash, g)

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from werkzeug.security import generate_password_hash, check_password_hash
from predict import predict_url, load_model, explain_prediction

app = Flask(__name__)
# Set SECRET_KEY as an environment variable on Render (Environment tab).
app.secret_key = os.environ.get("SECRET_KEY", "dev-only-insecure-key")
if app.secret_key == "dev-only-insecure-key":
    print("[WARNING] SECRET_KEY env var not set - using an insecure development key.")

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DB_PATH = os.path.join(BASE_DIR, "database.db")

# Load model once at startup
try:
    MODEL, FEATURE_COLUMNS = load_model()
    MODEL_LOADED = True
except Exception as e:
    print(f"[WARNING] Model not loaded: {e}")
    MODEL = None
    FEATURE_COLUMNS = None
    MODEL_LOADED = False


# ==================== DATABASE ====================

def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(error):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    db = sqlite3.connect(DB_PATH)
    db.execute("""
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password TEXT NOT NULL,
            created_at TEXT
        )
    """)
    db.execute("""
        CREATE TABLE IF NOT EXISTS history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER,
            url TEXT,
            result TEXT,
            confidence REAL,
            domain_age TEXT,
            suspicious_words INTEGER,
            checked_at TEXT,
            FOREIGN KEY (user_id) REFERENCES users (id)
        )
    """)
    db.commit()
    db.close()


init_db()


# ==================== AUTH HELPERS ====================

def login_required(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if "user_id" not in session:
            flash("Please login first.", "warning")
            return redirect(url_for("login"))
        return f(*args, **kwargs)
    return decorated


# ==================== TEMPLATES ====================

BASE_STYLE = """
* { box-sizing: border-box; margin: 0; padding: 0; }
body {
    font-family: 'Segoe UI', system-ui, sans-serif;
    background: linear-gradient(135deg, #0f0c29, #302b63, #24243e);
    color: #eee;
    min-height: 100vh;
}
nav {
    background: rgba(0,0,0,0.3);
    padding: 14px 30px;
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1px solid rgba(255,255,255,0.1);
}
nav .logo { font-size: 1.3rem; font-weight: 700; color: #fff; }
nav a {
    color: #ccc;
    text-decoration: none;
    margin-left: 22px;
    font-size: 0.95rem;
}
nav a:hover { color: #e94560; }
.container {
    max-width: 900px;
    margin: 40px auto;
    padding: 0 20px;
}
.card {
    background: rgba(255,255,255,0.06);
    backdrop-filter: blur(12px);
    border-radius: 16px;
    padding: 35px;
    border: 1px solid rgba(255,255,255,0.1);
    box-shadow: 0 15px 40px rgba(0,0,0,0.3);
}
h1, h2 { margin-bottom: 20px; }
input[type="text"], input[type="password"] {
    width: 100%;
    padding: 13px 16px;
    border: 1px solid rgba(255,255,255,0.15);
    border-radius: 10px;
    background: rgba(255,255,255,0.08);
    color: #fff;
    font-size: 15px;
    margin-bottom: 15px;
    outline: none;
}
input:focus { border-color: #e94560; }
button, .btn {
    padding: 12px 28px;
    background: #e94560;
    color: white;
    border: none;
    border-radius: 10px;
    font-size: 15px;
    font-weight: 600;
    cursor: pointer;
    text-decoration: none;
    display: inline-block;
}
button:hover, .btn:hover { background: #ff6b81; }
.flash {
    padding: 12px 18px;
    border-radius: 8px;
    margin-bottom: 20px;
    font-size: 0.95rem;
}
.flash.success { background: rgba(46,204,113,0.2); border: 1px solid #2ecc71; }
.flash.danger { background: rgba(231,76,60,0.2); border: 1px solid #e74c3c; }
.flash.warning { background: rgba(241,196,15,0.2); border: 1px solid #f1c40f; }
.result-box {
    margin-top: 25px;
    padding: 22px;
    border-radius: 12px;
    text-align: center;
}
.result-box.malicious { background: rgba(231,76,60,0.15); border: 1px solid #e74c3c; }
.result-box.benign { background: rgba(46,204,113,0.15); border: 1px solid #2ecc71; }
.result-box h2 { font-size: 1.6rem; margin-bottom: 8px; }
.details { text-align: left; margin-top: 15px; color: #ccc; line-height: 1.8; font-size: 0.95rem; }
.details span { color: #fff; font-weight: 500; }
table {
    width: 100%;
    border-collapse: collapse;
    margin-top: 15px;
}
th, td {
    padding: 12px 10px;
    text-align: left;
    border-bottom: 1px solid rgba(255,255,255,0.08);
    font-size: 0.9rem;
}
th { color: #aaa; font-weight: 600; }
.badge {
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 0.8rem;
    font-weight: 600;
}
.badge.malicious { background: rgba(231,76,60,0.25); color: #ff6b6b; }
.badge.benign { background: rgba(46,204,113,0.25); color: #2ecc71; }
.stats {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(180px, 1fr));
    gap: 18px;
    margin-bottom: 30px;
}
.stat-card {
    background: rgba(255,255,255,0.06);
    border-radius: 12px;
    padding: 22px;
    text-align: center;
    border: 1px solid rgba(255,255,255,0.08);
}
.stat-card .num { font-size: 2rem; font-weight: 700; color: #e94560; }
.stat-card .label { color: #aaa; margin-top: 5px; font-size: 0.9rem; }
.form-row { display: flex; gap: 12px; }
.form-row input { flex: 1; margin-bottom: 0; }
.center { text-align: center; }
.mt { margin-top: 20px; }
a.link { color: #e94560; }
"""

NAV = """
<nav>
    <div class="logo">🛡️ Malicious Detector</div>
    <div>
        {% if session.get('user_id') %}
            <a href="{{ url_for('dashboard') }}">Dashboard</a>
            <a href="{{ url_for('check') }}">Check URL</a>
            <a href="{{ url_for('history') }}">History</a>
            <a href="{{ url_for('logout') }}">Logout ({{ session.get('username') }})</a>
        {% else %}
            <a href="{{ url_for('login') }}">Login</a>
            <a href="{{ url_for('register') }}">Register</a>
        {% endif %}
    </div>
</nav>
"""


# ==================== ROUTES ====================

@app.route("/")
def index():
    if "user_id" in session:
        return redirect(url_for("dashboard"))
    return redirect(url_for("login"))


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()

        if not username or not password:
            flash("Username and password required.", "danger")
        elif len(password) < 6:
            flash("Password must be at least 6 characters.", "danger")
        else:
            db = get_db()
            try:
                db.execute(
                    "INSERT INTO users (username, password, created_at) VALUES (?, ?, ?)",
                    (username, generate_password_hash(password), datetime.now().isoformat())
                )
                db.commit()
                flash("Registration successful! Please login.", "success")
                return redirect(url_for("login"))
            except sqlite3.IntegrityError:
                flash("Username already exists.", "danger")

    return render_template_string("""
    <!DOCTYPE html><html><head>
    <title>Register - Malicious Detector</title>
    <style>""" + BASE_STYLE + """</style></head><body>
    """ + NAV + """
    <div class="container">
        <div class="card" style="max-width:420px;margin:60px auto;">
            <h2 class="center">Create Account</h2>
            {% with messages = get_flashed_messages(with_categories=true) %}
                {% for cat, msg in messages %}
                    <div class="flash {{ cat }}">{{ msg }}</div>
                {% endfor %}
            {% endwith %}
            <form method="POST">
                <input type="text" name="username" placeholder="Username" required>
                <input type="password" name="password" placeholder="Password" required>
                <button type="submit" style="width:100%;">Register</button>
            </form>
            <p class="center mt">Already have account? <a class="link" href="{{ url_for('login') }}">Login</a></p>
        </div>
    </div>
    </body></html>
    """)


@app.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "").strip()
        db = get_db()
        user = db.execute(
            "SELECT * FROM users WHERE username = ?", (username,)
        ).fetchone()
        valid = False
        if user:
            stored = user["password"]
            if stored.startswith(("pbkdf2:", "scrypt:")):
                valid = check_password_hash(stored, password)
            elif stored == password:  # old plain-text account: accept once, then upgrade
                valid = True
                db.execute("UPDATE users SET password = ? WHERE id = ?",
                           (generate_password_hash(password), user["id"]))
                db.commit()
        if valid:
            session["user_id"] = user["id"]
            session["username"] = user["username"]
            flash(f"Welcome back, {username}!", "success")
            return redirect(url_for("dashboard"))
        else:
            flash("Invalid username or password.", "danger")

    return render_template_string("""
    <!DOCTYPE html><html><head>
    <title>Login - Malicious Detector</title>
    <style>""" + BASE_STYLE + """</style></head><body>
    """ + NAV + """
    <div class="container">
        <div class="card" style="max-width:420px;margin:60px auto;">
            <h2 class="center">Login</h2>
            {% with messages = get_flashed_messages(with_categories=true) %}
                {% for cat, msg in messages %}
                    <div class="flash {{ cat }}">{{ msg }}</div>
                {% endfor %}
            {% endwith %}
            <form method="POST">
                <input type="text" name="username" placeholder="Username" required>
                <input type="password" name="password" placeholder="Password" required>
                <button type="submit" style="width:100%;">Login</button>
            </form>
            <p class="center mt">No account? <a class="link" href="{{ url_for('register') }}">Register</a></p>
        </div>
    </div>
    </body></html>
    """)


@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out successfully.", "success")
    return redirect(url_for("login"))


@app.route("/dashboard")
@login_required
def dashboard():
    db = get_db()
    total = db.execute("SELECT COUNT(*) as c FROM history WHERE user_id = ?",
                       (session["user_id"],)).fetchone()["c"]
    malicious = db.execute(
        "SELECT COUNT(*) as c FROM history WHERE user_id = ? AND result = 'Malicious'",
        (session["user_id"],)).fetchone()["c"]
    benign = db.execute(
        "SELECT COUNT(*) as c FROM history WHERE user_id = ? AND result = 'Benign'",
        (session["user_id"],)).fetchone()["c"]
    recent = db.execute(
        "SELECT * FROM history WHERE user_id = ? ORDER BY id DESC LIMIT 5",
        (session["user_id"],)).fetchall()

    return render_template_string("""
    <!DOCTYPE html><html><head>
    <title>Dashboard - Malicious Detector</title>
    <style>""" + BASE_STYLE + """</style></head><body>
    """ + NAV + """
    <div class="container">
        <h1>Dashboard</h1>
        {% with messages = get_flashed_messages(with_categories=true) %}
            {% for cat, msg in messages %}
                <div class="flash {{ cat }}">{{ msg }}</div>
            {% endfor %}
        {% endwith %}

        <div class="stats">
            <div class="stat-card">
                <div class="num">{{ total }}</div>
                <div class="label">Total Checks</div>
            </div>
            <div class="stat-card">
                <div class="num" style="color:#e74c3c;">{{ malicious }}</div>
                <div class="label">Malicious</div>
            </div>
            <div class="stat-card">
                <div class="num" style="color:#2ecc71;">{{ benign }}</div>
                <div class="label">Benign</div>
            </div>
        </div>

        <div class="card">
            <h2>Recent Checks</h2>
            {% if recent %}
            <table>
                <tr>
                    <th>URL</th>
                    <th>Result</th>
                    <th>Confidence</th>
                    <th>Time</th>
                </tr>
                {% for r in recent %}
                <tr>
                    <td style="max-width:280px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">{{ r['url'] }}</td>
                    <td><span class="badge {{ r['result']|lower }}">{{ r['result'] }}</span></td>
                    <td>{{ "%.1f"|format(r['confidence']) }}%</td>
                    <td>{{ r['checked_at'][:16] }}</td>
                </tr>
                {% endfor %}
            </table>
            {% else %}
            <p style="color:#aaa;">No checks yet. <a class="link" href="{{ url_for('check') }}">Check a URL</a></p>
            {% endif %}
        </div>
    </div>
    </body></html>
    """, total=total, malicious=malicious, benign=benign, recent=recent)


@app.route("/check", methods=["GET", "POST"])
@login_required
def check():
    result_data = None

    if request.method == "POST":
        url = request.form.get("url", "").strip()
        if url and not MODEL_LOADED:
            flash("Model not loaded on the server. Train the model and commit models/xgb_model.pkl.", "danger")
        if url and MODEL_LOADED:
            label, conf, feats = predict_url(url, MODEL, FEATURE_COLUMNS)

            age = feats.get("domain_age_days", -1) if feats else -1
            age_str = f"{age} days" if age >= 0 else "Unknown"
            sus_words = feats.get("suspicious_words", 0) if feats else 0

            # Save to history
            db = get_db()
            db.execute(
                """INSERT INTO history 
                   (user_id, url, result, confidence, domain_age, suspicious_words, checked_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                (session["user_id"], url, label, conf, age_str, sus_words,
                 datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            )
            db.commit()

            result_data = {
                "label": label,
                "conf": f"{conf:.1f}",
                "age": age_str,
                "suspicious_words": sus_words,
                "has_ip": "Yes" if feats and feats.get("has_ip") else "No",
                "entropy": feats.get("entropy", 0) if feats else 0,
                "subdomains": feats.get("num_subdomains", 0) if feats else 0,
                "explanation": explain_prediction(feats, MODEL, FEATURE_COLUMNS) if feats else [],
            }

    return render_template_string("""
    <!DOCTYPE html><html><head>
    <title>Check URL - Malicious Detector</title>
    <style>""" + BASE_STYLE + """</style></head><body>
    """ + NAV + """
    <div class="container">
        <div class="card">
            <h2>🔍 Check URL</h2>
            {% with messages = get_flashed_messages(with_categories=true) %}
                {% for cat, msg in messages %}
                    <div class="flash {{ cat }}">{{ msg }}</div>
                {% endfor %}
            {% endwith %}
            <form method="POST">
                <div class="form-row">
                    <input type="text" name="url" placeholder="Paste any URL here..." 
                           value="{{ request.form.get('url', '') }}" required>
                    <button type="submit">Check</button>
                </div>
            </form>

            {% if result_data %}
            <div class="result-box {{ result_data.label|lower }}">
                <h2>
                    {% if result_data.label == 'Malicious' %}⚠️{% else %}✅{% endif %}
                    {{ result_data.label }}
                </h2>
                <div>Confidence: {{ result_data.conf }}%</div>
                <div class="details">
                    <div>Domain Age: <span>{{ result_data.age }}</span></div>
                    <div>Suspicious Keywords: <span>{{ result_data.suspicious_words }}</span></div>
                    <div>Has IP Address: <span>{{ result_data.has_ip }}</span></div>
                    <div>URL Entropy: <span>{{ result_data.entropy }}</span></div>
                    <div>Subdomains: <span>{{ result_data.subdomains }}</span></div>
                </div>
                {% if result_data.explanation %}
                <div class="details" style="margin-top:20px;border-top:1px solid rgba(255,255,255,0.15);padding-top:15px;">
                    <strong style="color:#fff;">Why this result? (top factors)</strong>
                    {% for e in result_data.explanation %}
                    <div style="display:flex;justify-content:space-between;gap:12px;">
                        <span>{{ e.label }}: <span>{{ e.value }}</span></span>
                        <span style="color:{{ '#ff6b6b' if e.direction == 'malicious' else '#51cf66' }};white-space:nowrap;">
                            {{ '%+.2f'|format(e.impact) }} → {{ e.direction }}
                        </span>
                    </div>
                    {% endfor %}
                    <div style="color:#999;font-size:0.8rem;margin-top:8px;">
                        Red pushes toward Malicious, green toward Benign (TreeSHAP values).
                    </div>
                </div>
                {% endif %}
            </div>
            {% endif %}
        </div>
    </div>
    </body></html>
    """, result_data=result_data)


@app.route("/history")
@login_required
def history():
    db = get_db()
    rows = db.execute(
        "SELECT * FROM history WHERE user_id = ? ORDER BY id DESC LIMIT 100",
        (session["user_id"],)
    ).fetchall()

    return render_template_string("""
    <!DOCTYPE html><html><head>
    <title>History - Malicious Detector</title>
    <style>""" + BASE_STYLE + """</style></head><body>
    """ + NAV + """
    <div class="container">
        <div class="card">
            <h2>📜 Check History</h2>
            {% if rows %}
            <table>
                <tr>
                    <th>#</th>
                    <th>URL</th>
                    <th>Result</th>
                    <th>Confidence</th>
                    <th>Domain Age</th>
                    <th>Time</th>
                </tr>
                {% for r in rows %}
                <tr>
                    <td>{{ loop.index }}</td>
                    <td style="max-width:260px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="{{ r['url'] }}">{{ r['url'] }}</td>
                    <td><span class="badge {{ r['result']|lower }}">{{ r['result'] }}</span></td>
                    <td>{{ "%.1f"|format(r['confidence']) }}%</td>
                    <td>{{ r['domain_age'] }}</td>
                    <td>{{ r['checked_at'] }}</td>
                </tr>
                {% endfor %}
            </table>
            {% else %}
            <p style="color:#aaa;">No history yet.</p>
            {% endif %}
        </div>
    </div>
    </body></html>
    """, rows=rows)


# ==================== RUN ====================

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    print(f"Starting server at http://127.0.0.1:{port}")
    app.run(debug=debug, host="0.0.0.0", port=port)
