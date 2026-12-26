"""SecureNet AI: Flask web app for CNN-LSTM network intrusion detection.

    python app.py        then open http://127.0.0.1:5000
"""
import hashlib
import json
import os
import random
import re
import secrets
import smtplib
import socket
import sqlite3
import ssl
import threading
import time
from contextlib import contextmanager
from datetime import datetime
from email.message import EmailMessage
from functools import wraps

import numpy as np
from dotenv import load_dotenv
from flask import Flask, abort, flash, g, jsonify, redirect, render_template, request, session, url_for
from werkzeug.security import check_password_hash, generate_password_hash

BASE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(BASE, ".env"))

EMAIL_COOLDOWN = 60     # seconds between two emails about the same attack type
IDLE_LIMIT = 600        # stop a simulation when no dashboard has been open this long
SESSION_HOURS = 12      # sign in again after this time
LOGIN_LIMIT = 5, 300    # wrong passwords per account and device, in this many seconds
ACCOUNT_LIMIT = 20, 3600    # new accounts per device
CONTENT_POLICY = ("default-src 'self'; img-src 'self' data:; object-src 'none'; base-uri 'none'; "
                  "form-action 'self'; frame-ancestors 'none'")
SIMULATION_MIX = {      # how often each traffic type appears; the rest share what is left
    "BENIGN": 0.40, "PortScan": 0.15, "DoS Hulk": 0.15, "DDoS": 0.10}


def attack_group(name):
    """Group the 15 traffic classes for the doughnut chart."""
    if name.startswith("DoS") or name == "Heartbleed":
        return "DoS"
    if name.endswith("Patator"):
        return "Brute Force"
    if name.startswith("Web Attack"):
        return "Web Attack"
    return name if name in ("BENIGN", "PortScan", "DDoS") else "Other"


class NetworkIntrusionDetector:
    """Loads the trained CNN-LSTM model and classifies windows of network flows."""

    def __init__(self, folder=os.path.join(BASE, "models")):
        self.folder = folder
        self.lock = threading.Lock()
        self.load_models()
        self.load_simulation_data()

    def load_models(self):
        from tensorflow import keras
        self.model = keras.models.load_model(os.path.join(self.folder, "cnn_lstm_model.keras"))
        # Class names come from JSON: loading a .pkl file can run code hidden in it.
        with open(os.path.join(self.folder, "metrics.json")) as f:
            self.metrics = json.load(f)
        self.classes = np.array(self.metrics["classes"])
        print("Models loaded successfully")

    def load_simulation_data(self):
        """Real CIC-IDS2017 test-set traffic that the model never saw in training."""
        with np.load(os.path.join(self.folder, "simulation_data.npz")) as data:
            self.sim_x, self.sim_y = data["x"].astype("float32"), data["y"]
        names = self.classes[self.sim_y]
        self.sim_rows = {n: np.flatnonzero(names == n) for n in np.unique(names)}
        rest = [n for n in self.sim_rows if n not in SIMULATION_MIX]
        share = (1 - sum(SIMULATION_MIX.values())) / max(len(rest), 1)
        self.sim_weights = [SIMULATION_MIX.get(n, share) for n in self.sim_rows]
        print(f"Simulation data ready: {len(self.sim_y):,} traffic windows, {len(self.sim_rows)} classes")

    def predict(self, windows):
        """Return [(class name, confidence in percent)] for scaled windows."""
        with self.lock:
            probability = self.model(np.asarray(windows, dtype="float32"), training=False).numpy()
        best = probability.argmax(axis=1)
        return [(str(self.classes[c]), float(p[c]) * 100) for c, p in zip(best, probability)]

    def next_traffic(self):
        """Pick one real traffic window; returns (window, true class name)."""
        name = random.choices(list(self.sim_rows), self.sim_weights)[0]
        row = random.choice(self.sim_rows[name])
        return self.sim_x[row], str(name)


def tls_context():
    """Check the mail server's certificate so nobody in between can read the password."""
    try:
        import certifi      # python.org builds for macOS start without root certificates
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def send_alert_email(detection):
    """Send the alert by SMTP. Returns False when email is not configured.

    Alerts go only to the address in .env. Account emails are not verified, so
    mailing those would let anyone use the site to send mail to a stranger.
    """
    user, password = os.getenv("SMTP_USER"), os.getenv("SMTP_PASSWORD")
    if not (user and password):
        return False
    recipient = os.getenv("ALERT_EMAIL") or user
    message = EmailMessage()
    message["Subject"] = f"SECURITY ALERT: {detection['attack_type']} Detected"
    message["From"], message["To"] = user, recipient
    message.set_content(
        "NETWORK INTRUSION DETECTED\n\n"
        f"Attack Type: {detection['attack_type']}\n"
        f"Confidence: {detection['confidence']:.2f}%\n"
        f"Timestamp: {detection['timestamp']}\n"
        f"Source IP: {detection['source_ip']}\n"
        f"Destination IP: {detection['dest_ip']}\n\n"
        "Immediate action may be required to secure your network.\n\n"
        "Network Intrusion Detection System\n")
    host, port = os.getenv("SMTP_HOST") or "smtp.gmail.com", int(os.getenv("SMTP_PORT") or 587)
    with smtplib.SMTP(host, port, timeout=15) as server:
        server.starttls(context=tls_context())
        server.login(user, password)
        server.send_message(message)
    return True


class Simulation:
    """Replays traffic for one user in a background thread."""

    def __init__(self, app, user_id, threshold):
        self.app, self.user_id, self.threshold = app, user_id, threshold
        self.started = self.last_seen = time.time()
        self.stop_event = threading.Event()
        self.email_status = ""
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        low, high = self.app.config["SIMULATION_DELAY"]
        while not self.stop_event.is_set():
            if time.time() - self.last_seen > IDLE_LIMIT:
                self.stop()
                break
            try:
                self.step()
            except Exception as error:      # one bad record must not end the monitoring
                print(f"Simulation error: {error}")
            self.stop_event.wait(random.uniform(low, high))

    def step(self):
        detector = self.app.config["DETECTOR"]
        window, actual = detector.next_traffic()
        name, confidence = detector.predict(window[None])[0]
        if name == "BENIGN":
            status = "SAFE"
        else:
            status = "THREAT" if confidence >= self.threshold else "SUSPICIOUS"
        # CIC-IDS2017 feature files contain no IP addresses, so these are made up.
        detection = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source_ip": f"192.168.{random.randint(0, 255)}.{random.randint(1, 254)}",
            "dest_ip": f"10.0.{random.randint(0, 255)}.{random.randint(1, 254)}",
            "attack_type": name, "confidence": confidence, "status": status, "actual": actual}
        if self.stop_event.is_set():        # stopped while the model was working
            return
        with connect(self.app.config["DATABASE"]) as db:
            db.execute(
                "INSERT INTO detections (user_id, timestamp, source_ip, dest_ip, attack_type, confidence, status, actual)"
                " VALUES (:user_id, :timestamp, :source_ip, :dest_ip, :attack_type, :confidence, :status, :actual)",
                {"user_id": self.user_id, **detection})
        # Shared by all simulations, so stopping and starting again cannot flood the inbox.
        last_email = self.app.config["LAST_EMAIL"]
        if status == "THREAT" and time.time() - last_email.get(name, 0) >= EMAIL_COOLDOWN:
            last_email[name] = time.time()
            threading.Thread(target=self.alert, args=(detection,), daemon=True).start()

    def alert(self, detection):
        try:
            if send_alert_email(detection):
                self.email_status = f"Last email alert: {detection['attack_type']} at {detection['timestamp'][11:]}"
            else:
                self.email_status = "Email alerts are off (SMTP is not set up in .env)"
        except Exception as error:
            print(f"Email failed: {error}")
            self.email_status = "Email alert failed. Check the SMTP settings in .env"

    def stop(self):
        self.stop_event.set()


class RateLimiter:
    """Counts recent attempts in memory, per key such as (device, email)."""

    def __init__(self, limit, seconds):
        self.limit, self.seconds = limit, seconds
        self.attempts, self.lock = {}, threading.Lock()

    def allow(self, key):
        """Record one attempt; returns False when there were too many."""
        now = time.time()
        with self.lock:
            self.attempts = {k: kept for k, times in self.attempts.items()
                             if (kept := [t for t in times if now - t < self.seconds])}
            recent = self.attempts.setdefault(key, [])
            if len(recent) >= self.limit:
                return False
            recent.append(now)
            return True

    def reset(self, key):
        with self.lock:
            self.attempts.pop(key, None)


@contextmanager
def connect(path):
    """Open the database, save the changes on success and always close it."""
    db = sqlite3.connect(path, timeout=10)
    db.row_factory = sqlite3.Row
    try:
        with db:
            yield db
    finally:
        db.close()


def private_file(path):
    """Create the file if needed and let only this computer's user read it."""
    os.close(os.open(path, os.O_CREAT | os.O_WRONLY, 0o600))
    os.chmod(path, 0o600)


def hash_token(token):
    return hashlib.sha256(token.encode()).hexdigest()


def init_db(path):
    private_file(path)
    with connect(path) as db:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY, name TEXT NOT NULL, email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP);
            CREATE TABLE IF NOT EXISTS detections (
                id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
                timestamp TEXT NOT NULL, source_ip TEXT, dest_ip TEXT, attack_type TEXT NOT NULL,
                confidence REAL NOT NULL, status TEXT NOT NULL, actual TEXT);
            CREATE TABLE IF NOT EXISTS sessions (
                token_hash TEXT PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
                expires REAL NOT NULL);
            CREATE INDEX IF NOT EXISTS detections_user ON detections (user_id, id);""")


def secret_key():
    """Use SECRET_KEY from .env, or create one once so logins survive a restart."""
    if os.getenv("SECRET_KEY"):
        return os.environ["SECRET_KEY"]
    path = os.path.join(BASE, ".secret_key")
    private_file(path)
    with open(path, "r+") as f:
        key = f.read().strip()
        if not key:
            key = secrets.token_hex(32)
            f.write(key)
    return key


def create_app(detector=None, **config):
    app = Flask(__name__)
    app.config.update(SECRET_KEY=secret_key(), DATABASE=os.path.join(BASE, "network_intrusion.db"),
                      SIMULATION_DELAY=(1.0, 3.0), SESSION_COOKIE_SAMESITE="Lax", SESSION_COOKIE_HTTPONLY=True,
                      MAX_CONTENT_LENGTH=64 * 1024, LAST_EMAIL={})
    app.config.update(config)
    app.config["DETECTOR"] = detector or NetworkIntrusionDetector()
    init_db(app.config["DATABASE"])
    simulations = app.config["SIMULATIONS"] = {}
    simulations_lock = threading.Lock()
    login_limit, account_limit = RateLimiter(*LOGIN_LIMIT), RateLimiter(*ACCOUNT_LIMIT)
    # Checked when the email is unknown, so both cases take equally long.
    no_user_hash = generate_password_hash(secrets.token_hex(16))

    def query(sql, *values):
        with connect(app.config["DATABASE"]) as db:
            cursor = db.execute(sql, values)
            return cursor.fetchall() if cursor.description else cursor.lastrowid

    def running(user_id):
        simulation = simulations.get(user_id)
        return simulation if simulation and not simulation.stop_event.is_set() else None

    @app.before_request
    def check_request():
        g.user = None
        if request.endpoint == "static":
            return
        session.setdefault("csrf", secrets.token_hex(16))
        if request.method == "POST":
            sent = request.headers.get("X-CSRF-Token") or request.form.get("csrf", "")
            if not secrets.compare_digest(sent.encode(), session["csrf"].encode()):
                abort(400, "Your session expired. Reload the page and try again.")
        if session.get("token"):
            found = query("SELECT users.* FROM users JOIN sessions ON users.id = sessions.user_id"
                          " WHERE token_hash = ? AND expires > ?", hash_token(session["token"]), time.time())
            g.user = found[0] if found else None

    @app.after_request
    def security_headers(response):
        response.headers["Content-Security-Policy"] = CONTENT_POLICY
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "same-origin"
        if request.endpoint != "static":
            response.headers["Cache-Control"] = "no-store"
        return response

    @app.context_processor
    def shared():
        return {"accuracy": app.config["DETECTOR"].metrics["accuracy"], "user": g.get("user"),
                "csrf": session.get("csrf", "")}

    def login_required(view):
        @wraps(view)
        def wrapped(*args, **kwargs):
            if g.user is None:
                if request.path.startswith("/api/"):
                    return jsonify(error="Please sign in again."), 401
                return redirect(url_for("login"))
            return view(*args, **kwargs)
        return wrapped

    def sign_in(user_id):
        # The server keeps a list of valid sessions, so signing out really ends them.
        token = secrets.token_urlsafe(32)
        query("DELETE FROM sessions WHERE expires < ?", time.time())
        query("INSERT INTO sessions VALUES (?, ?, ?)", hash_token(token), user_id, time.time() + SESSION_HOURS * 3600)
        session.clear()
        session["token"] = token
        return redirect(url_for("dashboard"))

    @app.get("/")
    def index():
        return render_template("index.html", classes=len(app.config["DETECTOR"].classes))

    @app.route("/register", methods=["GET", "POST"])
    def register():
        if request.method == "POST":
            name = request.form.get("name", "").strip()
            email = request.form.get("email", "").strip().lower()
            password = request.form.get("password", "")
            if not 1 <= len(name) <= 80:
                flash("Enter your name (up to 80 characters).")
            elif len(email) > 254 or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
                flash("Enter a valid email address.")
            elif len(password) < 8:
                flash("Use a password with at least 8 characters.")
            elif not account_limit.allow(request.remote_addr):
                flash("Too many new accounts from this device. Try again later.")
                return render_template("auth.html", mode="register"), 429
            else:
                try:
                    return sign_in(query("INSERT INTO users (name, email, password_hash) VALUES (?, ?, ?)",
                                         name, email, generate_password_hash(password)))
                except sqlite3.IntegrityError:
                    flash("An account with this email already exists.")
        return render_template("auth.html", mode="register")

    @app.route("/login", methods=["GET", "POST"])
    def login():
        if request.method == "POST":
            email = request.form.get("email", "").strip().lower()
            attempt = request.remote_addr, email
            if not login_limit.allow(attempt):
                flash("Too many wrong passwords. Wait 5 minutes and try again.")
                return render_template("auth.html", mode="login"), 429
            found = query("SELECT * FROM users WHERE email = ?", email)
            stored = found[0]["password_hash"] if found else no_user_hash
            if check_password_hash(stored, request.form.get("password", "")) and found:
                login_limit.reset(attempt)
                return sign_in(found[0]["id"])
            flash("Wrong email or password.")
        return render_template("auth.html", mode="login")

    def stop_simulation(user_id):
        with simulations_lock:
            simulation = simulations.pop(user_id, None)
        if simulation:
            simulation.stop()

    @app.post("/logout")
    def logout():
        if g.user:
            stop_simulation(g.user["id"])
            query("DELETE FROM sessions WHERE token_hash = ?", hash_token(session["token"]))
        session.clear()
        return redirect(url_for("index"))

    @app.get("/dashboard")
    @login_required
    def dashboard():
        return render_template("dashboard.html")

    def read_threshold():
        body = request.get_json(silent=True)
        value = body.get("threshold", 80) if isinstance(body, dict) else None
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 50 <= value <= 99:
            abort(400, "The threshold must be between 50 and 99.")
        return value

    @app.post("/api/start")
    @login_required
    def start():
        threshold = read_threshold()
        with simulations_lock:
            if not running(g.user["id"]):
                simulations[g.user["id"]] = Simulation(app, g.user["id"], threshold)
        return jsonify(running=True)

    @app.post("/api/stop")
    @login_required
    def stop():
        stop_simulation(g.user["id"])
        return jsonify(running=False)

    @app.post("/api/threshold")
    @login_required
    def threshold():
        value = read_threshold()
        simulation = running(g.user["id"])
        if simulation:
            simulation.threshold = value
        return jsonify(threshold=value)

    @app.post("/api/clear")
    @login_required
    def clear():
        query("DELETE FROM detections WHERE user_id = ?", g.user["id"])
        return jsonify(cleared=True)

    @app.get("/api/status")
    @login_required
    def status():
        uid, simulation = g.user["id"], running(g.user["id"])
        if simulation:
            simulation.last_seen = time.time()
        rows = query("SELECT timestamp, source_ip, dest_ip, attack_type, confidence, status FROM detections"
                     " WHERE user_id = ? ORDER BY id DESC LIMIT 50", uid)
        groups = {}
        threats = 0
        for row in query("SELECT attack_type, status, COUNT(*) n FROM detections WHERE user_id = ?"
                         " GROUP BY attack_type, status", uid):
            group = attack_group(row["attack_type"])
            groups[group] = groups.get(group, 0) + row["n"]
            threats += row["n"] if row["status"] == "THREAT" else 0
        return jsonify(running=simulation is not None,
                       seconds=int(time.time() - simulation.started) if simulation else None,
                       threshold=simulation.threshold if simulation else None,
                       email=simulation.email_status if simulation else "",
                       total=sum(groups.values()), threats=threats, groups=groups,
                       detections=[dict(row) for row in rows])

    @app.errorhandler(400)
    def bad_request(error):
        if request.path.startswith("/api/"):
            return jsonify(error=error.description), 400
        flash(error.description)
        return render_template("auth.html", mode="login"), 400

    return app


def free_port(port):
    """macOS uses port 5000 for AirPlay, so move to the next port when it is taken."""
    for candidate in range(port, port + 10):
        with socket.socket() as probe:
            if probe.connect_ex(("127.0.0.1", candidate)) != 0:
                return candidate
    return port


if __name__ == "__main__":
    # The connection is not encrypted, so use HOST=0.0.0.0 only on a network you trust.
    # HOST=0.0.0.0 in .env also lets other devices on the same Wi-Fi open the site.
    port = free_port(int(os.getenv("PORT") or 5000))
    application = create_app()
    print(f"\n  SecureNet AI is ready: open http://127.0.0.1:{port}\n")
    application.run(host=os.getenv("HOST") or "127.0.0.1", port=port, threaded=True)
