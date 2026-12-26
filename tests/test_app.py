import re
import ssl
import stat
import time

import numpy as np
import pytest

import app as web
import preprocessing as pp
from augmentation import oversample, smote


@pytest.fixture(scope="session")
def detector():
    return web.NetworkIntrusionDetector()


@pytest.fixture
def app(detector, tmp_path, monkeypatch):
    for key in ("SMTP_USER", "SMTP_PASSWORD", "ALERT_EMAIL"):
        monkeypatch.delenv(key, raising=False)
    app = web.create_app(detector, DATABASE=str(tmp_path / "t.db"), SIMULATION_DELAY=(0.01, 0.02))
    yield app
    for simulation in app.config["SIMULATIONS"].values():
        simulation.stop()
        simulation.thread.join(5)


def token(client, page="/login"):
    return re.search(r'name="csrf" content="(\w+)"', client.get(page).text)[1]


def register(client, email="a@example.com"):
    return client.post("/register", data={"csrf": token(client), "name": "A", "email": email, "password": "password1"})


def post(client, path, body=None):
    return client.post(path, json=body or {}, headers={"X-CSRF-Token": token(client, "/dashboard")})


def wait_for(client, count):
    for _ in range(200):
        data = client.get("/api/status").json
        if data["total"] >= count:
            return data
        time.sleep(0.05)
    pytest.fail("simulation produced too few detections")


def test_pages_and_login(app):
    client = app.test_client()
    assert str(app.config["DETECTOR"].metrics["accuracy"]) in client.get("/").text
    assert client.get("/dashboard").location == "/login"
    assert client.get("/api/status").status_code == 401
    assert register(client).location == "/dashboard"
    assert client.get("/dashboard").status_code == 200
    client.post("/logout", data={"csrf": token(client, "/dashboard")})
    assert client.get("/dashboard").location == "/login"
    wrong = client.post("/login", data={"csrf": token(client), "email": "a@example.com", "password": "nope"})
    assert "Wrong email or password" in wrong.text
    right = client.post("/login", data={"csrf": token(client), "email": "A@example.com", "password": "password1"})
    assert right.location == "/dashboard"


def test_register_rejects_bad_input(app):
    client = app.test_client()
    for data in ({"name": "", "email": "a@b.co", "password": "password1"},
                 {"name": "A", "email": "bad", "password": "password1"},
                 {"name": "A", "email": "a@b.co", "password": "short"}):
        assert client.post("/register", data={"csrf": token(client), **data}).status_code == 200
    register(client)
    other = app.test_client()
    assert "already exists" in register(other).text


def test_post_needs_csrf_token(app):
    client = app.test_client()
    register(client)
    assert client.post("/api/start", json={}).status_code == 400


def test_simulation(app):
    client = app.test_client()
    register(client)
    assert post(client, "/api/start", {"threshold": 200}).status_code == 400
    assert post(client, "/api/start", {"threshold": 80}).json["running"]
    data = wait_for(client, 25)
    assert data["running"] and sum(data["groups"].values()) == data["total"]
    for d in data["detections"]:
        assert (d["status"] == "SAFE") == (d["attack_type"] == "BENIGN")
        if d["status"] != "SAFE":
            assert (d["status"] == "THREAT") == (d["confidence"] >= 80)
    # another user must not see these detections
    other = app.test_client()
    register(other, "b@example.com")
    assert other.get("/api/status").json["total"] == 0
    assert not post(client, "/api/stop").json["running"]
    time.sleep(0.3)
    post(client, "/api/clear")
    assert client.get("/api/status").json["total"] == 0


def test_email_alert(app, monkeypatch):
    sent = []

    class FakeSMTP:
        def __init__(self, *args, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def starttls(self, context): assert context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED
        def login(self, *args): pass
        def send_message(self, message): sent.append(message)

    monkeypatch.setattr(web.smtplib, "SMTP", FakeSMTP)
    monkeypatch.setenv("SMTP_USER", "from@example.com")
    monkeypatch.setenv("SMTP_PASSWORD", "x")
    client = app.test_client()
    register(client)
    post(client, "/api/start", {"threshold": 50})
    wait_for(client, 40)
    post(client, "/api/stop")
    post(client, "/api/start", {"threshold": 50})       # a restart must not reset the cooldown
    wait_for(client, 80)
    post(client, "/api/stop")
    time.sleep(0.3)
    assert sent and {m["To"] for m in sent} == {"from@example.com"}     # never the unverified account email
    assert re.fullmatch(r"SECURITY ALERT: .+ Detected", sent[0]["Subject"])
    subjects = [m["Subject"] for m in sent]
    assert len(subjects) == len(set(subjects))      # cooldown: one email per attack type


def test_signing_out_ends_the_session_everywhere(app):
    client, thief = app.test_client(), app.test_client()
    register(client)
    thief.set_cookie("session", client.get_cookie("session").value)
    assert thief.get("/api/status").status_code == 200
    client.post("/logout", data={"csrf": token(client, "/dashboard")})
    assert thief.get("/api/status").status_code == 401


def test_password_guessing_is_blocked(app):
    client = app.test_client()
    register(client)
    client.post("/logout", data={"csrf": token(client, "/dashboard")})
    login = lambda email, password: client.post(
        "/login", data={"csrf": token(client), "email": email, "password": password}).status_code
    assert [login("a@example.com", "wrong") for _ in range(6)] == [200] * 5 + [429]
    assert login("a@example.com", "password1") == 429
    assert login("b@example.com", "wrong") == 200       # other accounts still work


def test_bad_requests_do_not_crash(app):
    client = app.test_client()
    register(client)
    for body in ([1], "x", 5, {"threshold": "80"}, {"threshold": True}, {"threshold": None}, {"threshold": float("nan")}):
        for path in ("/api/start", "/api/threshold"):
            sent = client.post(path, json=body, headers={"X-CSRF-Token": token(client, "/dashboard")})
            assert sent.status_code == 400, body
    big = {"csrf": token(client), "name": "A" * 200_000, "email": "c@example.com", "password": "password1"}
    assert client.post("/register", data=big).status_code == 413
    big["name"] = "A" * 81
    assert "up to 80" in client.post("/register", data=big).text


def test_headers_and_private_files(app, tmp_path):
    response = app.test_client().get("/")
    assert "frame-ancestors 'none'" in response.headers["Content-Security-Policy"]
    assert response.headers["X-Content-Type-Options"] == "nosniff"
    if web.os.name == "posix":
        assert stat.S_IMODE((tmp_path / "t.db").stat().st_mode) == 0o600


def test_simulation_stops_when_nobody_watches(app, monkeypatch):
    client = app.test_client()
    register(client)
    post(client, "/api/start")
    monkeypatch.setattr(web, "IDLE_LIMIT", -1)
    time.sleep(0.5)
    assert client.get("/api/status").json["running"] is False
    monkeypatch.setattr(web, "IDLE_LIMIT", 600)
    assert post(client, "/api/start").json["running"] and client.get("/api/status").json["running"]


def test_model_on_saved_test_traffic(detector):
    names = detector.classes[detector.sim_y]
    predicted = np.array([n for n, _ in detector.predict(detector.sim_x)])
    attack = names != "BENIGN"
    assert (predicted[attack] != "BENIGN").mean() > 0.9
    assert (predicted[~attack] == "BENIGN").mean() > 0.97


def test_windows_stay_inside_their_block():
    labels = np.array(["BENIGN"] * 1000 + ["DDoS"] * 1000)
    blocks, split = pp.split_blocks(labels, np.repeat([0, 1], 1000))
    assert not set(split["train"]) & set(split["test"])
    ends = pp.window_ends(blocks, split["test"])
    rows = pp.make_windows(np.arange(2000), ends)
    assert np.isin(blocks[rows], split["test"]).all() and (np.diff(rows, axis=1) == 1).all()


def test_oversampling():
    rng = np.random.default_rng(0)
    x, y = rng.random((60, 10, 4), dtype="float32"), np.repeat([0, 1], [50, 10])
    new = smote(x[y == 1], 30, rng)
    assert new.shape == (30, 10, 4) and new.min() >= x[y == 1].min() and new.max() <= x[y == 1].max()
    bx, by = oversample(x, y, 50, rng)
    assert np.bincount(by).tolist() == [50, 50] and bx.shape == (100, 10, 4)
