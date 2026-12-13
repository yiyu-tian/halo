import sqlite3
import uuid
from datetime import UTC, datetime

from flask import Flask, jsonify, request

app = Flask(__name__)
DB = "db.sqlite3"


def db():
    c = sqlite3.connect(DB)
    c.execute("CREATE TABLE IF NOT EXISTS clicks (id TEXT PRIMARY KEY, ts TEXT NOT NULL)")
    return c


@app.post("/click")
def click():
    with db() as c:
        c.execute("INSERT INTO clicks VALUES (?, ?)", (str(uuid.uuid4()), datetime.now(UTC).isoformat()))
    return "", 201


OPS = {"<": "<", ">": ">", "<=": "<=", ">=": ">="}


@app.get("/clicks")
def clicks():
    d, op = request.args.get("date"), request.args.get("direction")
    if op not in OPS:
        return jsonify(error="bad direction"), 400
    try:
        day = datetime.strptime(d or "", "%Y-%m-%d").date().isoformat()
    except ValueError:
        return jsonify(error="bad date"), 400
    with db() as c:
        rows = c.execute(f"SELECT id, ts FROM clicks WHERE substr(ts, 1, 10) {OPS[op]} ?", (day,)).fetchall()
    if not rows:
        return jsonify(error="none"), 404
    return jsonify([{"id": i, "timestamp": t} for i, t in rows])


app.run(host="0.0.0.0", port=5000)
