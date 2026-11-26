import sqlite3
from contextlib import closing
from pathlib import Path

import joblib
from flask import Flask, g, jsonify, redirect, render_template, request, url_for

BASE_DIR = Path(__file__).parent

# name used in the code -> label shown to the user
FEATURES = {
    "sepal_length": "Sepal length (cm)",
    "sepal_width": "Sepal width (cm)",
    "petal_length": "Petal length (cm)",
    "petal_width": "Petal width (cm)",
}
MIN_CM, MAX_CM = 0.1, 10.0


def create_app(test_config=None):
    app = Flask(__name__, instance_relative_config=True)
    app.config.from_mapping(
        MODEL_PATH=BASE_DIR / "model.joblib",
        DATABASE=Path(app.instance_path) / "predictions.db",
    )
    if test_config:
        app.config.update(test_config)

    Path(app.instance_path).mkdir(parents=True, exist_ok=True)
    bundle = joblib.load(app.config["MODEL_PATH"])
    model, target_names = bundle["model"], bundle["target_names"]

    # ---------- database helpers ----------
    def get_db():
        if "db" not in g:
            g.db = sqlite3.connect(app.config["DATABASE"])
            g.db.row_factory = sqlite3.Row
        return g.db

    @app.teardown_appcontext
    def close_db(exc):
        db = g.pop("db", None)
        if db is not None:
            db.close()

    with closing(sqlite3.connect(app.config["DATABASE"])) as conn:
        conn.execute(
            """CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                sepal_length REAL, sepal_width REAL,
                petal_length REAL, petal_width REAL,
                species TEXT, confidence REAL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP)"""
        )
    # ---------- prediction logic ----------
    def parse_values(source):
        """Return (values, error). `source` is a dict-like of raw inputs."""
        values = []
        for key, label in FEATURES.items():
            raw = source.get(key)
            try:
                number = float(raw)
            except (TypeError, ValueError):
                return None, f"{label} must be a number."
            if not (MIN_CM <= number <= MAX_CM):
                return None, f"{label} must be between {MIN_CM} and {MAX_CM}."
            values.append(number)
        return values, None

    def predict(values):
        probs = model.predict_proba([values])[0]
        best = int(probs.argmax())
        return {
            "species": target_names[best],
            "confidence": round(float(probs[best]) * 100, 1),
            "probabilities": {
                name: round(float(p) * 100, 1) for name, p in zip(target_names, probs)
            },
        }

    def save(values, result):
        db = get_db()
        db.execute(
            "INSERT INTO predictions (sepal_length, sepal_width, petal_length, petal_width,"
            " species, confidence) VALUES (?, ?, ?, ?, ?, ?)",
            (*values, result["species"], result["confidence"]),
        )
        db.commit()

    # ---------- web pages ----------
    @app.route("/", methods=["GET", "POST"])
    def index():
        result = error = None
        form = request.form if request.method == "POST" else {}
        if request.method == "POST":
            values, error = parse_values(request.form)
            if not error:
                result = predict(values)
                save(values, result)
        return render_template(
            "index.html", features=FEATURES, form=form, result=result, error=error,
            accuracy=bundle.get("accuracy"),
        )

    @app.get("/history")
    def history():
        rows = get_db().execute(
            "SELECT * FROM predictions ORDER BY id DESC LIMIT 50"
        ).fetchall()
        return render_template("history.html", rows=rows)

    @app.post("/history/clear")
    def clear_history():
        db = get_db()
        db.execute("DELETE FROM predictions")
        db.commit()
        return redirect(url_for("history"))

    # ---------- JSON API ----------
    @app.get("/api/health")
    def health():
        return jsonify(status="ok", classes=target_names)

    @app.post("/api/predict")
    def api_predict():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(error="Send a JSON object."), 400
        values, error = parse_values(data)
        if error:
            return jsonify(error=error), 400
        result = predict(values)
        save(values, result)
        return jsonify(result)

    @app.errorhandler(404)
    def not_found(e):
        if request.path.startswith("/api/"):
            return jsonify(error="Not found"), 404
        return render_template("404.html"), 404

    return app


if __name__ == "__main__":
    create_app().run(debug=True)
