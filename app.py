# app.py - Flask web app for the Spotify popularity ANN
import json
import math
import joblib
import pandas as pd
import tensorflow as tf
from flask import Flask, render_template, request

app = Flask(__name__)

# Load the saved model, scaler and feature names once when the app starts
model = tf.keras.models.load_model("ann_model.keras")
scaler = joblib.load("scaler.pkl")
with open("feature_names.json") as f:
    features = json.load(f)   # same order as training

# Allowed range for each input (min, max)
ranges = {
    "danceability": (0, 1),
    "energy": (0, 1),
    "loudness": (-60, 5),
    "speechiness": (0, 1),
    "acousticness": (0, 1),
    "instrumentalness": (0, 1),
    "liveness": (0, 1),
    "valence": (0, 1),
    "tempo": (0, 250),
    "duration_ms": (1000, 5000000),
}


@app.route("/")
def home():
    return render_template("index.html", features=features, ranges=ranges, values={}, error=None)


@app.route("/predict", methods=["POST"])
def predict():
    values = {}
    numbers = []

    # Validate every input
    for name in features:
        text = request.form.get(name, "").strip()
        values[name] = text

        if text == "":
            error = "Please fill in the field: " + name
            return render_template("index.html", features=features, ranges=ranges, values=values, error=error)

        try:
            number = float(text)
        except ValueError:
            error = "'" + text + "' is not a valid number for: " + name
            return render_template("index.html", features=features, ranges=ranges, values=values, error=error)

        if math.isnan(number) or math.isinf(number):
            error = "Please enter a normal number for: " + name
            return render_template("index.html", features=features, ranges=ranges, values=values, error=error)

        if name in ranges:
            low, high = ranges[name]
            if number < low or number > high:
                error = name + " must be between " + str(low) + " and " + str(high)
                return render_template("index.html", features=features, ranges=ranges, values=values, error=error)

        numbers.append(number)

    # Same preprocessing as training: scale, then predict
    data = pd.DataFrame([numbers], columns=features)
    data_scaled = scaler.transform(data)
    prediction = float(model.predict(data_scaled, verbose=0)[0][0])

    # Popularity is a score from 0 to 100
    prediction = max(0, min(100, prediction))

    return render_template("result.html", prediction=round(prediction, 1), values=values)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)