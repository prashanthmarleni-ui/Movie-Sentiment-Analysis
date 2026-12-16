
from flask import Flask, render_template, request
from transformers import AutoTokenizer, AutoModelForSequenceClassification
import torch
import os
import time

app = Flask(__name__)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model")
device = torch.device("cpu")

tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_PATH)
model.to(device)
model.eval()


@app.route("/", methods=["GET", "POST"])
def home():

    sentiment = None
    confidence = None
    negative_probability = None
    positive_probability = None
    review = ""
    error = None
    prediction_time = None

    if request.method == "POST":

        review = request.form.get("review", "").strip()

        if not review:
            error = "Please enter a movie review."

        else:
            inputs = tokenizer(
                review,
                return_tensors="pt",
                truncation=True,
                padding=True,
                max_length=128
            )

            start_time = time.perf_counter()

            with torch.no_grad():
                outputs = model(**inputs)
                probabilities = torch.softmax(outputs.logits, dim=1)

            end_time = time.perf_counter()

            prediction_time = round(
                (end_time - start_time) * 1000, 2
            )

            prediction = torch.argmax(
                probabilities, dim=1
            ).item()

            sentiment = "Positive" if prediction == 1 else "Negative"

            confidence = round(
                probabilities[0][prediction].item() * 100, 2
            )

            negative_probability = round(
                probabilities[0][0].item() * 100, 2
            )

            positive_probability = round(
                probabilities[0][1].item() * 100, 2
            )

    return render_template(
        "index.html",
        sentiment=sentiment,
        confidence=confidence,
        negative_probability=negative_probability,
        positive_probability=positive_probability,
        review=review,
        error=error,
        prediction_time=prediction_time
    )


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
