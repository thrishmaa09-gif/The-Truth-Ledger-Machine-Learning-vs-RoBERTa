import os
import sys
from flask import Flask, render_template, request

# Add parent directory to sys.path to resolve imports from src/
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.predict import FakeNewsPredictor

app = Flask(__name__)

# Global predictor instance, initialized lazily on the first request
# This keeps the server startup immediate.
predictor_instance = None

def get_predictor():
    """
    Lazy-load and return the global predictor.
    """
    global predictor_instance
    if predictor_instance is None:
        # Initialize default model type as random_forest (fast loading).
        # RoBERTa backend is loaded dynamically inside predict.py only when requested.
        predictor_instance = FakeNewsPredictor(model_type="random_forest")
    return predictor_instance


@app.route("/")
def index():
    """
    Renders the homepage styled as a 1920s newspaper front page.
    """
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Handles news verification and renders the verdict result page.
    """
    try:
        text = request.form.get("text", "").strip()
        model_type = request.form.get("model_type", "random_forest").strip()

        if not text:
            return render_template(
                "index.html",
                error="The printing press requires ink. Please paste a news article to verify."
            )

        # Retrieve predictor and perform prediction with runtime model selection
        predictor = get_predictor()
        result = predictor.predict(text, model_type=model_type)

        return render_template("result.html", result=result, input_text=text)

    except Exception as e:
        app.logger.exception("An error occurred during prediction:")
        return render_template(
            "index.html",
            error=f"Mechanical breakdown in the typesetting room: {str(e)}"
        )


if __name__ == "__main__":
    # Serve locally on port 5000
    app.run(host="127.0.0.1", port=5000, debug=True)
