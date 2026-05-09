from flask import Flask, render_template, request

from predict import predict_url

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def index():
    result = None
    error = None
    url_in = ""

    if request.method == "POST":
        url_in = (request.form.get("url") or "").strip()
        if not url_in:
            error = "Please enter a URL."
        else:
            try:
                label, conf = predict_url(url_in)
                result = {"label": label, "confidence": conf}
            except FileNotFoundError as e:
                error = str(e)
            except ValueError as e:
                error = str(e)
            except Exception as e:
                error = f"Prediction failed: {e}"

    return render_template(
        "index.html",
        result=result,
        error=error,
        url_in=url_in,
    )


if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
