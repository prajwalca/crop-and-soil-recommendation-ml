from flask import Flask, render_template, request, redirect, url_for
from source_code.app_logic import recommend_crop
import os

app = Flask(__name__)

UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


@app.route("/", methods=["GET"])
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    # ---------- FORM DATA ----------
    N = float(request.form["N_Value"])
    P = float(request.form["Potassium"])
    K = float(request.form["potash"])
    temperature = float(request.form["temperature"])
    humidity = float(request.form["humidity"])
    ph = float(request.form["ph"])
    rainfall = float(request.form["rainfall"])

    # ---------- IMAGE ----------
    image = request.files["image"]
    image_name = image.filename
    image_path = os.path.join(app.config["UPLOAD_FOLDER"], image_name)
    image.save(image_path)

    # ---------- ML PIPELINE ----------
    result = recommend_crop(
        image_path=image_path,
        N=N, P=P, K=K,
        temperature=temperature,
        humidity=humidity,
        ph=ph,
        rainfall=rainfall
    )

    return render_template(
        "output.html",
        result=result,
        image_name=image_name
    )


if __name__ == "__main__":
    app.run(debug=True)





