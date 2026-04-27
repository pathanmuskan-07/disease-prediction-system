from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)

model = pickle.load(open("model.pkl", "rb"))

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    f1 = int(request.form["f1"])
    f2 = int(request.form["f2"])
    f3 = int(request.form["f3"])
    f4 = int(request.form["f4"])

    # input for model
    input_data = np.array([[f1, f2, f3, f4]])

    # prediction
    prediction = model.predict(input_data)[0]

    # confidence score
    confidence = model.predict_proba(input_data).max()
    confidence = round(confidence * 100, 2)

    result = f"Disease: {prediction} | Confidence: {confidence}%"

    return render_template("index.html", result=result)


if __name__ == "__main__":
    app.run(debug=True)