from flask import Flask, render_template, request
import subprocess
import os

app = Flask(__name__)
app.config['TEMPLATES_AUTO_RELOAD'] = True

models = {
    "Logistic Regression": "Logistic_Regression.py",
    "LSTM": "LSTM_model Keras.py",
    "Naive Bayes": "Naive_Bayes.py",
    "SVM": "Support_Vector.py",
    "BERT": "bertClassify.py",
    "Random Forest": "randomForest.py",
    "Decision Tree": "decisionTree.py",
    "XGBoost": "using_xgboost.py"
}

@app.route("/", methods=["GET", "POST"])
def index():
    accuracy = None
    selected_model = None
    if request.method == "POST":
        selected_model = request.form["model"]
        script_path = models[selected_model]
        result = subprocess.run(["python", script_path], capture_output=True, text=True)
        accuracy = result.stdout.strip()

    return render_template("index.html", models=models.keys(), accuracy=accuracy, selected_model=selected_model)

if __name__ == "__main__":
    if not os.path.exists("static"):
        os.makedirs("static")
    app.run(debug=True)
