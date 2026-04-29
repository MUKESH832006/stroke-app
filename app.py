from flask import Flask, request, jsonify
from flask_cors import CORS
import pickle
import pandas as pd

app = Flask(__name__)
CORS(app)  # 🔥 FIXES CORS ERROR

# Load model files
model = pickle.load(open("model.pkl", "rb"))
scaler = pickle.load(open("scaler.pkl", "rb"))
columns = pickle.load(open("columns.pkl", "rb"))

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        print("Received data:", data)  # Debug

        # Default values (important)
        default_data = {
            "gender": "Male",
            "age": 30,
            "hypertension": 0,
            "heart_disease": 0,
            "ever_married": "No",
            "work_type": "Private",
            "Residence_type": "Urban",
            "avg_glucose_level": 100,
            "bmi": 25,
            "smoking_status": "never smoked"
        }

        # Merge user input
        default_data.update(data)

        # Convert to DataFrame
        input_df = pd.DataFrame([default_data])

        # One-hot encoding
        input_df = pd.get_dummies(input_df)

        # Match training columns
        input_df = input_df.reindex(columns=columns, fill_value=0)

        # Scale
        input_scaled = scaler.transform(input_df)

        # Predict
        prediction = model.predict(input_scaled)[0]
        probability = model.predict_proba(input_scaled)[0][1]

        result = "High Risk of Stroke" if prediction == 1 else "Low Risk / Safe"

        return jsonify({
            "result": result,
            "probability": round(float(probability) * 100, 2)
        })

    except Exception as e:
        print("Error:", e)
        return jsonify({"error": str(e)})


if __name__ == "__main__":
    app.run(debug=True)