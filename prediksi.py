
import joblib

MODEL_PATH = "models/spam-classifier.joblib"

model = joblib.load(MODEL_PATH)

def predict_message(message: str):
    prediction = model.predict([message])[0]
    probabilities = model.predict_proba([message])[0]

    confidence = max(probabilities) * 100

    return {
        "message": message,
        "prediction": prediction,
        "confidence": round(confidence, 2)
    }

if __name__ == "__main__":
    while True:
        message = input("\nMasukkan pesan (exit untuk keluar): ")

        if message.lower() == "exit":
            break

        result = predict_message(message)

        print(f"Prediction : {result['prediction'].upper()}")
        print(f"Confidence : {result['confidence']}%")
