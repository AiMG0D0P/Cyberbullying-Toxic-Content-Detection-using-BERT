from flask import Flask, render_template, request
from transformers import BertTokenizer, BertForSequenceClassification
import torch

# Initialize Flask app
app = Flask(__name__)

# === Load your fine-tuned BERT model ===
MODEL_PATH = r"C:\Cyber Security Project\Project\Models\bert_hinglish_model"

print("🔄 Loading model and tokenizer...")
tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()
print("✅ Model loaded successfully!")

# === Prediction function ===
def predict_toxicity(text):
    inputs = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
    with torch.no_grad():
        outputs = model(**inputs)
        probs = torch.softmax(outputs.logits, dim=1)
        predicted_class = torch.argmax(probs, dim=1).item()
        confidence = probs[0][predicted_class].item()
    return predicted_class, confidence

# === Flask routes ===
@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    text = request.form.get("user_input")
    if not text.strip():
        return render_template("index.html", result="⚠️ Please enter some text!")

    label, conf = predict_toxicity(text)
    if label == 1:
        result = f"🚨 Toxic Sentence (Confidence: {conf:.2f})"
    else:
        result = f"✅ Clean Sentence (Confidence: {conf:.2f})"
    return render_template("index.html", result=result, user_input=text)

# === Run the Flask app ===
if __name__ == "__main__":
    # Run inside PyCharm terminal — will show a local URL like http://127.0.0.1:5000
    app.run(debug=True)
