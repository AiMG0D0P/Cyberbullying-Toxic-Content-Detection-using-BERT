# 🛡️SURAKSHA KAVACH (Cyber Security Threat Detection using BERT)

An **AI-powered NLP content moderation system** designed to detect toxic and abusive text in **English and Hinglish (Romanized Hindi)**. The system uses a fine-tuned **BERT Transformer model** to classify user-generated text as **Toxic** or **Non-Toxic** and provides real-time predictions through a Flask-based web interface.

## 🎯 Project Overview

Online communication frequently contains abusive, offensive, or deliberately obfuscated language. Traditional keyword filters struggle with spelling variations, contextual language, and Hinglish expressions.

This project implements an end-to-end NLP pipeline covering:

**Dataset Generation → Data Augmentation → Preprocessing → BERT Fine-Tuning → Evaluation → Inference → Web Integration**

The final model achieved **99.22% validation accuracy** on the project's validation dataset.

## 📊 Model Performance

| Metric              |                    Result |
| ------------------- | ------------------------: |
| Validation Accuracy |                **99.22%** |
| Classification Type |                    Binary |
| Classes             |         Toxic / Non-Toxic |
| NLP Architecture    |                      BERT |
| Framework           |                   PyTorch |
| Model Library       | Hugging Face Transformers |

> **Note:** The 99.22% result was obtained on the project's synthetic/custom validation split. Performance on large-scale real-world conversations may differ and requires further benchmarking.

## 🧠 Model Architecture

The project uses a **pretrained BERT model** rather than training a Transformer from scratch.

BERT-Base consists of:

* **12 Transformer Encoder blocks**
* **12 self-attention heads per encoder**
* **768-dimensional hidden representations**
* Approximately **110M parameters**
* A task-specific **sequence classification head** for Toxic/Non-Toxic prediction

The pretrained BERT parameters provide general language representations, while fine-tuning adapts those representations to toxicity classification.

### Prediction Pipeline

```text
User Text
   ↓
BERT Tokenizer
   ↓
Input IDs + Attention Mask
   ↓
Pretrained BERT Encoder
   ↓
Contextual [CLS] Representation
   ↓
Classification Head
   ↓
Logits
   ↓
Softmax
   ↓
Toxic / Non-Toxic
```

## 📁 Custom Hinglish Dataset

A custom dataset was generated to provide examples of **English and Romanized-Hindi/Hinglish toxicity**.

Each record follows the structure:

```text
text,label
"Toxic example",1
"Normal conversation",0
```

Where:

* `1` → Toxic / Abusive
* `0` → Non-Toxic / Clean

The generated dataset contained approximately **1.2K+ samples** before the training/validation split.

## 🔄 Data Augmentation

Real-world users frequently modify offensive words to bypass traditional moderation systems. The dataset generator therefore introduces several text perturbations.

Examples include:

```text
word
WORD
wooord
w0rd
w o r d
word!!
wo rd
```

Augmentation techniques include:

* Character repetition
* Random spacing
* Leetspeak substitutions
* Character swapping
* Capitalization variations
* Punctuation noise
* Common spelling distortions
* Contextual sentence templates

This exposes the classifier to more diverse representations than simply training on a list of prohibited keywords.

## ⚙️ Training Pipeline

The dataset is divided into training and validation subsets using a **stratified split** to preserve class distribution.

During fine-tuning:

1. Raw text is passed through the BERT tokenizer.
2. Text is converted into token IDs and attention masks.
3. Tokenized batches are passed through BERT.
4. The classification head generates two output logits.
5. Classification loss measures prediction error.
6. Backpropagation calculates gradients.
7. **AdamW** updates model parameters.
8. Training continues across multiple epochs.
9. Validation data measures generalization performance.

A small learning rate is used during fine-tuning to adapt pretrained representations without aggressively overwriting BERT's existing language knowledge.

## 💻 Real-Time Inference

After training, the model and tokenizer are stored locally and can be loaded without retraining.

The inference pipeline accepts new text and returns:

```text
Input:
"Example message"

Prediction:
Toxic / Non-Toxic

Confidence:
Model probability
```

PyTorch's `torch.no_grad()` is used during inference because gradients are unnecessary, reducing memory and computational overhead.

## 🌐 Flask Web Application

A lightweight **Flask frontend/backend integration** was developed to demonstrate real-time model inference.

Users can:

1. Open the local web application.
2. Enter a sentence.
3. Submit the text for analysis.
4. Receive an immediate Toxic/Non-Toxic classification.

The architecture follows:

```text
Browser
   ↓
HTML Form
   ↓
Flask Backend
   ↓
BERT Inference
   ↓
Prediction
   ↓
Flask Response
   ↓
Browser
```

## 🛠️ Technology Stack

* **Python**
* **PyTorch**
* **Hugging Face Transformers**
* **BERT**
* **Pandas**
* **Scikit-learn**
* **Flask**
* **HTML/CSS**
* **Jupyter / PyCharm**

## 📂 Project Structure

```text
Project/
│
├── DataSet/
│   └── hinglish_toxic.csv
│
├── CSVs/
│   ├── train_clean.csv
│   └── test_clean.csv
│
├── Models/
│   └── bert_hinglish_model/
│
├── Scripts/
│   ├── dataset generation
│   ├── preprocessing
│   ├── training
│   └── inference
│
├── templates/
│   └── index.html
│
├── Logs/
├── Results/
├── Config/
├── Utils/
├── Extension/
│
└── app.py
```

## 🚀 Future Scope

The current implementation establishes the core NLP classification and inference pipeline. Future development can extend it into a more complete real-world moderation system.

Planned improvements include:

* **Chrome Extension Integration** to detect and highlight abusive messages directly on supported web applications.
* **WhatsApp Web moderation prototype** through browser-side DOM monitoring where technically feasible.
* **Automatic masking** of detected abusive content using formats such as `*******`.
* **Toxic word highlighting** instead of only sentence-level classification.
* **Multi-class classification** for categories such as toxicity, threats, harassment, hate speech, and severe abuse.
* **Sentiment Analysis** alongside toxicity classification.
* Expansion of the dataset using larger, manually validated **English/Hinglish conversational datasets**.
* Better handling of sarcasm, code-mixed language, emojis, deliberate obfuscation, and conversation-level context.
* **REST API deployment** for integration with websites, chat systems, and moderation platforms.
* Model optimization and distillation for **lower-latency inference**.
* Explainable AI techniques to indicate which portions of a message contributed most strongly to a prediction.

## ⚠️ Current Limitations

The current dataset is relatively small and contains a substantial amount of **synthetically generated/augmented data**. Consequently, the high validation accuracy should not be interpreted as equivalent performance on unrestricted real-world social media or messaging traffic.

Future versions should be evaluated against larger independent test datasets containing naturally occurring Hinglish conversations.

## 🔮 Long-Term Vision

The long-term objective is to evolve the project from a standalone text classifier into an **AI-powered real-time content moderation layer** capable of identifying, highlighting, masking, and categorizing harmful communication across browser-based messaging and social platforms.
