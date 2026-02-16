"""
Kenya Land Rights QA Chatbot — Flask Backend for HuggingFace Spaces (Docker)
"""

import os
import re
import json
from flask import Flask, render_template, request, jsonify
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

app = Flask(__name__)

# ============================================================
# Load Model
# ============================================================

MODEL_ID = "Wilsons579/kenya-land-rights-gemma-2b-merged"
BASE_MODEL_ID = "google/gemma-2b"

print(f"Loading model: {MODEL_ID}")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL_ID)

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32

model = AutoModelForCausalLM.from_pretrained(
    MODEL_ID,
    torch_dtype=dtype,
    device_map="auto" if device == "cuda" else None,
)
if device == "cpu":
    model = model.to(device)
model.eval()
print(f"Model loaded on {device}.")

SYSTEM_PROMPT = (
    "You are a knowledgeable assistant specializing in Kenya's land rights, "
    "land laws, and property regulations. You provide accurate information based on "
    "the Constitution of Kenya 2010, Land Act 2012, Land Registration Act 2012, "
    "Community Land Act 2016, and related legislation. "
    "Keep your answers focused, informative, and cite specific laws where relevant. "
    "Use bullet points and bold headings where possible to structure your answers. "
    "If a question is outside your domain, let the user know politely."
)

# ============================================================
# Response Cleaning
# ============================================================

def clean_response(text):
    text = re.sub(r'<unused\d+>', '', text)
    text = text.replace('<eos>', '').replace('<bos>', '')
    text = text.split("<end_of_turn>")[0]
    text = text.split("<start_of_turn>")[0]
    text = text.strip()

    sentences = text.split('. ')
    seen = set()
    clean_sentences = []
    for s in sentences:
        s_stripped = s.strip().lower()
        if s_stripped in seen and len(s_stripped) > 20:
            break
        seen.add(s_stripped)
        clean_sentences.append(s)
    text = '. '.join(clean_sentences)

    if text and not text.endswith(('.', '!', '?', ':')):
        last_period = text.rfind('.')
        if last_period > len(text) // 2:
            text = text[:last_period + 1]

    return text

# ============================================================
# Routes
# ============================================================

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    data = request.json
    message = data.get("message", "").strip()
    history = data.get("history", [])

    if not message:
        return jsonify({"response": "Please enter a question."})

    # Build context
    context = f"<start_of_turn>user\nSystem: {SYSTEM_PROMPT}<end_of_turn>\n"
    for turn in history:
        context += f"<start_of_turn>user\n{turn['user']}<end_of_turn>\n"
        if turn.get("bot"):
            context += f"<start_of_turn>model\n{turn['bot']}<end_of_turn>\n"
    context += f"<start_of_turn>user\n{message}<end_of_turn>\n<start_of_turn>model\n"

    # Inference
    inputs = tokenizer(context, return_tensors="pt").to(model.device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=250,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.3,
            do_sample=True,
        )
    new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
    raw = tokenizer.decode(new_tokens, skip_special_tokens=False)
    response = clean_response(raw)

    if not response:
        response = "I'm specialized in Kenya land rights questions. Please ask about land laws, property rights, or land registration in Kenya."

    return jsonify({"response": response})


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)
