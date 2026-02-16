"""
Kenya Land Rights QA Chatbot — Gradio Interface

This app uses the HuggingFace Inference API to query the fine-tuned
Gemma-2B model (merged LoRA) for answering questions about Kenya's land rights,
laws, and property regulations.

Usage:
    1. Create a .env file with HF_TOKEN=your_huggingface_token
    2. Run: python app.py

Prerequisites:
    - Run notebook.ipynb first to train, merge, and push the model to HuggingFace Hub
    - pip install gradio requests python-dotenv
"""

import os
import requests
import gradio as gr
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# ============================================================
# Configuration
# ============================================================

HF_TOKEN = os.environ.get("HF_TOKEN")

if not HF_TOKEN:
    raise ValueError(
        "Missing HF_TOKEN. Please create a .env file with:\n"
        "  HF_TOKEN=your-huggingface-token"
    )

# Merged fine-tuned model (LoRA merged into Gemma-2B)
HF_REPO = os.environ.get("HF_REPO", "Wilsons579/kenya-land-rights-gemma-2b-merged")
API_URL = f"https://router.huggingface.co/hf-inference/models/{HF_REPO}"
HEADERS = {
    "Authorization": f"Bearer {HF_TOKEN}",
    "Content-Type": "application/json",
}

SYSTEM_PROMPT = (
    "You are a knowledgeable assistant specializing in Kenya's land rights, "
    "land laws, and property regulations. You provide accurate information based on "
    "the Constitution of Kenya 2010, Land Act 2012, Land Registration Act 2012, "
    "Community Land Act 2016, and related legislation. "
    "Keep your answers focused, informative, and cite specific laws where relevant. "
    "If a question is outside your domain, let the user know politely."
)

# ============================================================
# API Query Function
# ============================================================

def query_model(prompt, max_new_tokens=300):
    """Send a prompt to the HuggingFace Inference API and return the response."""
    payload = {
        "inputs": prompt,
        "parameters": {
            "max_new_tokens": max_new_tokens,
            "temperature": 0.7,
            "top_p": 0.9,
            "repetition_penalty": 1.15,
            "do_sample": True,
            "return_full_text": False,
        },
    }

    response = requests.post(API_URL, headers=HEADERS, json=payload, timeout=120)

    if response.status_code == 200:
        result = response.json()
        if isinstance(result, list) and len(result) > 0:
            return result[0].get("generated_text", "")
        return str(result)
    elif response.status_code == 503:
        return "The model is currently loading. Please try again in a minute."
    else:
        return f"Error {response.status_code}: {response.text}"

# ============================================================
# Chat Function
# ============================================================

def chat_respond(message, history):
    """Generate a response for the Gradio chat interface via the HF API."""
    # Build conversation using Gemma chat template
    context = f"<start_of_turn>user\nSystem: {SYSTEM_PROMPT}<end_of_turn>\n"

    for msg in history:
        if msg["role"] == "user":
            context += f"<start_of_turn>user\n{msg['content']}<end_of_turn>\n"
        elif msg["role"] == "assistant":
            context += f"<start_of_turn>model\n{msg['content']}<end_of_turn>\n"

    context += f"<start_of_turn>user\n{message}<end_of_turn>\n<start_of_turn>model\n"

    raw_response = query_model(context)

    # Clean up end-of-turn markers
    response = raw_response.split("<end_of_turn>")[0].strip()
    response = response.split("<start_of_turn>")[0].strip()

    return response if response else "I couldn't generate a response. Please try again."

# ============================================================
# Custom CSS — Kenya Theme
# ============================================================

CUSTOM_CSS = """
/* ── Kenya flag banner ── */
.kenya-banner {
    background: linear-gradient(180deg,
        #000000 0%, #000000 30%,
        #BB1A1A 30%, #BB1A1A 50%,
        #FFFFFF 50%, #FFFFFF 55%,
        #006B3F 55%, #006B3F 100%);
    padding: 32px 24px 28px;
    border-radius: 12px;
    text-align: center;
    margin-bottom: 16px;
    position: relative;
}
.kenya-banner h1 {
    color: #FFFFFF !important;
    font-size: 2rem !important;
    font-weight: 800 !important;
    margin: 0 0 4px 0 !important;
    text-shadow: 0 2px 8px rgba(0,0,0,0.5);
    letter-spacing: 0.5px;
}
.kenya-banner p {
    color: #f0f0f0 !important;
    font-size: 0.95rem !important;
    margin: 0 !important;
    text-shadow: 0 1px 4px rgba(0,0,0,0.5);
    max-width: 640px;
    margin-left: auto !important;
    margin-right: auto !important;
}

/* ── Chat bubbles ── */
.chatbot .message.bot {
    background: #e8f5e9 !important;
    border-left: 3px solid #006B3F !important;
}
.chatbot .message.user {
    background: #f5f5f5 !important;
    border-right: 3px solid #BB1A1A !important;
}

/* ── Send button ── */
button.primary {
    background: #006B3F !important;
    border: none !important;
    color: #fff !important;
    font-weight: 600 !important;
}
button.primary:hover {
    background: #005a34 !important;
}

/* ── Example pills ── */
.examples-row button {
    border: 1.5px solid #006B3F !important;
    color: #006B3F !important;
    border-radius: 20px !important;
    font-size: 0.85rem !important;
    padding: 6px 16px !important;
    background: #f0faf4 !important;
    transition: all 0.2s ease;
}
.examples-row button:hover {
    background: #006B3F !important;
    color: #fff !important;
}

/* ── Footer ── */
.kenya-footer {
    text-align: center;
    color: #888;
    font-size: 0.8rem;
    padding: 12px 0 4px;
    border-top: 1px solid #e0e0e0;
    margin-top: 8px;
}
"""

# ============================================================
# Gradio Interface
# ============================================================

examples = [
    "What are the three classifications of land in Kenya?",
    "Can foreigners own land in Kenya?",
    "How do I register land in Kenya?",
    "What is adverse possession under Kenya law?",
    "What rights do women have to own land in Kenya?",
    "How are community land disputes resolved?",
    "What is the difference between freehold and leasehold?",
    "My neighbor built a fence on my land. What can I do?",
]

with gr.Blocks(css=CUSTOM_CSS, title="Kenya Land Rights QA Chatbot") as demo:
    # ── Header banner ──
    gr.HTML("""
        <div class="kenya-banner">
            <h1>Kenya Land Rights QA Chatbot</h1>
            <p>Ask questions about Kenya's land rights, laws &amp; property regulations.
            Powered by Gemma-2B fine-tuned on Kenya's Constitution, Land Act 2012,
            Land Registration Act 2012 &amp; Community Land Act 2016.</p>
        </div>
    """)

    chatbot = gr.Chatbot(
        label="Chat",
        height=460,
        type="messages",
        elem_classes=["chatbot"],
        show_copy_button=True,
    )
    with gr.Row():
        txt = gr.Textbox(
            placeholder="Ask about Kenya land rights, e.g. 'Can foreigners own land?'",
            show_label=False,
            scale=8,
            container=False,
        )
        send_btn = gr.Button("Send", variant="primary", scale=1)

    # ── Examples ──
    with gr.Row(elem_classes=["examples-row"]):
        gr.Examples(
            examples=[[e] for e in examples],
            inputs=[txt],
            label="Try these questions:",
        )

    # ── Footer ──
    gr.HTML('<div class="kenya-footer">Built with Gemma-2B + LoRA | Fine-tuned on Kenya land legislation | University project</div>')

    # ── Event wiring (Gradio 6.x — dict history) ──
    def user_submit(message, history):
        if not message.strip():
            return "", history
        history = history + [{"role": "user", "content": message}]
        return "", history

    def bot_reply(history):
        user_msg = history[-1]["content"]
        past = history[:-1]
        response = chat_respond(user_msg, past)
        history = history + [{"role": "assistant", "content": response}]
        return history

    txt.submit(user_submit, [txt, chatbot], [txt, chatbot], queue=False).then(
        bot_reply, chatbot, chatbot
    )
    send_btn.click(user_submit, [txt, chatbot], [txt, chatbot], queue=False).then(
        bot_reply, chatbot, chatbot
    )

if __name__ == "__main__":
    demo.launch(share=True, debug=False)
