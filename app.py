"""
Information Disorder Detection System — IDDS
Layer 1 : TF-IDF + Logistic Regression  (local)
Layer 2 : GloVe + BiLSTM                (local)
Layer 3 : RoBERTa via HuggingFace API   (remote)

Run:
    pip install streamlit joblib tensorflow lime requests pillow pytesseract python-dotenv
    streamlit run app.py
"""

import os, re, json, requests
import numpy as np
import streamlit as st
from PIL import Image
from dotenv import load_dotenv

load_dotenv()
HF_TOKEN = os.getenv("HF_TOKEN", "")

# ── paths (relative to this file) ─────────────────────────────────────────────
L1_MODEL      = "layer1/layer1_lr_model.pkl"
L1_VECTORIZER = "layer1/layer1_tfidf.pkl"
L2_MODEL      = "layer2/L2_BiLSTM_model_fixed.keras"
L2_TOKENIZER  = "layer2/L2_BiLSTM_tokenizer.pkl"
L2_ENCODER    = "layer2/label_encoder.json"
L2_MAX_LEN    = 50
HF_API_URL    = "https://router.huggingface.co/hf-inference/models/hamzab/roberta-fake-news-classification"

# ── Wardle label descriptions ──────────────────────────────────────────────────
WARDLE = {
    "TRUE":        "Reliable Information",
    "FALSE":       "Fabricated Content",
    "fake":        "Fabricated Content",
    "real":        "Reliable Information",
    "pants-fire":  "Fabricated Content",
    "false":       "Fabricated Content",
    "barely-true": "Misleading Content",
    "half-true":   "Misleading Content",
    "mostly-true": "Minor False Context",
    "true":        "Reliable Information",
    "FAKE":        "Fabricated Content",
    "REAL":        "Reliable Information",
    "LABEL_0":     "Fabricated Content",
    "LABEL_1":     "Reliable Information",
}

DANGER_COLOUR = {
    "Fabricated Content":  "#E24B4A",
    "Misleading Content":  "#EF6C00",
    "Minor False Context": "#F9A825",
    "Reliable Information":"#1D9E75",
}

# ══════════════════════════════════════════════════════════════════════════════
# Loaders  (cached so they load once)
# ══════════════════════════════════════════════════════════════════════════════

@st.cache_resource
def load_layer1():  # type: ignore
    import joblib  # type: ignore
    model = joblib.load(L1_MODEL)
    vec   = joblib.load(L1_VECTORIZER)
    return model, vec

@st.cache_resource
def load_layer2():  # type: ignore
    import joblib  # type: ignore
    from tensorflow.keras.models import load_model as km  # type: ignore
    from tensorflow.keras.preprocessing.text import tokenizer_from_json  # type: ignore
    model = km(L2_MODEL, safe_mode=False)
    # support both .pkl and .json tokenizer
    if L2_TOKENIZER.endswith(".pkl"):
        tok = joblib.load(L2_TOKENIZER)
    else:
        with open(L2_TOKENIZER) as f:
            tok = tokenizer_from_json(f.read())
    with open(L2_ENCODER) as f:
        enc = json.load(f)               # {0: "false", 1: "half-true", ...}
    enc = {int(k): v for k, v in enc.items()}
    return model, tok, enc

# ══════════════════════════════════════════════════════════════════════════════
# Text cleaning
# ══════════════════════════════════════════════════════════════════════════════

def clean(text: str) -> str:
    text = text.lower().strip()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

# ══════════════════════════════════════════════════════════════════════════════
# Prediction functions
# ══════════════════════════════════════════════════════════════════════════════

def predict_l1(text: str):
    model, vec = load_layer1()
    x     = vec.transform([clean(text)])
    proba = model.predict_proba(x)[0]
    classes = model.classes_                   # e.g. ["Fake","Real"]
    idx   = int(np.argmax(proba))
    label_map = {0: "fake", 1: "real", "0": "fake", "1": "real"}
    label = label_map.get(classes[idx], str(classes[idx]).lower())
    conf  = float(proba[idx])
    return label, conf, {str(c).lower(): float(p) for c, p in zip(classes, proba)}

def predict_l2(text: str):  # type: ignore
    from tensorflow.keras.preprocessing.sequence import pad_sequences  # type: ignore
    model, tok, enc = load_layer2()
    seq    = tok.texts_to_sequences([clean(text)])
    padded = pad_sequences(seq, maxlen=L2_MAX_LEN, padding="post", truncating="post")
    proba  = model.predict(padded, verbose=0)[0]
    idx    = int(np.argmax(proba))
    label  = enc[idx]
    conf   = float(proba[idx])
    return label, conf, {enc[i]: float(proba[i]) for i in range(len(proba))}

def predict_l3(text: str):  # type: ignore
    headers = {
        "Authorization": f"Bearer {HF_TOKEN}",
        "Content-Type": "application/json"
    }
    response = requests.post(  # type: ignore
        HF_API_URL,
        headers=headers,
        json={"inputs": text},
        timeout=10
    )
    if response.status_code != 200:
        st.error(f"HuggingFace API error {response.status_code}: {response.text}")
        return None, None, None
    data = response.json()  # type: ignore
    if isinstance(data, list) and isinstance(data[0], list):
        data = data[0]
    best  = max(data, key=lambda x: x["score"])
    label = best["label"]
    conf  = float(best["score"])
    probs = {d["label"]: float(d["score"]) for d in data}
    return label, conf, probs

# ══════════════════════════════════════════════════════════════════════════════
# LIME explanation
# ══════════════════════════════════════════════════════════════════════════════

def lime_explain(text: str, layer: int, class_names: list) -> list:  # type: ignore
    """Returns list of (word, weight) tuples."""
    from lime.lime_text import LimeTextExplainer  # type: ignore

    explainer = LimeTextExplainer(class_names=class_names)

    if layer == 1:
        model, vec = load_layer1()
        def predict_fn(texts):
            return model.predict_proba(vec.transform([clean(t) for t in texts]))

    elif layer == 2:
        from tensorflow.keras.preprocessing.sequence import pad_sequences # type: ignore
        m, tok, enc = load_layer2()
        def predict_fn(texts):
            seqs   = tok.texts_to_sequences([clean(t) for t in texts])
            padded = pad_sequences(seqs, maxlen=L2_MAX_LEN,
                                   padding="post", truncating="post")
            return m.predict(padded, verbose=0)

    else:  # layer 3 — wrap API
        def predict_fn(texts):
            results = []
            for t in texts:
                _, _, probs = predict_l3(t)
                if probs is None:
                    results.append([0.5, 0.5])
                else:
                    vals = list(probs.values())
                    results.append(vals)
            return np.array(results)

    exp = explainer.explain_instance(
        text, predict_fn, num_features=10, num_samples=50
    )
    return exp.as_list()          # [(word, weight), ...]

# ══════════════════════════════════════════════════════════════════════════════
# UI helpers
# ══════════════════════════════════════════════════════════════════════════════

def render_result(label: str, conf: float, probs: dict, layer_name: str):
    wardle = WARDLE.get(label, "Unknown")
    colour = DANGER_COLOUR.get(wardle, "#888")

    st.markdown(f"""
<div style="border:2px solid {colour}; border-radius:10px;
            padding:16px 20px; margin-top:12px; background:#1a1a1a;">
  <div style="font-size:11px; color:#aaa; margin-bottom:4px;">{layer_name}</div>
  <div style="font-size:22px; font-weight:700; color:{colour};">
      {label.upper()}
  </div>
  <div style="font-size:13px; color:#ccc; margin-top:4px;">
      {wardle}
  </div>
  <div style="margin-top:12px;">
""", unsafe_allow_html=True)

    # Confidence bar
    st.progress(conf, text=f"Confidence: {conf*100:.1f}%")

    # All class probabilities
    if probs:
        with st.expander("All class probabilities"):
            for lbl, p in sorted(probs.items(), key=lambda x: x[1], reverse=True):
                st.markdown(f"`{lbl}` &nbsp; {p*100:.1f}%")
                st.progress(p)

    st.markdown("</div></div>", unsafe_allow_html=True)

    if conf < 0.60:
        st.warning(f"⚠️ Confidence below 60% — consider running a higher layer for a deeper analysis.")


def render_lime(lime_weights: list):
    """Render LIME word highlights as coloured HTML spans."""
    if not lime_weights:
        return

    st.markdown("#### 🔍 LIME — Word-level Explanation")
    st.caption("Green = pushed towards REAL/TRUE · Red = pushed towards FAKE/FALSE · Intensity = weight")

    # Build word → colour mapping
    max_w = max(abs(w) for _, w in lime_weights) or 1

    spans = []
    for word, weight in lime_weights:
        intensity = int(abs(weight) / max_w * 200)
        if weight > 0:   # towards fake/false
            colour = f"rgba(226,75,74,{abs(weight)/max_w:.2f})"
            text_c = "#fff" if intensity > 80 else "#eee"
        else:            # towards real/true
            colour = f"rgba(29,158,117,{abs(weight)/max_w:.2f})"
            text_c = "#fff" if intensity > 80 else "#eee"
        spans.append(
            f'<span style="background:{colour}; color:{text_c}; '
            f'padding:2px 5px; border-radius:4px; margin:2px; '
            f'font-size:15px; display:inline-block;">'
            f'{word}</span>'
        )

    st.markdown(" ".join(spans), unsafe_allow_html=True)

    # Sorted bar chart
    words   = [w for w, _ in lime_weights]
    weights = [v for _, v in lime_weights]
    colours = ["#E24B4A" if v > 0 else "#1D9E75" for v in weights]

    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 3))
    fig.patch.set_facecolor("#0e1117")
    ax.set_facecolor("#0e1117")
    bars = ax.barh(words, weights, color=colours, height=0.6)
    ax.axvline(0, color="#555", linewidth=0.8)
    ax.tick_params(colors="white", labelsize=9)
    ax.spines[:].set_color("#333")
    ax.set_xlabel("Weight  (+ = fake  /  − = real)", color="#aaa", fontsize=9)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close()


def ocr_extract(img: Image.Image) -> str:
    try:
        import pytesseract  # type: ignore
        return pytesseract.image_to_string(img).strip()
    except Exception as e:
        st.error(f"OCR failed: {e}. Make sure tesseract is installed: sudo apt install tesseract-ocr")
        return ""

# ══════════════════════════════════════════════════════════════════════════════
# Main UI
# ══════════════════════════════════════════════════════════════════════════════

st.title("Information Disorder Detection System - using Cascade Architecture")
st.caption("CSE (Data Science) · SSIT · 23DS032 · 23DS052")

st.markdown("---")

# ── Sidebar: layer selector ───────────────────────────────────────────────────
with st.sidebar:
    st.header("Detection Layer")
    layer = st.radio(
        "Choose a layer",
        options=[1, 2, 3],
        format_func=lambda x: {
            1: "Layer 1 — TF-IDF + LR  (fast, local)",
            2: "Layer 2 — BiLSTM + GloVe  (deep, local)",
            3: "Layer 3 — RoBERTa via HF API  (transformer)",
        }[x],
        index=0,
    )
    st.markdown("---")
    st.markdown("""
**Layer guide**

| Layer | Model | Best for |
|---|---|---|
| 1 | TF-IDF + LR | Long articles, fast check |
| 2 | BiLSTM | Short claims, nuanced |
| 3 | RoBERTa | Deepest analysis, needs internet |
""")
    run_lime = st.checkbox("Show LIME explanation", value=True)

# ── Input ──────────────────────────────────────────────────────────────────────
input_mode = st.radio("Input type", ["Text", "Image (OCR)"], horizontal=True)

text_input = ""

if input_mode == "Text":
    text_input = st.text_area(
        "Paste a statement or news excerpt",
        height=140,
        placeholder="e.g. The government confirmed that vaccines cause autism in children."
    )
else:
    uploaded = st.file_uploader("Upload image (screenshot, photo)", type=["png","jpg","jpeg"])
    if uploaded:
        img = Image.open(uploaded)
        st.image(img, caption="Uploaded image", width=700)
        with st.spinner("Extracting text via OCR..."):
            text_input = ocr_extract(img)
        if text_input:
            st.success("Text extracted:")
            st.code(text_input)
        else:
            st.warning("OCR returned no text. Try a clearer image.")

# ── Run button ─────────────────────────────────────────────────────────────────
if st.button("Analyse", type="primary", disabled=not text_input.strip()):

    text_input = text_input.strip()

    with st.spinner(f"Running Layer {layer}..."):
        try:
            if layer == 1:
                label, conf, probs = predict_l1(text_input)
                layer_name = "Layer 1 · TF-IDF + Logistic Regression"
                class_names = list(probs.keys())

            elif layer == 2:
                label, conf, probs = predict_l2(text_input)
                layer_name = "Layer 2 · GloVe + BiLSTM (6-class)"
                class_names = list(probs.keys())

            else:
                if not HF_TOKEN:
                    st.error("HF_TOKEN not found in .env file. Add it and restart.")
                    st.stop()
                label, conf, probs = predict_l3(text_input)
                if label is None:
                    st.stop()
                layer_name = "Layer 3 · RoBERTa (hamzab) via HuggingFace API"
                class_names = list(probs.keys())

        except FileNotFoundError as e:
            st.error(f"Model file not found: {e}")
            st.stop()
        except Exception as e:
            st.error(f"Error during prediction: {e}")
            st.stop()

    # Result card
    render_result(label, conf, probs, layer_name)

    # LIME
    if run_lime:
        with st.spinner("Running LIME (300 samples)... ~1-5 minutes"):
            try:
                lime_weights = lime_explain(text_input, layer, class_names)
                render_lime(lime_weights)
            except ImportError:
                st.warning("LIME not installed. Run: pip install lime")
            except Exception as e:
                st.warning(f"LIME failed: {e}")
