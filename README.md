# 😂 MemeFinder AI

**Find the internet meme you look most like — powered by AI image similarity.**

MemeFinder AI is a polished, modern Streamlit application. Upload a selfie,
reaction photo, or any image, and it finds the meme templates that look most
similar to you, ranked by visual similarity.

> 🧠 **Real AI matching.** Every image in `assets/` is embedded with
> **OpenCLIP (ViT-B/32)** and the uploaded photo is ranked against them by cosine
> similarity — so matches are based on genuine visual content (subject, pose,
> facial expression, style). If the AI stack isn't installed, it automatically
> falls back to a lightweight colour/layout matcher so the app always works.

---

## ✨ Features

- 🎨 Modern dark UI with purple/blue gradient accents, rounded cards and soft shadows
- 📁 Upload via drag & drop, file browser, or 📷 camera capture
- 🖼️ Large image preview with a metadata card (filename, resolution, size, format)
- ⏳ Animated processing screen with a progress bar and rotating status messages
- 🎉 Results view: best-match comparison, statistics, match cards, ranking table
- 🤔 "Why this match?" similarity explanation
- 🧩 Clean empty state and graceful error cards
- 🗂️ Placeholder Search History, Settings and About pages

---

## 🧱 Project structure

```
MemeFinder-AI/
├── app.py                  # Streamlit entry point + page routing
├── components/             # Reusable UI modules
│   ├── sidebar.py          # Branding, navigation, system status
│   ├── upload.py           # Upload card, preview, info + error cards
│   ├── loading.py          # Animated processing screen
│   ├── results.py          # Match cards, ranking table, explanation
│   ├── comparison.py       # Best-match "VS" comparison card
│   ├── stats.py            # st.metric statistics row
│   └── about.py            # About page
├── utils/
│   ├── config.py           # Constants & configuration
│   ├── helpers.py          # Image metadata, formatting, placeholders
│   ├── embedder.py         # OpenCLIP image embedder (+ lite fallback)
│   └── backend.py          # find_similar_memes() over assets/ + cached index
├── styles/
│   └── style.css           # Custom theme
├── assets/                 # Your meme images (indexed automatically)
├── models/                 # (reserved) model weights
├── database/               # (reserved) vector index
├── .cache/                 # Auto-generated embedding cache (meme_index.npz)
├── requirements.txt
└── README.md
```

---

## 🚀 Getting started

```powershell
# 1. (Optional) create a virtual environment
python -m venv .venv
.venv\Scripts\Activate.ps1

# 2. Install dependencies
pip install -r requirements.txt

# 3. Run the app
streamlit run app.py
```

The app opens at <http://localhost:8501>.

---

## 🔌 How matching works

1. **Add memes** — drop image files (PNG/JPG/JPEG/WEBP) into `assets/`.
2. **Indexing** — on the first search, every meme is embedded with
   **OpenCLIP ViT-B/32** into a 512-d vector. The result is cached to
   `.cache/meme_index.npz`, so it's only computed once (re-runs are instant).
3. **Search** — your uploaded image is embedded the same way and ranked against
   the index by cosine similarity; the top-k become `MemeMatch` objects
   (`name`, `score`, `image`, `confidence`).

The first search downloads the CLIP weights (~600 MB, one time) and builds the
index (~1 min for ~1,200 memes). Every search after that is fast.

> 💡 No GPU required — runs on CPU. For very large meme sets you can swap the
> NumPy cosine search for a **FAISS** index without touching the UI.

---

## 🧰 Tech stack

- **Python** · **Streamlit** · **Pillow** · **OpenCV** · **NumPy**
- **OpenCLIP** (image embeddings) · **PyTorch** (CPU inference)
