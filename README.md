# LedgerLens 🔍

**AI-Powered Financial Fraud Detection for Indian Listed Companies**

IIT Kanpur · AIPL Programme · Capstone Project  
Team: Subramanyam V R · Satya Srinivas · Geetika Ahlawat · Sudhanshu Dimri

---

## Features

| Feature | Description |
|---------|-------------|
| F4 | Beneish M-Score (India-calibrated) |
| F5 | Temporal Anomaly Detection (Isolation Forest) |
| F6 | Cross-Sectional Peer Benchmarking (K-Means + Z-score) |
| F7 | Related Party Network Graph (NetworkX + PageRank) |
| F8 | Auditor Report NLP Classifier (FinBERT) |
| F9 | MD&A Tone & Consistency Analyser (GPT-4o / Claude) |

All features feed into a weighted **Fraud Risk Score (FRS)** from 0–100.

---

## Quick Start (Local)

```bash
# 1. Clone the repo
git clone https://github.com/<your-username>/ledgerlens.git
cd ledgerlens

# 2. Create virtual environment
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set up environment variables
cp .env.example .env
# Edit .env and add your OPENAI_API_KEY and/or ANTHROPIC_API_KEY

# 5. Run the app
streamlit run app/main.py
```

The app opens at http://localhost:8501

---

## Deployment (Streamlit Cloud)

1. Push this repo to GitHub (public or private)
2. Go to [share.streamlit.io](https://share.streamlit.io)
3. Connect your GitHub account
4. Set **Main file path** to `app/main.py`
5. Add Secrets (replaces .env):
   ```toml
   OPENAI_API_KEY = "sk-..."
   ANTHROPIC_API_KEY = "sk-ant-..."
   DATABASE_URL = "sqlite:///./ledgerlens.db"
   ```
6. Click Deploy

---

## Project Structure

```
ledgerlens/
├── app/
│   └── main.py              # Streamlit app (all pages)
├── models/
│   ├── f4_beneish.py        # Beneish M-Score
│   ├── f5_anomaly.py        # Isolation Forest anomaly
│   ├── f6_peer.py           # K-Means peer benchmarking
│   ├── f7_network.py        # NetworkX RPT graph
│   ├── f8_auditor_nlp.py    # FinBERT auditor classifier
│   ├── f9_mda_tone.py       # GPT-4o MD&A tone
│   └── frs_engine.py        # FRS aggregator
├── utils/
│   └── db.py                # SQLAlchemy ORM (SQLite/PostgreSQL)
├── data/
│   └── samples/             # Sample data for demo
├── .streamlit/
│   └── config.toml          # Theme config
├── .env.example             # Environment variable template
├── requirements.txt
└── README.md
```

---

## API Keys

| Key | Where to get it | Used for |
|-----|----------------|----------|
| `OPENAI_API_KEY` | platform.openai.com | PDF extraction (GPT-4o), MD&A tone (F9) |
| `ANTHROPIC_API_KEY` | console.anthropic.com | MD&A tone fallback (F9) |

Both keys are **optional** — the app falls back to keyword-based analysis if neither is set.

---

## Database

- **Development**: SQLite (zero-config, file `ledgerlens.db`)
- **Production**: PostgreSQL — set `DATABASE_URL=postgresql://...` in secrets

Streamlit Cloud uses ephemeral storage — SQLite data resets on redeploy.  
For persistent history, use Supabase (free PostgreSQL) or Neon.tech.
