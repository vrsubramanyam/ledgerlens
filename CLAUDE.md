# LedgerLens — Streamlit App (v1.x)
> AI-powered financial fraud detection for Indian listed companies (NSE/BSE)
> IIT Kanpur AIPL group project — owner: vrsubramanyam

---

## 🔴 STANDING RULES (never override these)

1. **NO git commit/push mid-session** — only after user verifies fixes work locally
2. **Send only ONE file per fix** — multiple versions of same file cause confusion
3. **Keep ALL `[DEBUG ...]` and `[F7 INTERNAL]` log lines** — required until production
4. **git push is blocked from cloud container** — user always pushes from Windows
5. **After push → Streamlit Cloud needs ~1 min to redeploy** — remind user to wait
6. **Local Streamlit restart needed** after any file change: `Ctrl+C` → `streamlit run app/main.py`
7. **Windows uses `findstr` not `grep`** for file searches

---

## 📁 Project Structure

```
ledgerlens/
├── app/
│   └── main.py              ← Streamlit UI (all pages/tabs)
├── agents/
│   ├── pipeline.py          ← Main orchestrator — calls all agents in sequence
│   ├── data_extractor.py    ← DataExtractorAgent — yFinance / GPT-4o / BSE/NSE
│   ├── fraud_scorer.py      ← Scores F1–F9, computes FRS
│   ├── explainer.py         ← GPT-4o narrative explanation
│   ├── qa_agent.py          ← Dynamic Q&A agent
│   └── review_gate.py       ← Gate logic (G1/G2/G3)
├── models/
│   ├── frs_engine.py        ← FRS computation + EscalationConfig dataclass
│   ├── f4_beneish.py        ← Beneish M-Score (F4)
│   ├── f5_anomaly.py        ← Anomaly detection (F5)
│   ├── f6_peer.py           ← Peer comparison (F6)
│   ├── f7_network.py        ← Network analysis (F7)
│   ├── f8_auditor_nlp.py    ← Auditor NLP (F8)
│   └── f9_mda_tone.py       ← MD&A tone analysis (F9)
└── utils/
    └── db.py                ← Database utilities
```

---

## 🔑 Key Concepts

### Data Flow
1. User enters company name + year in UI (`app/main.py`)
2. `pipeline.py` orchestrates the run
3. `data_extractor.py` fetches financials:
   - **yFinance** → real NSE/BSE market data
   - **GPT-4o** → qualitative text (auditor/MD&A) + fallback financials
   - **BSE/NSE Direct** → metadata for GPT-4o context
4. `fraud_scorer.py` computes F1–F9 scores
5. `frs_engine.py` computes final FRS (0–100)
6. `explainer.py` generates GPT-4o narrative
7. `review_gate.py` checks G1/G2/G3 gates

### NSE/BSE Company Validation
- **Cognizant, Apple, Microsoft** → purely foreign-listed → show friendly error
- **Infosys, Wipro, TCS, HDFC Bank** → dual-listed (NYSE+NSE) → valid, use NSE/BSE financials
- GPT-4o returns `"NOT_LISTED"` sentinel in `auditor_text` for non-NSE/BSE companies
- Zero-data guard in `data_extractor.py` around line 701 catches this
- If yFinance already has valid revenue → ignore NOT_LISTED sentinel (line ~633)

### EscalationConfig
- Dataclass in `models/frs_engine.py`
- Imported by `agents/pipeline.py`
- Was missing from Streamlit Cloud in v1.1.0 — fixed by force-push

---

## 🌐 Deployment

- **Repo**: https://github.com/vrsubramanyam/ledgerlens
- **Hosting**: Streamlit Cloud (auto-deploys on push to `main`)
- **Env vars on Streamlit Cloud**: `OPENAI_API_KEY` (required)
- **Local run**: `streamlit run app/main.py` (from project root, inside `.venv`)
- **Local Python env**: `.venv` — activate with `.venv\Scripts\activate` on Windows

---

## 📦 Version History

| Tag | What changed |
|-----|-------------|
| v1.3.0 | Fix: ignore NOT_LISTED sentinel when yFinance has valid revenue (Infosys fix) |
| v1.2.0 | Fix: GPT-4o prompt allows dual-listed Indian companies |
| v1.1.0 | Fix: EscalationConfig import error on Streamlit Cloud |

---

## 🚀 Next Phase

The UI is being migrated to **Next.js + FastAPI** in a separate repo: `ledgerlens-v2`
- This Streamlit repo stays live during transition
- Python pipeline (`agents/`, `models/`) will be reused as FastAPI backend in v2
- Do NOT mix v2 work into this repo
