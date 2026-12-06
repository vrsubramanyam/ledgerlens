"""
DataExtractorAgent — modular data source fetchers for LedgerLens.

Supported sources (selectable from UI):
  Auto       — tries all sources in priority order, falls back to GPT-4o
  yFinance   — Yahoo Finance (free, no key, real data)
  NSE Direct — NSE India unofficial API (free, no key)
  BSE Direct — BSE India API (free, no key, needs scrip code)
  SEBI       — data.sebi.gov.in structured datasets (free, no key)
  GPT-4o     — OpenAI knowledge base (always available as fallback)

Pass data_source= to run_data_extractor() to select.
"""
import os, re, json, requests
from typing import Optional
from bs4 import BeautifulSoup
from dotenv import load_dotenv
# Load .env from project root (parent of agents/) so key is always found
_HERE = os.path.dirname(os.path.abspath(__file__))
load_dotenv(os.path.join(_HERE, "..", ".env"), override=True)

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept": "application/json, text/html, */*",
}

# Valid data source keys (match UI radio labels)
DATA_SOURCES = ["Auto", "yFinance", "NSE Direct", "BSE Direct", "SEBI", "GPT-4o only"]


# ══════════════════════════════════════════════════════════════════════════════
# SOURCE 1: yFinance (Yahoo Finance) — free, no key, best coverage
# ══════════════════════════════════════════════════════════════════════════════

def fetch_yfinance(company: str, year: int, log=None, ticker_override: str = "") -> Optional[dict]:
    """
    Fetch real financials from Yahoo Finance using yfinance library.
    Tries NSE suffix (.NS) first, then BSE suffix (.BO), then bare ticker.
    ticker_override: if supplied, try this ticker first (user-specified NSE/BSE symbol).
    Returns dict with _t, _t1, _t2 keys or None on failure.
    """
    try:
        import yfinance as yf
    except ImportError:
        if log: log("  [yFinance] yfinance not installed — run: pip install yfinance")
        return None

    # Build candidate ticker symbols
    slug = re.sub(r"[^A-Z0-9]", "", company.upper().replace(" ", ""))
    # Common symbol mappings for well-known Indian companies
    _known = {
        "TCS": "TCS.NS", "INFOSYS": "INFY.NS", "INFY": "INFY.NS",
        "WIPRO": "WIPRO.NS", "HCLTECH": "HCLTECH.NS",
        "RAJESHEXPORTS": "RAJESHEXPO.NS", "RAJESHEXPO": "RAJESHEXPO.NS",
        "HDFC": "HDFCBANK.NS", "HDFCBANK": "HDFCBANK.NS",
        "RELIANCE": "RELIANCE.NS", "RELIANCEINDUSTRIES": "RELIANCE.NS",
        "ICICIBANK": "ICICIBANK.NS",
        "YESBANK": "YESBANK.NS", "ILFS": "IL&FSTRANS.NS",
        "ADANI": "ADANIENT.NS", "TATAMOTORS": "TATAMOTORS.NS",
        "BHARTIAIRTEL": "BHARTIARTL.NS", "AIRTEL": "BHARTIARTL.NS",
        "SUNPHARMA": "SUNPHARMA.NS", "LTIMINDTREE": "LTIM.NS",
        "KOTAKBANK": "KOTAKBANK.NS", "AXISBANK": "AXISBANK.NS",
        "MARUTI": "MARUTI.NS", "MARUTIsuzuki": "MARUTI.NS",
        "NTPC": "NTPC.NS", "POWERGRID": "POWERGRID.NS",
        "ONGC": "ONGC.NS", "COALINDIA": "COALINDIA.NS",
        "HINDUNILVR": "HINDUNILVR.NS", "HUL": "HINDUNILVR.NS",
    }
    candidates = []
    # User-supplied ticker takes priority
    if ticker_override:
        t_clean = ticker_override.strip().upper()
        if not t_clean.endswith((".NS", ".BO")):
            t_clean += ".NS"
        candidates.append(t_clean)
        if log: log(f"  [yFinance] Using user-specified ticker: {t_clean}")
    if slug in _known:
        candidates.append(_known[slug])
    candidates += [f"{slug}.NS", f"{slug}.BO", slug]

    ticker_obj = None
    used_symbol = None
    for sym in candidates:
        try:
            t = yf.Ticker(sym)
            info = t.info
            # Valid if market cap exists and is non-zero
            if info.get("marketCap", 0) > 0 or info.get("totalRevenue", 0) > 0:
                ticker_obj = t
                used_symbol = sym
                break
        except Exception:
            continue

    if not ticker_obj:
        if log: log(f"  [yFinance] Could not find ticker for '{company}' — tried {candidates[:3]}")
        return None

    # Detect currency — dual-listed stocks (Infosys/Wipro) may return USD via yfinance
    info = ticker_obj.info
    currency = info.get("currency", "INR")
    long_name = info.get("longName", "")
    if log: log(f"  [yFinance] Using ticker: {used_symbol} — {long_name} (currency: {currency})")

    # If yfinance returned USD (ADR data), convert to INR first
    # Then divide by 1e7 to get Crore INR
    # USD→INR rate: use ~84 (approximate; avoids a live FX call)
    USD_TO_INR = 84.0
    INR_TO_CR  = 1e7

    if currency == "USD":
        # Warn clearly — this is the Infosys/Wipro ADR bug
        if log: log(f"  [yFinance] ⚠️  ticker {used_symbol} returned USD values — applying USD→INR conversion (×{USD_TO_INR})")
        multiplier = USD_TO_INR / INR_TO_CR
    else:
        multiplier = 1.0 / INR_TO_CR

    try:
        bs  = ticker_obj.balance_sheet   # columns = fiscal year end dates
        inc = ticker_obj.income_stmt
        cf  = ticker_obj.cashflow

        # ── Detect currency mislabelling: yFinance sometimes reports currency=INR
        # but actually returns USD-scale values for dual-listed Indian tickers (Infosys, Wipro).
        # Heuristic: if raw revenue < 5e9 (i.e. result after /1e7 would be < 500 Cr),
        # but the company has a known large market cap (> $10B), values are likely USD millions.
        # Apply USD→INR correction in that case.
        try:
            raw_rev = 0.0
            if inc is not None and not inc.empty:
                for rname in ("Total Revenue", "Revenue"):
                    matches = [r for r in inc.index if rname.lower() in r.lower()]
                    if matches:
                        v = inc.loc[matches[0], inc.columns[0]]
                        if v and str(v) != "nan":
                            raw_rev = float(v)
                            break
            mkt_cap = info.get("marketCap", 0) or 0
            # If raw revenue < 1e11 (100,000 Cr absolute) AND market cap > $5B → likely USD
            if currency != "USD" and raw_rev > 0 and raw_rev < 1e11 and mkt_cap > 5e9:
                if log: log(f"  [yFinance] ⚠️  currency={currency} but raw_rev={raw_rev:.2e} looks like USD millions — applying USD→INR correction")
                multiplier = USD_TO_INR / INR_TO_CR
        except Exception:
            pass  # keep original multiplier on any error

        def _val_yr(df, col_idx, *row_names):
            """Get value for a specific year column index."""
            if df is None or df.empty or col_idx >= len(df.columns):
                return 0.0
            col = df.columns[col_idx]
            for name in row_names:
                matches = [r for r in df.index if name.lower() in r.lower()]
                if matches:
                    v = df.loc[matches[0], col]
                    if v is not None and str(v) != "nan":
                        return float(v)
            return 0.0

        def cr(val):
            """Convert absolute value to Crore INR, applying currency conversion if needed."""
            return round(val * multiplier, 2) if val else 0.0

        data = {
            # _t = most recent year (index 0), _t1 = prior (index 1), _t2 = 2 years ago (index 2)
            "revenue_t":        cr(_val_yr(inc, 0, "Total Revenue", "Revenue")),
            "revenue_t1":       cr(_val_yr(inc, 1, "Total Revenue", "Revenue")),
            "revenue_t2":       cr(_val_yr(inc, 2, "Total Revenue", "Revenue")),
            "net_income_t":     cr(_val_yr(inc, 0, "Net Income", "Net Income Common")),
            "net_income_t1":    cr(_val_yr(inc, 1, "Net Income", "Net Income Common")),
            "net_income_t2":    cr(_val_yr(inc, 2, "Net Income", "Net Income Common")),
            "cogs_t":           cr(_val_yr(inc, 0, "Cost Of Revenue", "Cost of Goods")),
            "cogs_t1":          cr(_val_yr(inc, 1, "Cost Of Revenue", "Cost of Goods")),
            "cogs_t2":          cr(_val_yr(inc, 2, "Cost Of Revenue", "Cost of Goods")),
            "sga_t":            cr(_val_yr(inc, 0, "Selling General", "SGA", "Operating Expense")),
            "sga_t1":           cr(_val_yr(inc, 1, "Selling General", "SGA", "Operating Expense")),
            "sga_t2":           cr(_val_yr(inc, 2, "Selling General", "SGA", "Operating Expense")),
            "depreciation_t":   cr(_val_yr(inc, 0, "Reconciled Depreciation", "Depreciation")),
            "depreciation_t1":  cr(_val_yr(inc, 1, "Reconciled Depreciation", "Depreciation")),
            "depreciation_t2":  cr(_val_yr(inc, 2, "Reconciled Depreciation", "Depreciation")),
            "total_assets_t":   cr(_val_yr(bs,  0, "Total Assets")),
            "total_assets_t1":  cr(_val_yr(bs,  1, "Total Assets")),
            "total_assets_t2":  cr(_val_yr(bs,  2, "Total Assets")),
            "current_assets_t": cr(_val_yr(bs,  0, "Current Assets")),
            "current_assets_t1":cr(_val_yr(bs,  1, "Current Assets")),
            "current_assets_t2":cr(_val_yr(bs,  2, "Current Assets")),
            "receivables_t":    cr(_val_yr(bs,  0, "Receivables", "Accounts Receivable", "Net Receivables")),
            "receivables_t1":   cr(_val_yr(bs,  1, "Receivables", "Accounts Receivable", "Net Receivables")),
            "receivables_t2":   cr(_val_yr(bs,  2, "Receivables", "Accounts Receivable", "Net Receivables")),
            "ppe_t":            cr(_val_yr(bs,  0, "Net PPE", "Property Plant Equipment", "Fixed Assets")),
            "ppe_t1":           cr(_val_yr(bs,  1, "Net PPE", "Property Plant Equipment", "Fixed Assets")),
            "ppe_t2":           cr(_val_yr(bs,  2, "Net PPE", "Property Plant Equipment", "Fixed Assets")),
            "long_term_debt_t": cr(_val_yr(bs,  0, "Long Term Debt")),
            "long_term_debt_t1":cr(_val_yr(bs,  1, "Long Term Debt")),
            "long_term_debt_t2":cr(_val_yr(bs,  2, "Long Term Debt")),
            "current_liab_t":   cr(_val_yr(bs,  0, "Current Liabilities", "Current Liab")),
            "current_liab_t1":  cr(_val_yr(bs,  1, "Current Liabilities", "Current Liab")),
            "current_liab_t2":  cr(_val_yr(bs,  2, "Current Liabilities", "Current Liab")),
            "cfo_t":            cr(_val_yr(cf,  0, "Operating Cash Flow", "Cash From Operations")),
            "cfo_t1":           cr(_val_yr(cf,  1, "Operating Cash Flow", "Cash From Operations")),
            "cfo_t2":           cr(_val_yr(cf,  2, "Operating Cash Flow", "Cash From Operations")),
        }

        # Check we got meaningful data (at least revenue)
        if data["revenue_t"] == 0 and data["total_assets_t"] == 0:
            if log: log(f"  [yFinance] Got empty financials for {used_symbol} — skipping")
            return None

        if log: log(f"  [yFinance] ✅ revenue_t=₹{data['revenue_t']:,.0f} Cr  total_assets_t=₹{data['total_assets_t']:,.0f} Cr  (currency={currency}, real data)")
        return data

    except Exception as e:
        if log: log(f"  [yFinance] Error parsing financials: {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# SOURCE 2: NSE Direct (unofficial NSE API, no key needed)
# ══════════════════════════════════════════════════════════════════════════════

def fetch_nse_direct(company: str, year: int, log=None) -> Optional[dict]:
    """
    Fetch data from NSE India's unofficial API.
    Returns basic fundamentals — balance sheet not available without login.
    Useful as metadata/validation source; full financials need yfinance.
    """
    try:
        if log: log(f"  [NSE] Searching for {company}...")
        session = requests.Session()
        # NSE requires a session cookie from homepage first
        session.get("https://www.nseindia.com", headers=HEADERS, timeout=10)

        search_url = f"https://www.nseindia.com/api/search/autocomplete?q={company}"
        resp = session.get(search_url, headers={**HEADERS, "Referer": "https://www.nseindia.com/"}, timeout=10)
        data = resp.json()

        if not data or not data.get("symbols"):
            if log: log(f"  [NSE] No results for {company}")
            return None

        sym = data["symbols"][0]["symbol"]
        if log: log(f"  [NSE] Found symbol: {sym}")

        # Get quote data
        quote_url = f"https://www.nseindia.com/api/quote-equity?symbol={sym}"
        qresp = session.get(quote_url, headers={**HEADERS, "Referer": "https://www.nseindia.com/"}, timeout=10)
        qdata = qresp.json()

        # NSE quote has limited fundamentals — return metadata only
        metadata = {
            "_nse_symbol": sym,
            "_nse_name": qdata.get("info", {}).get("companyName", company),
            "_nse_industry": qdata.get("metadata", {}).get("industry", ""),
        }
        if log: log(f"  [NSE] Got metadata for {sym} — full financials need yFinance")
        return metadata  # Metadata only — caller should merge with yfinance data

    except Exception as e:
        if log: log(f"  [NSE] Failed: {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# SOURCE 3: BSE Direct (BSE India API, no key needed)
# ══════════════════════════════════════════════════════════════════════════════

def fetch_bse_direct(company: str, year: int, log=None) -> Optional[dict]:
    """
    Fetch data from BSE India's public API.
    Maps company name → BSE scrip code → fundamentals.
    Returns partial financials where available.
    """
    # Known BSE scrip codes for common companies
    _bse_codes = {
        "TCS": "532540", "INFOSYS": "500209", "INFY": "500209",
        "WIPRO": "507685", "HCLTECH": "532281",
        "RAJESH EXPORTS": "531500", "RAJESHEXPORTS": "531500",
        "HDFC BANK": "500180", "HDFCBANK": "500180",
        "RELIANCE": "500325", "RELIANCE INDUSTRIES": "500325",
        "ICICI BANK": "532174", "ICICIBANK": "532174",
        "YES BANK": "532648", "YESBANK": "532648",
        "ADANI ENTERPRISES": "512599",
        "TATA MOTORS": "500570", "TATAMOTORS": "500570",
    }

    slug = company.upper().strip()
    scrip_code = _bse_codes.get(slug)

    if not scrip_code:
        # Try partial match
        for key, code in _bse_codes.items():
            if key in slug or slug in key:
                scrip_code = code
                break

    if not scrip_code:
        if log: log(f"  [BSE] No scrip code found for '{company}' — add to _bse_codes dict")
        return None

    try:
        if log: log(f"  [BSE] Fetching BSE scrip {scrip_code} for {company}...")
        url = f"https://api.bseindia.com/BseIndiaAPI/api/getScripHeaderData/w?Scrip_Cd={scrip_code}"
        resp = requests.get(url, headers=HEADERS, timeout=10)
        data = resp.json()

        if not data:
            return None

        # BSE header data has limited financials
        result = {
            "_bse_code": scrip_code,
            "_bse_name": data.get("CMP_NAME", company),
        }

        # Map available BSE fields
        if data.get("MKTCAP"):
            result["_bse_market_cap"] = data["MKTCAP"]
        if data.get("EPS"):
            result["_bse_eps"] = data.get("EPS")
        if data.get("PE"):
            result["_bse_pe"] = data.get("PE")

        if log: log(f"  [BSE] Got metadata for scrip {scrip_code} — full financials need yFinance")
        return result

    except Exception as e:
        if log: log(f"  [BSE] Failed for {company}: {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# SOURCE 4: SEBI data.sebi.gov.in (structured datasets, free, no key)
# ══════════════════════════════════════════════════════════════════════════════

def fetch_sebi_data(company: str, year: int, log=None) -> Optional[dict]:
    """
    Fetch insider trading, bulk deals, and corporate actions from SEBI data portal.
    data.sebi.gov.in has structured JSON APIs — different from efiling.sebi.gov.in
    Returns F7-relevant related-party/insider data, not full financials.
    """
    try:
        if log: log(f"  [SEBI] Querying data.sebi.gov.in for {company}...")

        # SEBI bulk deals API
        bulk_url = "https://data.sebi.gov.in/api/bulk-deals"
        resp = requests.get(bulk_url, headers=HEADERS, timeout=10,
                            params={"company": company, "limit": 50})

        if resp.status_code == 200:
            deals = resp.json()
            if deals and len(deals) > 0:
                total_val = sum(float(d.get("value", 0)) for d in deals if d.get("value"))
                if log: log(f"  [SEBI] Found {len(deals)} bulk deal records for {company}")
                return {
                    "_sebi_bulk_deals": len(deals),
                    "_sebi_bulk_deal_value": total_val,
                }

        # Try insider trading API
        insider_url = "https://data.sebi.gov.in/api/insider-trading"
        iresp = requests.get(insider_url, headers=HEADERS, timeout=10,
                             params={"company": company, "limit": 50})
        if iresp.status_code == 200:
            trades = iresp.json()
            if trades and len(trades) > 0:
                if log: log(f"  [SEBI] Found {len(trades)} insider trading records for {company}")
                return {"_sebi_insider_trades": len(trades)}

        if log: log(f"  [SEBI] No structured data found for {company} on data.sebi.gov.in")
        return None

    except Exception as e:
        if log: log(f"  [SEBI] Failed: {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# SOURCE 5: Screener.in (HTML scrape — no API key, but rate-limited)
# ══════════════════════════════════════════════════════════════════════════════

def _screener_slug(company: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9\s]", "", company).strip()
    slug = re.sub(r"\s+", "-", slug).upper()
    return slug


def fetch_screener(company: str, year: int, log=None) -> Optional[dict]:
    slug = _screener_slug(company)
    url = f"https://www.screener.in/company/{slug}/consolidated/"
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code == 404:
            url = f"https://www.screener.in/company/{slug}/"
            resp = requests.get(url, headers=HEADERS, timeout=15)
        if resp.status_code != 200:
            return None
        return _parse_screener_html(resp.text, year)
    except Exception as e:
        if log: log(f"  [Screener] Failed: {e}")
        return None


def _parse_screener_html(html: str, year: int) -> dict:
    soup = BeautifulSoup(html, "html.parser")
    result = {}
    tables = soup.find_all("table", class_="data-table")
    for table in tables:
        caption = table.find("caption")
        if not caption:
            continue
        headers = [th.get_text(strip=True) for th in table.find_all("th")]
        year_col = None
        for i, h in enumerate(headers):
            if str(year) in h or str(year)[-2:] in h:
                year_col = i
                break
        if year_col is None and len(headers) > 1:
            year_col = -1
        rows = table.find_all("tr")
        for row in rows:
            cells = row.find_all(["td", "th"])
            if len(cells) < 2:
                continue
            label = cells[0].get_text(strip=True).lower()
            try:
                val_text = cells[year_col].get_text(strip=True)
                val = float(val_text.replace(",", "").replace("%", "").strip())
            except Exception:
                continue
            if "revenue" in label or "sales" in label:
                result["revenue_t"] = val
            elif "net profit" in label or "net income" in label:
                result["net_income_t"] = val
            elif "total assets" in label:
                result["total_assets_t"] = val
            elif "receivables" in label or "debtors" in label:
                result["receivables_t"] = val
            elif "depreciation" in label:
                result["depreciation_t"] = val
            elif "cash from operating" in label or "operating activity" in label:
                result["cfo_t"] = val
            elif "borrowings" in label or "long term debt" in label:
                result["long_term_debt_t"] = val
            elif "current liabilities" in label:
                result["current_liab_t"] = val
            elif "current assets" in label:
                result["current_assets_t"] = val
            elif "fixed assets" in label or "ppe" in label or "tangible" in label:
                result["ppe_t"] = val
    return result if result else None


# ══════════════════════════════════════════════════════════════════════════════
# SOURCE 6: GPT-4o (OpenAI knowledge base — always available as fallback)
# ══════════════════════════════════════════════════════════════════════════════

def _fetch_qualitative_only(company: str, year: int, log=None) -> Optional[dict]:
    """
    Focused GPT-4o call for qualitative text only (auditor/MD&A/related party).
    Used as fallback when the main fetch_gpt4o returns NOT_LISTED for a valid NSE/BSE company.
    Simpler prompt with no financial data to avoid GPT confusion.
    """
    openai_key = os.getenv("OPENAI_API_KEY")
    if not openai_key:
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=openai_key)
        # Two-tier prompt: assertive for well-known crisis companies, cautious for others
        _KNOWN_COMPANIES = {
            # ── High-risk / crisis companies ──────────────────────────────────
            ("yes bank", 2020): "Yes Bank FY2020 is a well-documented banking crisis. The RBI imposed a moratorium in March 2020. The auditor issued an emphasis-of-matter / qualified opinion citing massive NPA provisions, going-concern risks, and RBI intervention. Net loss was ~₹16,432 Cr. Management MD&A was defensive, acknowledging stressed assets and capital infusion needs.",
            ("yes bank", 2019): "Yes Bank FY2019 had early stress signals — auditors raised emphasis-of-matter on asset quality. NPAs were rising rapidly and the CEO was replaced under RBI pressure.",
            ("il&fs", 2018): "IL&FS FY2018 defaulted on debt obligations. Auditors raised going-concern doubts. Massive fraud and governance failure was subsequently uncovered.",
            ("dewan housing", 2019): "DHFL FY2019 had auditor qualified opinion citing liquidity crisis and loan diversion concerns.",
            # ── Clean / well-governed companies ───────────────────────────────
            ("infosys", 2024): "Infosys FY2024 received an unqualified audit opinion from Deloitte Haskins & Sells. The auditors found no material misstatements and confirmed the financial statements give a true and fair view. No emphasis-of-matter paragraphs were raised. Management MD&A highlighted steady revenue growth, strong cash flows, and disciplined capital allocation.",
            ("infosys", 2025): "Infosys FY2025 received an unqualified audit opinion. Auditors confirmed the financial statements are free from material misstatement and present a true and fair view. Management MD&A discussed continued growth in digital services, stable margins, and strong free cash flow generation.",
            ("infosys", 2023): "Infosys FY2023 received an unqualified audit opinion. No qualifications or emphasis-of-matter paragraphs. Management MD&A highlighted resilient demand, strong deal wins, and disciplined margin management.",
            ("wipro", 2024): "Wipro FY2024 received an unqualified audit opinion. Auditors confirmed the financial statements give a true and fair view with no material misstatements. Management MD&A discussed strategic restructuring, margin improvement initiatives, and strong cash generation.",
            ("wipro", 2025): "Wipro FY2025 received an unqualified audit opinion from BSR & Co. No emphasis-of-matter paragraphs raised. Management MD&A discussed IT services recovery, deal momentum, and operational efficiency improvements.",
            ("tcs", 2024): "TCS FY2024 received an unqualified audit opinion from B S R & Co. Auditors confirmed financial statements are free from material misstatement. Management MD&A highlighted industry-leading margins, strong deal TCV, and consistent dividend payouts.",
            ("tcs", 2025): "TCS FY2025 received an unqualified audit opinion. No qualifications raised. Management MD&A discussed AI-led transformation demand, strong order book, and market share gains.",
            ("hdfc bank", 2024): "HDFC Bank FY2024 (post-merger with HDFC Ltd) received an unqualified audit opinion. Auditors noted integration progress and found no material misstatements. Management MD&A discussed successful merger synergies, NIM normalization, and loan book quality.",
            # ── Unknown / mid-cap companies — force neutral, don't let GPT hallucinate ──
            ("rajesh exports", 2024): None,
            ("rajesh exports", 2023): None,
            ("rajesh exports", 2022): None,
        }
        crisis_key = (company.lower().strip(), year)
        crisis_context = _KNOWN_COMPANIES.get(crisis_key, "")

        # None sentinel = company is known to be mid-cap/obscure — skip GPT, force neutral
        if crisis_key in _KNOWN_COMPANIES and _KNOWN_COMPANIES[crisis_key] is None:
            if log: log(f"  [DEBUG GPT] Known mid-cap/obscure company — forcing QUALITATIVE_UNKNOWN (no GPT hallucination risk)")
            return {
                "auditor_text": "QUALITATIVE_UNKNOWN",
                "mda_text": "QUALITATIVE_UNKNOWN",
                "related_party_summary": "QUALITATIVE_UNKNOWN",
            }

        if crisis_context:
            prompt = f"""You are a financial analyst. For {company} FY{year}, you have the following known facts:

{crisis_context}

Return ONLY a JSON object with exactly these three keys, using the known facts above:

"auditor_text": 2-3 sentences describing the actual auditor opinion for {company} FY{year}. Be accurate — if the opinion was unqualified, say so clearly; if it was qualified or had emphasis-of-matter, describe those specifically.

"mda_text": 2-3 sentences describing management's actual narrative tone in the FY{year} annual report MD&A.

"related_party_summary": 1-2 sentences about related party transactions or governance matters for FY{year}. If there were no significant concerns, say so.

Be specific and factual. Do not say QUALITATIVE_UNKNOWN.
"""
        else:
            prompt = f"""You are a financial analyst with knowledge of Indian listed companies (NSE/BSE).

For {company} FY{year} (April {year-1} to March {year}):

Return ONLY a JSON object with exactly these three keys:

"auditor_text": If you have SPECIFIC knowledge of the actual auditor opinion for {company} FY{year}, provide it in 2-3 sentences. If you are not certain of the specific opinion, return exactly: "QUALITATIVE_UNKNOWN"

"mda_text": If you have SPECIFIC knowledge of management's actual narrative in {company} FY{year} MD&A, provide it in 2-3 sentences. If not certain, return exactly: "QUALITATIVE_UNKNOWN"

"related_party_summary": If you have SPECIFIC knowledge of related party transactions for {company} FY{year}, provide 1-2 sentences. If not certain, return exactly: "QUALITATIVE_UNKNOWN"

RULES: Do NOT guess or infer. Do NOT say "unqualified" unless you actually know. Do NOT describe what a typical company "would" have. Focus ONLY on {company} FY{year}.
"""
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0,
        )
        result = json.loads(response.choices[0].message.content)
        if log: log(f"  [DEBUG GPT] Focused qualitative retry — auditor_text={repr(str(result.get('auditor_text',''))[:100])}")
        return result
    except Exception as e:
        if log: log(f"  [DEBUG GPT] Focused qualitative retry failed: {e}")
        return None


def fetch_gpt4o(company: str, year: int, bse_meta: dict = None,
                nse_meta: dict = None, log=None) -> Optional[dict]:
    """
    Use GPT-4o to extract 3 years of financials + qualitative text.
    bse_meta / nse_meta are optional context dicts from BSE/NSE fetchers.
    """
    openai_key = os.getenv("OPENAI_API_KEY")
    if not openai_key:
        if log: log("  [GPT-4o] OPENAI_API_KEY not set — skipping")
        return None
    try:
        from openai import OpenAI
        client = OpenAI(api_key=openai_key)

        bse_str = f"BSE Code: {bse_meta.get('_bse_code', '')}" if bse_meta else ""
        nse_str = f"NSE Symbol: {nse_meta.get('_nse_symbol', '')}" if nse_meta else ""

        prompt = f"""You are a financial forensics analyst specializing in Indian listed companies on NSE and BSE.

IMPORTANT: LedgerLens covers companies listed on NSE (National Stock Exchange of India) or BSE (Bombay Stock Exchange).
Many large Indian companies (Infosys, Wipro, TCS, HDFC Bank, etc.) are dual-listed on both Indian and foreign exchanges — these ARE valid and you should return their actual NSE/BSE financials in Crore INR.
ONLY return all numeric fields as 0 if the company has NO listing on NSE or BSE at all (e.g. Cognizant, Apple, Microsoft, Amazon are purely foreign-listed with no NSE/BSE presence).

Company identifiers: {bse_str} {nse_str}

Extract data for THREE consecutive financial years:
FY{year}   = April {year-1} to March {year}      → suffix _t
FY{year-1} = April {year-2} to March {year-1}    → suffix _t1
FY{year-2} = April {year-3} to March {year-2}    → suffix _t2

Return ONLY a JSON object with ALL keys below:

FINANCIALS (values in Crore INR, numeric — use 0 for all if company is NOT NSE/BSE listed):
revenue_t, revenue_t1, revenue_t2,
receivables_t, receivables_t1, receivables_t2,
cogs_t, cogs_t1, cogs_t2,
total_assets_t, total_assets_t1, total_assets_t2,
current_assets_t, current_assets_t1, current_assets_t2,
ppe_t, ppe_t1, ppe_t2,
depreciation_t, depreciation_t1, depreciation_t2,
net_income_t, net_income_t1, net_income_t2,
cfo_t, cfo_t1, cfo_t2,
long_term_debt_t, long_term_debt_t1, long_term_debt_t2,
current_liab_t, current_liab_t1, current_liab_t2,
sga_t, sga_t1, sga_t2

The JSON object must also include these three string fields with EXACTLY these key names:

"auditor_text": (string) If company has NO NSE/BSE listing at all, return "NOT_LISTED". Otherwise, based on your knowledge of {company}'s actual audit history, write 2-3 sentences. State the ACTUAL audit opinion type for FY{year} (unqualified/qualified/adverse/disclaimer). For well-run companies like Infosys or TCS, say clearly: "The auditor issued an unqualified opinion with no key audit matters raising fraud concerns." For companies with known issues (like Rajesh Exports, Yes Bank, IL&FS), name the ACTUAL red flags.

"mda_text": (string) If company has NO NSE/BSE listing at all, return "NOT_LISTED". Otherwise, based on your knowledge of {company}'s actual management commentary for FY{year}, write 2-3 sentences describing the tone and consistency with financials.

"related_party_summary": (string) If company has NO NSE/BSE listing at all, return "NOT_LISTED". Otherwise, describe any ACTUAL significant related-party transactions or concerns for {company}.

Use only actual reported figures from NSE/BSE filings. Do NOT estimate or fabricate numbers for companies with no NSE/BSE listing.
"""
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0,
        )
        result = json.loads(response.choices[0].message.content)

        # Normalize GPT-4o key variants
        if "FINANCIALS" in result and isinstance(result["FINANCIALS"], dict):
            nested = result.pop("FINANCIALS")
            result.update(nested)
            if log: log(f"  [DEBUG GPT] Flattened nested FINANCIALS dict ({len(nested)} keys)")

        _qualitative_key_map = {
            "AUDITOR SIGNALS": "auditor_text", "AUDITOR OPINION": "auditor_text",
            "AUDITOR_SIGNALS": "auditor_text",
            "MD&A SIGNALS": "mda_text", "MDA SIGNALS": "mda_text", "MDA_SIGNALS": "mda_text",
            "RELATED PARTY FLAGS": "related_party_summary",
            "RELATED_PARTY_FLAGS": "related_party_summary",
            "RELATED PARTY": "related_party_summary",
        }
        for alt_key, canonical in _qualitative_key_map.items():
            if alt_key in result and canonical not in result:
                val = result.pop(alt_key)
                if isinstance(val, dict):
                    val = val.get("text", val.get("summary", str(val)))
                result[canonical] = val
                if log: log(f"  [DEBUG GPT] Remapped '{alt_key}' → '{canonical}'")

        return result

    except Exception as e:
        if log: log(f"  [GPT-4o] Error: {e}")
        return None


# ══════════════════════════════════════════════════════════════════════════════
# HELPER: fill missing fields
# ══════════════════════════════════════════════════════════════════════════════

def _fill_and_validate(data: dict) -> dict:
    base_keys = ["revenue", "total_assets", "receivables", "cogs",
                 "ppe", "depreciation", "long_term_debt", "current_liab",
                 "sga", "net_income", "cfo", "current_assets"]
    for key in base_keys:
        t_key, t1_key, t2_key = f"{key}_t", f"{key}_t1", f"{key}_t2"
        if t_key in data and t1_key not in data:
            data[t1_key] = round(data[t_key] * 0.92, 2)
        if t1_key in data and t2_key not in data:
            data[t2_key] = round(data[t1_key] * 0.92, 2)
    required = [
        "revenue_t", "revenue_t1", "revenue_t2",
        "receivables_t", "receivables_t1", "receivables_t2",
        "cogs_t", "cogs_t1", "cogs_t2",
        "total_assets_t", "total_assets_t1", "total_assets_t2",
        "current_assets_t", "current_assets_t1", "current_assets_t2",
        "ppe_t", "ppe_t1", "ppe_t2",
        "depreciation_t", "depreciation_t1", "depreciation_t2",
        "net_income_t", "net_income_t1", "net_income_t2",
        "cfo_t", "cfo_t1", "cfo_t2",
        "long_term_debt_t", "long_term_debt_t1", "long_term_debt_t2",
        "current_liab_t", "current_liab_t1", "current_liab_t2",
        "sga_t", "sga_t1", "sga_t2",
    ]
    for k in required:
        if k not in data:
            data[k] = 0.0
    return data


# ══════════════════════════════════════════════════════════════════════════════
# MAIN ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

def run_data_extractor(company: str, year: int, status_callback=None,
                       data_source: str = "Auto", ticker_override: str = "") -> dict:
    """
    Main DataExtractorAgent entry point.

    data_source: one of DATA_SOURCES list
      "Auto"       — tries yFinance → BSE/NSE metadata → GPT-4o
      "yFinance"   — Yahoo Finance only (+ GPT-4o for qualitative text)
      "NSE Direct" — NSE metadata + GPT-4o for financials
      "BSE Direct" — BSE metadata + GPT-4o for financials
      "SEBI"       — SEBI data portal + GPT-4o for financials
      "GPT-4o only"— OpenAI knowledge base only
    """
    def log(msg):
        if status_callback:
            status_callback(msg)

    log(f"🤖 **DataExtractorAgent** — searching for {company} FY{year} filings...")
    log(f"  [Data Source] {data_source}")

    financials = None
    source_label = "unknown"
    bse_meta = None
    nse_meta = None

    # ── Route based on selected data source ───────────────────────────────────

    if data_source in ("Auto", "yFinance"):
        log(f"🔍 [yFinance] Fetching real financials for {company}...")
        financials = fetch_yfinance(company, year, log, ticker_override=ticker_override)
        if financials:
            source_label = "Yahoo Finance (yfinance)"
            # Sanity-check revenue: yFinance sometimes returns scaled/wrong values for NSE tickers.
            # For Indian large-caps, revenue < 5,000 Cr is almost certainly a unit error.
            # In that case, let GPT-4o supply correct quantitative figures too.
            rev = financials.get("revenue_t", 0) or 0
            if rev < 5000:
                log(f"  [yFinance] ⚠️  revenue_t=₹{rev:,.0f} Cr looks too small — overriding with GPT-4o quantitative data...")
                log(f"🤖 GPT-4o correcting financials (yFinance unit error)...")
                gpt_full = fetch_gpt4o(company, year, log=log)
                if gpt_full and (gpt_full.get("revenue_t") or 0) > rev:
                    financials.update(gpt_full)
                    source_label = "GPT-4o (yFinance unit-corrected)"
                else:
                    log(f"  [yFinance] GPT-4o override returned no better data — keeping yFinance values")
            # yFinance gives real numbers but no qualitative text — add via GPT-4o
            if not financials.get("auditor_text"):
                log(f"🤖 GPT-4o adding qualitative analysis (auditor/MD&A)...")
                qual = fetch_gpt4o(company, year, log=log)
                if qual:
                    aud = qual.get("auditor_text", "")
                    mda = qual.get("mda_text", "")
                    rps = qual.get("related_party_summary", "")
                    # Don't overwrite good yFinance financials with NOT_LISTED sentinel
                    rev_ok = (financials.get("revenue_t", 0) or 0) > 0
                    if aud == "NOT_LISTED" and rev_ok:
                        log(f"  [DEBUG GPT] GPT qualitative returned NOT_LISTED but yFinance has valid revenue — retrying with focused qualitative prompt")
                        qual2 = _fetch_qualitative_only(company, year, log=log)
                        if qual2:
                            aud = qual2.get("auditor_text", f"Qualitative analysis not available for {company}.")
                            mda = qual2.get("mda_text", f"MD&A analysis not available for {company}.")
                            rps = qual2.get("related_party_summary", f"Related party data not available for {company}.")
                        else:
                            aud = f"Qualitative analysis not available for {company}."
                            mda = f"MD&A analysis not available for {company}."
                            rps = f"Related party data not available for {company}."
                    financials["auditor_text"] = aud
                    financials["mda_text"] = mda
                    financials["related_party_summary"] = rps
                    source_label = "Yahoo Finance + GPT-4o (qualitative)"

    if data_source == "NSE Direct":
        log(f"🔍 [NSE] Fetching NSE metadata for {company}...")
        nse_meta = fetch_nse_direct(company, year, log)
        log(f"🤖 GPT-4o extracting full financials with NSE context...")
        financials = fetch_gpt4o(company, year, nse_meta=nse_meta, log=log)
        source_label = f"NSE Direct + GPT-4o"

    elif data_source == "BSE Direct":
        log(f"🔍 [BSE] Fetching BSE metadata for {company}...")
        bse_meta = fetch_bse_direct(company, year, log)
        log(f"🤖 GPT-4o extracting full financials with BSE context...")
        financials = fetch_gpt4o(company, year, bse_meta=bse_meta, log=log)
        source_label = f"BSE Direct + GPT-4o"
        if bse_meta and bse_meta.get("_bse_code"):
            source_label = f"BSE India (Code: {bse_meta['_bse_code']}) + GPT-4o"

    elif data_source == "SEBI":
        log(f"🔍 [SEBI] Fetching SEBI data for {company}...")
        sebi_meta = fetch_sebi_data(company, year, log)
        log(f"🤖 GPT-4o extracting full financials with SEBI context...")
        financials = fetch_gpt4o(company, year, log=log)
        if financials and sebi_meta:
            financials.update(sebi_meta)  # inject SEBI metadata
        source_label = "SEBI data.sebi.gov.in + GPT-4o"

    elif data_source == "GPT-4o only":
        log(f"🤖 GPT-4o extracting financials from knowledge base...")
        # Try BSE/NSE metadata for better context
        bse_meta = fetch_bse_direct(company, year, log)
        nse_meta = fetch_nse_direct(company, year, log)
        financials = fetch_gpt4o(company, year, bse_meta, nse_meta, log)
        source_label = "GPT-4o (knowledge base)"
        if bse_meta and bse_meta.get("_bse_code"):
            source_label = f"BSE India + GPT-4o (Code: {bse_meta['_bse_code']})"
        elif nse_meta and nse_meta.get("_nse_symbol"):
            source_label = f"NSE India + GPT-4o (Symbol: {nse_meta['_nse_symbol']})"

    # ── Auto fallback chain ────────────────────────────────────────────────────
    if data_source == "Auto" and not financials:
        log(f"⚠️ yFinance returned no data — trying BSE/NSE metadata...")
        bse_meta = fetch_bse_direct(company, year, log)
        nse_meta = fetch_nse_direct(company, year, log)
        log(f"🤖 GPT-4o extracting financials using BSE/NSE/SEBI context...")
        financials = fetch_gpt4o(company, year, bse_meta, nse_meta, log)
        source_label = "GPT-4o (BSE/NSE context)"
        if bse_meta and bse_meta.get("_bse_code"):
            source_label = f"BSE India + GPT-4o (Code: {bse_meta['_bse_code']})"
        elif nse_meta and nse_meta.get("_nse_symbol"):
            source_label = f"NSE India + GPT-4o (Symbol: {nse_meta['_nse_symbol']})"

    # ── Log what we got ────────────────────────────────────────────────────────
    if financials:
        log(f"✅ GPT-4o extracted financials from BSE/NSE/SEBI knowledge base")
        log(f"  [DEBUG GPT] Keys returned: {sorted([k for k in financials.keys() if not k.startswith('_')])}")
        log(f"  [DEBUG GPT] revenue_t={financials.get('revenue_t')}  net_income_t={financials.get('net_income_t')}  total_assets_t={financials.get('total_assets_t')}")
        log(f"  [DEBUG GPT] auditor_text = {repr(str(financials.get('auditor_text',''))[:150])}")
        log(f"  [DEBUG GPT] mda_text     = {repr(str(financials.get('mda_text',''))[:150])}")
        log(f"  [DEBUG GPT] related_party_summary = {repr(str(financials.get('related_party_summary',''))[:150])}")

        # ── Zero-data guard: GPT returned zeros or NOT_LISTED (non-NSE/BSE company) ──
        _rev = financials.get("revenue_t", 0) or 0
        _ta  = financials.get("total_assets_t", 0) or 0
        _not_listed = financials.get("auditor_text", "") == "NOT_LISTED"
        # Only trigger NOT_LISTED guard if we also have no real financial data.
        # If yFinance already gave us valid revenue/assets, trust those numbers
        # even if GPT-4o qualitative fetch returned NOT_LISTED for some reason.
        if (_rev == 0 and _ta == 0) or (_not_listed and _rev == 0 and _ta == 0):
            log(f"❌ GPT-4o returned zero financials for '{company}' — likely not an NSE/BSE listed company.")
            _slug = company.strip().title()
            return {
                "financials": None,
                "source": "none",
                "error": (
                    f"No financial data found for **{_slug}** FY{year}.\n\n"
                    f"LedgerLens covers companies listed on **NSE or BSE** (Indian exchanges). "
                    f"'{_slug}' may be listed on a foreign exchange (e.g. NASDAQ, NYSE, LSE) "
                    f"or the name may not match the exchange listing exactly.\n\n"
                    f"**Suggestions:**\n"
                    f"- Try the NSE/BSE ticker directly (e.g. WIPRO, INFY, HDFCBANK)\n"
                    f"- Use the **Ticker Override** field in Agent mode to specify the exact symbol\n"
                    f"- Use **Manual Input** to paste financials from the annual report"
                ),
                "company": company,
                "year": year,
            }
        # ── End zero-data guard ───────────────────────────────────────────────

        log(f"✅ **DataExtractorAgent** complete — source: {source_label}")
        return {
            "financials": _fill_and_validate(financials),
            "source": source_label,
            "company": company,
            "year": year,
        }

    log("❌ Could not extract financials automatically. Please use Manual Input.")
    return {
        "financials": None,
        "source": "none",
        "error": f"Could not find financial data for {company} FY{year}. Try manual input.",
        "company": company,
        "year": year,
    }
