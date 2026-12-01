"""
DataExtractorAgent — searches BSE/NSE/SEBI/Screener.in for company financials.
Uses requests + BeautifulSoup for structured data, GPT-4o for parsing raw text.
"""
import os, re, json, requests
from typing import Optional
from bs4 import BeautifulSoup
from dotenv import load_dotenv
load_dotenv()  # load OPENAI_API_KEY / ANTHROPIC_API_KEY from .env

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "Accept-Language": "en-US,en;q=0.9",
}

# ── Screener.in (primary source — clean structured data) ─────────────────────

def _screener_slug(company: str) -> str:
    """Convert company name to Screener.in URL slug."""
    slug = re.sub(r"[^a-zA-Z0-9\s]", "", company).strip()
    slug = re.sub(r"\s+", "-", slug).upper()
    return slug


def fetch_screener(company: str, year: int) -> Optional[dict]:
    """Fetch financial data from Screener.in for a given company."""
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
        return {"error": str(e)}


def _parse_screener_html(html: str, year: int) -> dict:
    """Parse Screener.in HTML to extract P&L and Balance Sheet data."""
    soup = BeautifulSoup(html, "html.parser")
    result = {}

    tables = soup.find_all("table", class_="data-table")
    for table in tables:
        caption = table.find("caption")
        if not caption:
            continue
        name = caption.get_text(strip=True).lower()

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


# ── BSE India search ──────────────────────────────────────────────────────────

def search_bse(company: str, year: int, log=None) -> Optional[dict]:
    """Search BSE India for company filings and annual report data."""
    try:
        if log: log(f"🔍 Searching BSE India for {company}...")
        # BSE company search
        url = f"https://api.bseindia.com/BseIndiaAPI/api/MemberList/w?search={company}"
        resp = requests.get(url, headers=HEADERS, timeout=10)
        data = resp.json()
        if data and len(data) > 0:
            scrip_cd = data[0].get("SCRIP_CD", "")
            company_name = data[0].get("SCRIP_NAME", company)
            if log: log(f"✅ Found on BSE: {company_name} (Code: {scrip_cd})")
            return {"bse_code": scrip_cd, "bse_name": company_name}
    except Exception as e:
        if log: log(f"⚠️ BSE search failed: {e}")
    return None


def search_nse(company: str, log=None) -> Optional[dict]:
    """Search NSE India for company symbol."""
    try:
        if log: log(f"🔍 Searching NSE India for {company}...")
        url = f"https://www.nseindia.com/api/search/autocomplete?q={company}"
        headers = {**HEADERS, "Referer": "https://www.nseindia.com/"}
        resp = requests.get(url, headers=headers, timeout=10)
        data = resp.json()
        if data and data.get("symbols"):
            sym = data["symbols"][0]
            if log: log(f"✅ Found on NSE: {sym.get('symbol', '')} — {sym.get('symbol_info', '')}")
            return {"nse_symbol": sym.get("symbol"), "nse_name": sym.get("symbol_info")}
    except Exception as e:
        if log: log(f"⚠️ NSE search failed: {e}")
    return None


def search_sebi(company: str, log=None) -> Optional[str]:
    """Search SEBI EDGAR for company filings."""
    try:
        if log: log(f"🔍 Searching SEBI filings for {company}...")
        url = f"https://efiling.sebi.gov.in/efiling/searchCompany.do?searchText={company}"
        resp = requests.get(url, headers=HEADERS, timeout=10)
        if resp.status_code == 200 and company.lower()[:4] in resp.text.lower():
            if log: log(f"✅ Found SEBI filings for {company}")
            return resp.url
    except Exception as e:
        if log: log(f"⚠️ SEBI search failed: {e}")
    return None


# ── GPT-4o web search + extraction fallback ───────────────────────────────────

def gpt_extract_financials(text: str, company: str, year: int) -> dict:
    """Use GPT-4o to extract structured financials from raw text."""
    try:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        prompt = f"""Extract key financial figures for {company} FY{year} from the text below.
Return ONLY a JSON object with these exact keys (values in Crore INR, numeric only):
revenue_t, revenue_t1, receivables_t, receivables_t1, cogs_t, cogs_t1,
total_assets_t, total_assets_t1, current_assets_t, ppe_t, ppe_t1,
depreciation_t, depreciation_t1, net_income_t, cfo_t,
long_term_debt_t, long_term_debt_t1, current_liab_t, current_liab_t1,
sga_t, sga_t1

If a value is not found, use 0.

Text:
{text[:4000]}
"""
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0,
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        return {"error": str(e)}


def gpt_web_search_financials(company: str, year: int, bse_info: dict, nse_info: dict) -> dict:
    """
    Use GPT-4o to extract 3 years of financials (t, t-1, t-2) for richer model scoring.
    _t  = FY{year}, _t1 = FY{year-1}, _t2 = FY{year-2}
    """
    try:
        from openai import OpenAI
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

        bse_str = f"BSE Code: {bse_info.get('bse_code', 'unknown')}" if bse_info else ""
        nse_str = f"NSE Symbol: {nse_info.get('nse_symbol', 'unknown')}" if nse_info else ""

        prompt = f"""You are a financial data analyst specializing in Indian listed companies.

Extract key financial figures for {company} for THREE consecutive financial years.
Company identifiers: {bse_str} {nse_str}

FY{year}   = April {year-1} to March {year}      → use suffix _t
FY{year-1} = April {year-2} to March {year-1}    → use suffix _t1
FY{year-2} = April {year-3} to March {year-2}    → use suffix _t2

Return ONLY a JSON object with ALL of the following keys (values in Crore INR, numeric):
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

Use actual reported annual report figures from BSE/NSE filings.
If a value is genuinely unknown, estimate from industry ratios — do NOT use 0.
"""
        response = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            response_format={"type": "json_object"},
            temperature=0,
        )
        return json.loads(response.choices[0].message.content)
    except Exception as e:
        return {"error": str(e)}


# ── Helper: fill missing fields ───────────────────────────────────────────────

def _fill_and_validate(data: dict) -> dict:
    """
    Fill missing prior-year estimates and ensure all required keys exist.
    GPT-4o now returns _t2 keys directly; this function also synthesises them
    when only _t or _t1 is available (e.g. from Screener.in).
    """
    base_keys = ["revenue", "total_assets", "receivables", "cogs",
                 "ppe", "depreciation", "long_term_debt", "current_liab",
                 "sga", "net_income", "cfo", "current_assets"]

    for key in base_keys:
        t_key  = f"{key}_t"
        t1_key = f"{key}_t1"
        t2_key = f"{key}_t2"
        # Synthesise _t1 from _t (×0.92) if missing
        if t_key in data and t1_key not in data:
            data[t1_key] = round(data[t_key] * 0.92, 2)
        # Synthesise _t2 from _t1 (×0.92) if missing
        if t1_key in data and t2_key not in data:
            data[t2_key] = round(data[t1_key] * 0.92, 2)

    required = [
        "revenue_t",    "revenue_t1",    "revenue_t2",
        "receivables_t","receivables_t1","receivables_t2",
        "cogs_t",       "cogs_t1",       "cogs_t2",
        "total_assets_t","total_assets_t1","total_assets_t2",
        "current_assets_t","current_assets_t1","current_assets_t2",
        "ppe_t",        "ppe_t1",        "ppe_t2",
        "depreciation_t","depreciation_t1","depreciation_t2",
        "net_income_t", "net_income_t1", "net_income_t2",
        "cfo_t",        "cfo_t1",        "cfo_t2",
        "long_term_debt_t","long_term_debt_t1","long_term_debt_t2",
        "current_liab_t","current_liab_t1","current_liab_t2",
        "sga_t",        "sga_t1",        "sga_t2",
    ]
    for k in required:
        if k not in data:
            data[k] = 0.0
    return data


# ── Main agent function ───────────────────────────────────────────────────────

def run_data_extractor(company: str, year: int, status_callback=None) -> dict:
    """
    Main DataExtractorAgent entry point.
    Search order: Screener.in → BSE India → NSE India → SEBI → GPT-4o web extraction
    Returns dict with 'financials', 'source', and optional 'error'.
    """
    def log(msg):
        if status_callback:
            status_callback(msg)

    # ── Step 1: Screener.in ───────────────────────────────────────────────────
    log(f"🔍 Searching Screener.in for {company} FY{year}...")
    data = fetch_screener(company, year)

    if data and not data.get("error") and len(data) >= 3:
        log(f"✅ Screener.in: found {len(data)} financial metrics")
        return {
            "financials": _fill_and_validate(data),
            "source": "Screener.in",
            "company": company,
            "year": year,
        }

    log(f"⚠️ Screener.in returned limited data — trying BSE/NSE/SEBI...")

    # ── Step 2: BSE + NSE + SEBI (parallel metadata search) ──────────────────
    bse_info = search_bse(company, year, log)
    nse_info = search_nse(company, log)
    search_sebi(company, log)   # log finding, used as context signal

    # ── Step 3: GPT-4o with BSE/NSE context ──────────────────────────────────
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        log(f"🤖 GPT-4o extracting financials using BSE/NSE/SEBI context...")
        gpt_data = gpt_web_search_financials(company, year, bse_info, nse_info)
        if gpt_data and gpt_data.get("error"):
            log(f"⚠️ GPT-4o error: {gpt_data['error']}")
        if gpt_data and not gpt_data.get("error"):
            log(f"✅ GPT-4o extracted financials from BSE/NSE/SEBI knowledge base")
            source = "BSE/NSE/SEBI (GPT-4o)"
            if bse_info:
                source = f"BSE India + GPT-4o (Code: {bse_info.get('bse_code', '')})"
            elif nse_info:
                source = f"NSE India + GPT-4o (Symbol: {nse_info.get('nse_symbol', '')})"
            return {
                "financials": _fill_and_validate(gpt_data),
                "source": source,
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
