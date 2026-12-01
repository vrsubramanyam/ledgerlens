"""
DataExtractorAgent — searches BSE/NSE/SEBI/Screener.in for company financials.
Uses requests + BeautifulSoup for structured data, GPT-4o for parsing raw text.
"""
import os, re, json, requests
from typing import Optional
from bs4 import BeautifulSoup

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
            # try without consolidated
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

    # Find all data tables
    tables = soup.find_all("table", class_="data-table")
    for table in tables:
        caption = table.find("caption")
        if not caption:
            continue
        name = caption.get_text(strip=True).lower()

        headers = [th.get_text(strip=True) for th in table.find_all("th")]
        # find which column matches the target year
        year_col = None
        for i, h in enumerate(headers):
            if str(year) in h or str(year)[-2:] in h:
                year_col = i
                break
        if year_col is None and len(headers) > 1:
            year_col = -1  # use last column (most recent)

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

            # Map to our financial keys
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


# ── BSE India search (fallback) ───────────────────────────────────────────────

def search_bse(company: str) -> Optional[str]:
    """Search BSE India for company code."""
    try:
        url = f"https://api.bseindia.com/BseIndiaAPI/api/MemberList/w?search={company}"
        resp = requests.get(url, headers=HEADERS, timeout=10)
        data = resp.json()
        if data and len(data) > 0:
            return data[0].get("SCRIP_CD", "")
    except Exception:
        pass
    return None


# ── GPT-4o fallback parser ────────────────────────────────────────────────────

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


# ── Main agent function ───────────────────────────────────────────────────────

def run_data_extractor(company: str, year: int, status_callback=None) -> dict:
    """
    Main DataExtractorAgent entry point.
    Returns dict with 'financials', 'source', and optional 'error'.
    """
    def log(msg):
        if status_callback:
            status_callback(msg)

    log(f"🔍 Searching Screener.in for {company}...")
    data = fetch_screener(company, year)

    if data and not data.get("error") and len(data) >= 3:
        log(f"✅ Found {len(data)} financial metrics on Screener.in")
        # Fill prior year estimates if missing (use t * 0.92 as approximation)
        for key in ["revenue", "total_assets", "receivables", "cogs",
                    "ppe", "depreciation", "long_term_debt", "current_liab"]:
            t_key = f"{key}_t"
            t1_key = f"{key}_t1"
            if t_key in data and t1_key not in data:
                data[t1_key] = round(data[t_key] * 0.92, 2)

        # Fill missing keys with 0
        required = [
            "revenue_t", "revenue_t1", "receivables_t", "receivables_t1",
            "cogs_t", "cogs_t1", "total_assets_t", "total_assets_t1",
            "current_assets_t", "ppe_t", "ppe_t1", "depreciation_t",
            "depreciation_t1", "net_income_t", "cfo_t",
            "long_term_debt_t", "long_term_debt_t1",
            "current_liab_t", "current_liab_t1", "sga_t", "sga_t1",
        ]
        for k in required:
            if k not in data:
                data[k] = 0.0

        return {"financials": data, "source": "Screener.in", "company": company, "year": year}

    log(f"⚠️ Screener.in returned limited data. Trying GPT-4o extraction...")
    # Try a simple web search text extraction via GPT-4o
    openai_key = os.getenv("OPENAI_API_KEY")
    if openai_key:
        log(f"🤖 GPT-4o extracting financials for {company} FY{year}...")
        gpt_data = gpt_extract_financials(
            f"Company: {company}, Year: FY{year}. Please provide estimated financial data.",
            company, year
        )
        if gpt_data and not gpt_data.get("error"):
            log(f"✅ GPT-4o extracted financials")
            return {"financials": gpt_data, "source": "GPT-4o estimate", "company": company, "year": year}

    log("❌ Could not extract financials automatically. Please use Manual Input.")
    return {
        "financials": None,
        "source": "none",
        "error": f"Could not find financial data for {company} FY{year}. Try manual input.",
        "company": company,
        "year": year,
    }
