"""
FilingLinksAgent — Finds FREE filing download links for Indian listed companies.

MCA charges ₹100/company for public document access, so we use free sources:
  1. BSE India — annual reports, financial results (free, public)
  2. NSE India — same filings (free, public)
  3. Screener.in — annual report PDF links (free, public)
  4. Company IR page — direct investor relations link

Usage:
  from agents.mca_agent import find_filing_links
  result = find_filing_links("Infosys", year=2024)
  # returns dict with 'links', 'screener_url', 'bse_url', 'nse_url', 'error'
"""

import re, requests
from typing import Optional

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/html, */*",
}

# BSE scrip codes for major companies
BSE_CODES = {
    "INFOSYS":            "500209",
    "INFY":               "500209",
    "TCS":                "532540",
    "TATACONSULTANCY":    "532540",
    "RELIANCE":           "500325",
    "RELIANCEINDUSTRIES": "500325",
    "WIPRO":              "507685",
    "HDFCBANK":           "500180",
    "ICICIBANK":          "532174",
    "SBIN":               "500112",
    "STATEBANKOFINDIA":   "500112",
    "YESBANK":            "532648",
    "RAJESHEXPORTS":      "531500",
    "ILFS":               "IL&FS",   # not listed, skip BSE
    "HINDUNILVR":         "500696",
    "BHARTIAIRTEL":       "532454",
    "KOTAKBANK":          "500247",
    "AXISBANK":           "532215",
    "BAJFINANCE":         "500034",
    "MARUTI":             "532500",
    "HCLTECH":            "532281",
    "SUNPHARMA":          "524715",
    "LTIMINDTREE":        "540005",
    "TECHM":              "532755",
}

# NSE symbols for major companies
NSE_SYMBOLS = {
    "INFOSYS":            "INFY",
    "INFY":               "INFY",
    "TCS":                "TCS",
    "TATACONSULTANCY":    "TCS",
    "RELIANCE":           "RELIANCE",
    "RELIANCEINDUSTRIES": "RELIANCE",
    "WIPRO":              "WIPRO",
    "HDFCBANK":           "HDFCBANK",
    "ICICIBANK":          "ICICIBANK",
    "SBIN":               "SBIN",
    "STATEBANKOFINDIA":   "SBIN",
    "YESBANK":            "YESBANK",
    "RAJESHEXPORTS":      "RAJESHEXP",
    "HINDUNILVR":         "HINDUNILVR",
    "BHARTIAIRTEL":       "BHARTIARTL",
    "KOTAKBANK":          "KOTAKBANK",
    "AXISBANK":           "AXISBANK",
    "BAJFINANCE":         "BAJFINANCE",
    "MARUTI":             "MARUTI",
    "HCLTECH":            "HCLTECH",
    "SUNPHARMA":          "SUNPHARMA",
    "LTIMINDTREE":        "LTIM",
    "TECHM":              "TECHM",
}

# Investor Relations pages for major companies
IR_PAGES = {
    "INFY":       "https://www.infosys.com/investors/reports-filings/annual-report/annual/pages/index.aspx",
    "INFOSYS":    "https://www.infosys.com/investors/reports-filings/annual-report/annual/pages/index.aspx",
    "TCS":        "https://www.tcs.com/investor-relations/annual-reports",
    "RELIANCE":   "https://www.ril.com/InvestorRelations/FinancialReporting.aspx",
    "WIPRO":      "https://www.wipro.com/investors/annual-report/",
    "HDFCBANK":   "https://www.hdfcbank.com/content/bbp/repositories/723fb80a-2dde-42a3-9793-7ae1be57c87f/?folderPath=/website/investor-relations/Annual%20Report/",
    "ICICIBANK":  "https://www.icicibank.com/investor-relations/annual-report",
    "SBIN":       "https://sbi.co.in/web/investor-relations/annual-reports",
}


def _normalize(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", name.upper())


def _lookup_bse_code(company: str, log=None) -> Optional[str]:
    key = _normalize(company)
    for k, code in BSE_CODES.items():
        if _normalize(k) in key or key in _normalize(k):
            return code
    # Try BSE search API
    try:
        url = f"https://api.bseindia.com/BseIndiaAPI/api/ComHeader/w?quotetype=EQ&scripcode=&companyname={requests.utils.quote(company)}"
        r = requests.get(url, headers=HEADERS, timeout=8)
        if r.status_code == 200:
            data = r.json()
            if data:
                code = str(data[0].get("SCRIP_CD", ""))
                if code and code != "0":
                    if log: log(f"  [BSE] Found scrip code: {code}")
                    return code
    except Exception as e:
        if log: log(f"  [BSE] Search error: {e}")
    return None


def _lookup_nse_symbol(company: str, log=None) -> Optional[str]:
    key = _normalize(company)
    for k, sym in NSE_SYMBOLS.items():
        if _normalize(k) in key or key in _normalize(k):
            return sym
    # Try NSE search
    try:
        url = f"https://www.nseindia.com/api/search/autocomplete?q={requests.utils.quote(company)}"
        r = requests.get(url, headers={**HEADERS, "Referer": "https://www.nseindia.com"}, timeout=8)
        if r.status_code == 200:
            data = r.json()
            symbols = data.get("symbols", [])
            if symbols:
                sym = symbols[0].get("symbol", "")
                if sym:
                    if log: log(f"  [NSE] Found symbol: {sym}")
                    return sym
    except Exception as e:
        if log: log(f"  [NSE] Search error: {e}")
    return None


def find_filing_links(
    company: str,
    year: int = 2024,
    log=None,
) -> dict:
    """
    Find FREE filing download links for a listed Indian company.

    Returns:
        {
          "company": str,
          "year": int,
          "links": [{"label": str, "url": str, "source": str}],
          "error": str | None,
        }
    """
    result = {
        "company": company,
        "year": year,
        "links": [],
        "error": None,
    }

    if log: log(f"📂 **FilingLinksAgent** — finding free filings for {company} FY{year}...")

    key = _normalize(company)
    links = []

    # ── 1. Screener.in (always works for listed companies) ────────────────────
    screener_slug = key.lower()
    # Try common slug patterns
    screener_url = f"https://www.screener.in/company/{screener_slug}/consolidated/"
    links.append({
        "label":  f"📊 Screener.in — {company} financials & annual report links",
        "url":    screener_url,
        "source": "Screener.in",
        "note":   "Contains links to annual reports and BSE/NSE filings",
    })

    # ── 2. BSE filings ─────────────────────────────────────────────────────────
    bse_code = _lookup_bse_code(company, log=log)
    if bse_code and bse_code != "IL&FS":
        # BSE annual report filings page
        bse_filings_url = (
            f"https://www.bseindia.com/stock-share-price/xyz/xyz/{bse_code}/financials-annual-reports/"
        )
        # BSE results page (quarterly + annual)
        bse_results_url = (
            f"https://www.bseindia.com/corporates/ann.html?scrip={bse_code}&dur=A&annextype=annual report"
        )
        # BSE announcements (direct PDF links)
        bse_ann_url = (
            f"https://www.bseindia.com/corporates/ann.html?scrip={bse_code}&dur=A"
        )
        links.append({
            "label":  f"📋 BSE Annual Reports — {company} (Scrip: {bse_code})",
            "url":    f"https://www.bseindia.com/stock-share-price/x/x/{bse_code}/financials-annual-reports/",
            "source": "BSE India",
            "note":   "Free PDF downloads of annual reports",
        })
        links.append({
            "label":  f"📣 BSE Announcements (Annual Results) — {company}",
            "url":    bse_ann_url,
            "source": "BSE India",
            "note":   "Filter by 'Annual Report' to find the PDF",
        })

    # ── 3. NSE filings ─────────────────────────────────────────────────────────
    nse_sym = _lookup_nse_symbol(company, log=log)
    if nse_sym:
        nse_annual_url = (
            f"https://www.nseindia.com/get-quotes/equity?symbol={nse_sym}"
        )
        nse_filings_url = (
            f"https://www.nseindia.com/companies-listing/corporate-filings-annual-reports"
            f"?symbol={nse_sym}"
        )
        links.append({
            "label":  f"📋 NSE Annual Reports — {nse_sym}",
            "url":    nse_filings_url,
            "source": "NSE India",
            "note":   "Free PDF downloads",
        })

    # ── 4. Company IR page ─────────────────────────────────────────────────────
    for k, ir_url in IR_PAGES.items():
        if _normalize(k) in key or key in _normalize(k):
            links.append({
                "label":  f"🏢 {company} Investor Relations — Annual Reports",
                "url":    ir_url,
                "source": "Company IR",
                "note":   "Direct from company website",
            })
            break

    # ── 5. MCA note ───────────────────────────────────────────────────────────
    links.append({
        "label":  "🏛️ MCA Portal (₹100/company — use only if above don't work)",
        "url":    "https://www.mca.gov.in/MinistryV2/view+public+document.html",
        "source": "MCA",
        "note":   "Charges ₹100 per company. Use BSE/NSE links above instead.",
    })

    result["links"] = links

    if log:
        log(f"  [FilingLinks] Generated {len(links)} links for {company}")
        log(f"✅ **FilingLinksAgent** complete")

    return result
