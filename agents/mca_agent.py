"""
MCAAgent — Finds MCA filing URLs for a given company.

Does NOT download files automatically (MCA requires login + CAPTCHA).
Instead, returns direct deep-links the user can click to download and upload.

Supported filings:
  - Annual Report (PDF attached to AOC-4 or standalone)
  - Financial Statements (AOC-4)
  - Annual Return (MGT-7 / MGT-7A)

Usage:
  from agents.mca_agent import find_mca_filings
  result = find_mca_filings("Infosys", year=2024)
  # returns dict with 'cin', 'company_name', 'filings', 'mca_url', 'error'
"""

import os, re, json, requests
from typing import Optional
from bs4 import BeautifulSoup

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json, text/html, */*",
}

# MCA V3 base URLs
MCA_SEARCH_URL   = "https://efiling.mca.gov.in/efiling/AuthController?method=showLogin"
MCA_COMPANY_URL  = "https://www.mca.gov.in/MCA21VersionII/mca/html/MCACitizenServices/companysearch.html"
MCA_PUBLIC_DOC   = "https://efiling.mca.gov.in/EfilingV2/PublicDocumentCategorywiseAction?method=viewDocumentList"

# Known CINs for major listed companies (avoids search for common ones)
KNOWN_CINS = {
    "INFOSYS":           "L85110KA1981PLC013115",
    "INFY":              "L85110KA1981PLC013115",
    "TCS":               "L22210MH1995PLC084781",
    "TATACONSULTANCY":   "L22210MH1995PLC084781",
    "RELIANCE":          "L17110MH1973PLC019786",
    "RELIANCEINDUSTRIES":"L17110MH1973PLC019786",
    "WIPRO":             "L32102KA1945PLC020800",
    "HDFCBANK":          "L66010MH1994PLC080618",
    "ICICIBANK":         "L65190GJ1994PLC021012",
    "SBIN":              "L55230WB1921GOI022476",
    "STATEBANKOFINDIA":  "L55230WB1921GOI022476",
    "YESBANK":           "L65190MH2003PLC143249",
    "RAJESHEXPORTS":     "L36911KA1995PLC019358",
    "ILFS":              "L65191MH1987PLC042719",
}

# Form codes on MCA for the filing types we care about
FILING_FORMS = {
    "AOC-4":   {"label": "Financial Statements",        "form": "AOC-4"},
    "AOC-4CFS":{"label": "Consolidated Fin. Statements","form": "AOC-4CFS"},
    "MGT-7":   {"label": "Annual Return",               "form": "MGT-7"},
    "MGT-7A":  {"label": "Annual Return (small co.)",   "form": "MGT-7A"},
}


def _normalize(name: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", name.upper())


def _lookup_cin(company: str, log=None) -> Optional[str]:
    """Return CIN from known dict or MCA company search."""
    key = _normalize(company)
    for k, cin in KNOWN_CINS.items():
        if _normalize(k) in key or key in _normalize(k):
            if log: log(f"  [MCA] Known CIN for {company}: {cin}")
            return cin

    # Try MCA public company search API
    if log: log(f"  [MCA] Searching MCA portal for CIN of '{company}'...")
    try:
        search_url = (
            "https://www.mca.gov.in/MCA21VersionII/rest/api/company/search"
            f"?companyName={requests.utils.quote(company)}&rows=5&start=0"
        )
        r = requests.get(search_url, headers=HEADERS, timeout=10)
        if r.status_code == 200:
            data = r.json()
            companies = data.get("companySearchData", [])
            if companies:
                cin = companies[0].get("CIN", "")
                name = companies[0].get("companyName", "")
                if log: log(f"  [MCA] Found: {name} — CIN: {cin}")
                return cin
    except Exception as e:
        if log: log(f"  [MCA] Search API error: {e}")

    # Fallback: try MCA V3 search
    try:
        v3_url = (
            "https://efiling.mca.gov.in/EfilingV2/rest/api/v1/company/search"
            f"?companyName={requests.utils.quote(company)}&rows=5&start=0"
        )
        r = requests.get(v3_url, headers=HEADERS, timeout=10)
        if r.status_code == 200:
            data = r.json()
            items = data.get("data", {}).get("companySearchData", [])
            if items:
                cin = items[0].get("cin", "")
                name = items[0].get("companyName", "")
                if log: log(f"  [MCA] V3 Found: {name} — CIN: {cin}")
                return cin
    except Exception as e:
        if log: log(f"  [MCA] V3 search error: {e}")

    return None


def _build_mca_links(cin: str, year: int) -> dict:
    """
    Build direct MCA portal URLs for each filing type.
    MCA V3 public document URL pattern:
      https://efiling.mca.gov.in/EfilingV2/PublicDocumentCategorywiseAction
        ?method=viewDocumentList&cin=<CIN>&formType=<FORM>&year=<FY>
    """
    base = "https://efiling.mca.gov.in/EfilingV2/PublicDocumentCategorywiseAction"
    # MCA financial year: year refers to the year filing was submitted
    # FY2024 = year ending March 2024, filed by Sep/Nov 2024
    fy_mca = str(year)

    links = {}
    for form_code, meta in FILING_FORMS.items():
        url = (
            f"{base}?method=viewDocumentList"
            f"&cin={cin}"
            f"&formType={form_code}"
            f"&financialYear={fy_mca}"
        )
        links[form_code] = {
            "label": meta["label"],
            "form":  form_code,
            "url":   url,
        }

    # Also add a general company filings page (no form filter)
    links["ALL"] = {
        "label": "All Filings (MCA company page)",
        "form":  "ALL",
        "url":   f"https://www.mca.gov.in/MCA21VersionII/mca/html/MCACitizenServices/companysearch.html#{cin}",
    }

    return links


def find_mca_filings(
    company: str,
    year: int = 2024,
    log=None,
) -> dict:
    """
    Find MCA filing URLs for a company.

    Returns:
        {
          "cin": str,
          "company_name": str,
          "year": int,
          "filings": {
              "AOC-4":    {"label": ..., "url": ...},
              "MGT-7":    {"label": ..., "url": ...},
              ...
          },
          "mca_search_url": str,   # fallback: MCA search page for manual lookup
          "error": str | None,
        }
    """
    result = {
        "cin": None,
        "company_name": company,
        "year": year,
        "filings": {},
        "mca_search_url": f"https://www.mca.gov.in/MCA21VersionII/mca/html/MCACitizenServices/companysearch.html",
        "error": None,
    }

    if log: log(f"🏛️ **MCAAgent** — looking up filings for {company} FY{year}...")

    cin = _lookup_cin(company, log=log)
    if not cin:
        result["error"] = (
            f"Could not find CIN for '{company}'. "
            f"Search manually at the MCA portal."
        )
        if log: log(f"  [MCA] ⚠️  CIN not found — user must search manually")
        return result

    result["cin"] = cin
    result["filings"] = _build_mca_links(cin, year)

    # Build a clean company-specific MCA page URL
    result["mca_company_url"] = (
        f"https://efiling.mca.gov.in/EfilingV2/PublicDocumentCategorywiseAction"
        f"?method=viewDocumentList&cin={cin}"
    )

    if log:
        log(f"  [MCA] CIN: {cin}")
        log(f"  [MCA] Generated {len(result['filings'])} filing links")
        log(f"✅ **MCAAgent** complete — {len(result['filings'])-1} form links + company page")

    return result
