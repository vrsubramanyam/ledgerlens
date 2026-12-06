"""
LedgerLens — Main Streamlit App
Phase 4: PDF upload → extract → human review → score → FRS report
"""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import uuid, json
from datetime import datetime, timezone
from dotenv import load_dotenv

load_dotenv()

# ── App init ──────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LedgerLens",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── DB init ───────────────────────────────────────────────────────────────────
from utils.db import init_db, SessionLocal, AnalysisRun, ExtractedData, \
    FeatureScore, FRSResult
init_db()

# ── Theme definitions ─────────────────────────────────────────────────────────
_THEMES = {
    "☀️ Light & Professional": {
        "sidebar_bg":      "#F8F9FA",
        "sidebar_text":    "#1A1A2E",
        "accent":          "#2563EB",
        "accent_light":    "#3B82F6",
        "nav_hover":       "#EEF2FF",
        "nav_active":      "#2563EB",
        "nav_active_text": "#FFFFFF",
        "header_bg":       "#EEF2FF",
        "header_text":     "#2563EB",
        "card_border":     "#2563EB",
        "section_color":   "#1A1A2E",
    },
    "🌊 Navy & Gold": {
        "sidebar_bg":      "#0D1B2A",
        "sidebar_text":    "#E8D5A3",
        "accent":          "#C9A84C",
        "accent_light":    "#F0D080",
        "nav_hover":       "#1A2E45",
        "nav_active":      "#C9A84C",
        "nav_active_text": "#0D1B2A",
        "header_bg":       "#0D1B2A",
        "header_text":     "#C9A84C",
        "card_border":     "#C9A84C",
        "section_color":   "#0D1B2A",
    },
    "💜 Deep Purple & Cyan": {
        "sidebar_bg":      "#1A0533",
        "sidebar_text":    "#C9F0FF",
        "accent":          "#00BCD4",
        "accent_light":    "#80DEEA",
        "nav_hover":       "#2D0A52",
        "nav_active":      "#00BCD4",
        "nav_active_text": "#1A0533",
        "header_bg":       "#1A0533",
        "header_text":     "#00BCD4",
        "card_border":     "#00BCD4",
        "section_color":   "#1A0533",
    },
    "🌿 Charcoal & Emerald": {
        "sidebar_bg":      "#1C2526",
        "sidebar_text":    "#D4F5E2",
        "accent":          "#2ECC71",
        "accent_light":    "#82E0AA",
        "nav_hover":       "#2C3E40",
        "nav_active":      "#2ECC71",
        "nav_active_text": "#1C2526",
        "header_bg":       "#1C2526",
        "header_text":     "#2ECC71",
        "card_border":     "#2ECC71",
        "section_color":   "#1C2526",
    },
    "🌙 Midnight Blue & White": {
        "sidebar_bg":      "#0A1628",
        "sidebar_text":    "#E8EDF5",
        "accent":          "#4A90D9",
        "accent_light":    "#A8C8F0",
        "nav_hover":       "#152238",
        "nav_active":      "#4A90D9",
        "nav_active_text": "#FFFFFF",
        "header_bg":       "#0A1628",
        "header_text":     "#4A90D9",
        "card_border":     "#4A90D9",
        "section_color":   "#0A1628",
    },
}

# ── Theme init ────────────────────────────────────────────────────────────────
if "theme_name" not in st.session_state:
    st.session_state["theme_name"] = "☀️ Light & Professional"
_T = _THEMES[st.session_state["theme_name"]]

# ── Nav items (defined here so CSS active-highlight can reference it) ─────────
_NAV_ITEMS = [
    ("🏠", "Home",         "Dashboard & metrics"),
    ("📤", "New Analysis", "Upload PDF or use Agent"),
    ("📋", "Review Queue", "Pending analyst reviews"),
    ("📊", "Run History",  "Past analyses & reports"),
    ("⚡", "Quick Start",  "Sample analysis walkthrough"),
    ("⚙️", "Settings",    "Data source & preferences"),
    ("📖", "About",       "About LedgerLens"),
]

# ── Styling ───────────────────────────────────────────────────────────────────
st.markdown(f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

/* ── Global font ── */
html, body, [class*="css"], .stApp, .stMarkdown, button, input, select, textarea {{
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
}}

/* ── Sidebar ── */
[data-testid="stSidebar"] {{
    background: {_T['sidebar_bg']} !important;
    border-right: 1px solid {_T['accent']}22;
}}
[data-testid="stSidebar"] > div:first-child {{
    padding-top: 1rem;
}}
[data-testid="stSidebar"] * {{
    color: {_T['sidebar_text']} !important;
    font-family: 'Inter', sans-serif !important;
}}
/* ── Sidebar collapse/expand buttons ── */
[data-testid="stSidebarCollapseButton"] button,
[data-testid="collapsedControl"] button {{
    background: transparent !important;
    border: none !important;
    position: relative !important;
    width: 2rem !important;
    height: 2rem !important;
    display: flex !important;
    align-items: center !important;
    justify-content: center !important;
    cursor: pointer !important;
}}
/* Hide the Material icon text */
[data-testid="stSidebarCollapseButton"] button svg,
[data-testid="stSidebarCollapseButton"] button span,
[data-testid="collapsedControl"] button svg,
[data-testid="collapsedControl"] button span {{
    display: none !important;
}}
/* Show clean arrow instead */
[data-testid="stSidebarCollapseButton"] button::after {{
    content: "◀";
    font-size: 1rem;
    color: {_T['sidebar_text']};
}}
[data-testid="collapsedControl"] button::after {{
    content: "▶";
    font-size: 1rem;
    color: #666;
}}

/* ── Nav buttons: secondary (inactive) ── */
[data-testid="stSidebar"] [data-testid="stButton"] > button[kind="secondary"] {{
    background: transparent !important;
    border: none !important;
    box-shadow: none !important;
    color: {_T['sidebar_text']} !important;
}}
[data-testid="stSidebar"] [data-testid="stButton"] > button {{
    width: 100% !important;
    display: flex !important;
    align-items: center !important;
    justify-content: flex-start !important;
    padding: 9px 12px !important;
    border-radius: 7px !important;
    margin: 1px 0 !important;
    background: transparent !important;
    border: none !important;
    color: {_T['sidebar_text']} !important;
    font-size: 0.88rem !important;
    font-weight: 500 !important;
    font-family: 'Inter', sans-serif !important;
    cursor: pointer !important;
    transition: background 0.15s !important;
    box-shadow: none !important;
    text-align: left !important;
}}
[data-testid="stSidebar"] [data-testid="stButton"] > button:hover {{
    background: {_T['accent']}22 !important;
    color: {_T['accent']} !important;
    border: none !important;
    box-shadow: none !important;
}}
[data-testid="stSidebar"] [data-testid="stButton"] > button:focus {{
    box-shadow: none !important;
    border: none !important;
    outline: none !important;
}}
[data-testid="stSidebar"] [data-testid="stButton"] > button p {{
    text-align: left !important;
    margin: 0 !important;
    font-size: 0.88rem !important;
    width: 100% !important;
}}
[data-testid="stSidebar"] [data-testid="stButton"] > button div {{
    text-align: left !important;
    justify-content: flex-start !important;
    width: 100% !important;
}}
/* ── Nav buttons: primary (active page) ── */
[data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"] {{
    background: {_T['accent']} !important;
    color: {_T['nav_active_text']} !important;
    font-weight: 700 !important;
    border: none !important;
    box-shadow: none !important;
}}
[data-testid="stSidebar"] [data-testid="stButton"] > button[kind="primary"]:hover {{
    background: {_T['accent_light']} !important;
    color: {_T['nav_active_text']} !important;
}}
[data-testid="stSidebar"] .stCaption,
[data-testid="stSidebar"] .stCaption * {{
    color: {_T['sidebar_text']}77 !important; font-size: 0.75rem;
}}
[data-testid="stSidebar"] .stSelectbox label {{
    font-size: 0.7rem !important; text-transform: uppercase;
    letter-spacing: 0.8px; color: {_T['sidebar_text']}66 !important;
    font-weight: 600;
}}
[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] {{
    background: {_T['nav_hover']} !important;
    border: 1px solid {_T['accent']}33 !important;
    border-radius: 6px !important;
}}
[data-testid="stSidebar"] .stSelectbox div[data-baseweb="select"] * {{
    color: {_T['sidebar_text']} !important;
    font-size: 0.85rem !important;
}}
[data-testid="stSidebar"] hr {{
    border-color: {_T['accent']}22 !important; margin: 8px 0;
}}

/* ── Sidebar brand ── */
.ll-brand {{
    padding: 0 4px 16px 4px;
    border-bottom: 1px solid {_T['accent']}33;
    margin-bottom: 6px;
}}
.ll-brand-name {{
    font-size: 1.25rem; font-weight: 800;
    color: {_T['accent']} !important; letter-spacing: 0.5px;
    line-height: 1.2;
}}
.ll-brand-sub {{
    font-size: 0.65rem; color: {_T['sidebar_text']}66 !important;
    letter-spacing: 1px; text-transform: uppercase; margin-top: 2px;
}}

/* ── Custom HTML nav items ── */
.ll-nav-section {{
    font-size: 0.6rem; text-transform: uppercase; letter-spacing: 1.5px;
    color: {_T['sidebar_text']}44 !important;
    padding: 14px 0 6px 0; font-weight: 700;
}}
.ll-nav-item {{
    display: flex; align-items: center; gap: 10px;
    padding: 9px 12px; border-radius: 7px;
    margin: 1px 0; cursor: pointer;
    font-size: 0.88rem; font-weight: 500;
    color: {_T['sidebar_text']} !important;
    transition: background 0.15s, color 0.15s;
    text-decoration: none !important;
    border: none; background: transparent;
    width: 100%; text-align: left;
    letter-spacing: 0.1px;
}}
.ll-nav-item:hover {{
    background: {_T['accent']}18 !important;
    color: {_T['accent_light']} !important;
}}
.ll-nav-item.active {{
    background: {_T['accent']} !important;
    color: {_T['nav_active_text']} !important;
    font-weight: 700;
}}
.ll-nav-icon {{ font-size: 1rem; width: 20px; text-align: center; flex-shrink: 0; }}
.ll-nav-label {{ flex: 1; }}

/* ── Main content ── */
.ll-page-header {{
    background: linear-gradient(135deg, {_T['header_bg']} 0%, {_T['nav_hover']} 100%);
    border-radius: 10px; padding: 18px 24px; margin-bottom: 20px;
    border-left: 4px solid {_T['accent']};
    display: flex; align-items: center; justify-content: space-between;
}}
.ll-page-title {{
    font-size: 1.5rem; font-weight: 800;
    color: {_T['accent']} !important; margin: 0; letter-spacing: -0.3px;
}}
.ll-page-sub {{
    font-size: 0.82rem; color: {_T['sidebar_text']}bb !important;
    margin: 3px 0 0 0; font-weight: 400;
}}
.ll-badge {{
    background: {_T['accent']}22; border: 1px solid {_T['accent']}55;
    border-radius: 20px; padding: 4px 12px;
    font-size: 0.72rem; color: {_T['accent']} !important;
    font-weight: 600; letter-spacing: 0.3px; white-space: nowrap;
}}

/* ── Stat cards ── */
.ll-stat-card {{
    background: white; border-radius: 10px; padding: 20px 16px;
    border: 1px solid #e9ecef;
    border-top: 3px solid {_T['accent']};
    text-align: center; box-shadow: 0 1px 6px rgba(0,0,0,0.05);
}}
.ll-stat-value {{
    font-size: 2rem; font-weight: 800; color: #1a1a2e; line-height: 1;
}}
.ll-stat-label {{
    font-size: 0.72rem; color: #8c9bab; text-transform: uppercase;
    letter-spacing: 0.8px; margin-top: 6px; font-weight: 600;
}}
.ll-stat-icon {{ font-size: 1.4rem; margin-bottom: 6px; }}

/* ── Metric cards ── */
.metric-card {{
    background: #f8f9fa; border-radius: 10px; padding: 16px;
    border-left: 4px solid {_T['card_border']}; margin: 8px 0;
}}

/* ── Section headers ── */
.section-header {{
    font-size: 0.95rem; font-weight: 700; color: {_T['section_color']};
    border-bottom: 2px solid {_T['card_border']}; padding-bottom: 4px;
    margin: 16px 0 8px 0;
}}

/* ── Flags ── */
.flag-warning {{ background:#FFF3CD; border-radius:6px; padding:8px 12px; margin:4px 0; }}
.flag-ok      {{ background:#D4EDDA; border-radius:6px; padding:8px 12px; margin:4px 0; }}
.frs-gauge-label {{ font-size: 2.5rem; font-weight: 800; text-align: center; }}
</style>
""", unsafe_allow_html=True)

# ── NSE company list (module-level so all tabs can use it) ───────────────────
_NSE_COMPANIES = [
    ("Infosys",                   "INFY.NS"),
    ("TCS",                       "TCS.NS"),
    ("Tata Consultancy Services", "TCS.NS"),
    ("Wipro",                     "WIPRO.NS"),
    ("HCL Technologies",          "HCLTECH.NS"),
    ("Tech Mahindra",             "TECHM.NS"),
    ("LTIMindtree",               "LTIM.NS"),
    ("Mphasis",                   "MPHASIS.NS"),
    ("Persistent Systems",        "PERSISTENT.NS"),
    ("Coforge",                   "COFORGE.NS"),
    ("Reliance Industries",       "RELIANCE.NS"),
    ("HDFC Bank",                 "HDFCBANK.NS"),
    ("ICICI Bank",                "ICICIBANK.NS"),
    ("State Bank of India",       "SBIN.NS"),
    ("Axis Bank",                 "AXISBANK.NS"),
    ("Kotak Mahindra Bank",       "KOTAKBANK.NS"),
    ("IndusInd Bank",             "INDUSINDBK.NS"),
    ("Bajaj Finance",             "BAJFINANCE.NS"),
    ("HDFC Life",                 "HDFCLIFE.NS"),
    ("SBI Life Insurance",        "SBILIFE.NS"),
    ("Larsen & Toubro",           "LT.NS"),
    ("ITC",                       "ITC.NS"),
    ("Hindustan Unilever",        "HINDUNILVR.NS"),
    ("Asian Paints",              "ASIANPAINT.NS"),
    ("Nestle India",              "NESTLEIND.NS"),
    ("Britannia",                 "BRITANNIA.NS"),
    ("Titan Company",             "TITAN.NS"),
    ("Tata Consumer Products",    "TATACONSUM.NS"),
    ("Maruti Suzuki",             "MARUTI.NS"),
    ("Tata Motors",               "TATAMOTORS.NS"),
    ("Mahindra & Mahindra",       "M&M.NS"),
    ("Hero MotoCorp",             "HEROMOTOCO.NS"),
    ("Bajaj Auto",                "BAJAJ-AUTO.NS"),
    ("Eicher Motors",             "EICHERMOT.NS"),
    ("Tata Steel",                "TATASTEEL.NS"),
    ("JSW Steel",                 "JSWSTEEL.NS"),
    ("Grasim Industries",         "GRASIM.NS"),
    ("UltraTech Cement",          "ULTRACEMCO.NS"),
    ("Shree Cement",              "SHREECEM.NS"),
    ("NTPC",                      "NTPC.NS"),
    ("Power Grid",                "POWERGRID.NS"),
    ("Coal India",                "COALINDIA.NS"),
    ("ONGC",                      "ONGC.NS"),
    ("IOC",                       "IOC.NS"),
    ("BPCL",                      "BPCL.NS"),
    ("Adani Ports",               "ADANIPORTS.NS"),
    ("Adani Enterprises",         "ADANIENT.NS"),
    ("Bharti Airtel",             "BHARTIARTL.NS"),
    ("Sun Pharma",                "SUNPHARMA.NS"),
    ("Dr Reddy's",                "DRREDDY.NS"),
    ("Cipla",                     "CIPLA.NS"),
    ("Divi's Laboratories",       "DIVISLAB.NS"),
    ("Apollo Hospitals",          "APOLLOHOSP.NS"),
    # Mid-caps & commonly analysed
    ("Rajesh Exports",            "RAJESHEXPO.NS"),
    ("Zomato",                    "ZOMATO.NS"),
    ("Paytm",                     "PAYTM.NS"),
    ("Nykaa",                     "FSN.NS"),
    ("PB Fintech",                "POLICYBZR.NS"),
    ("Delhivery",                 "DELHIVERY.NS"),
    ("Vedanta",                   "VEDL.NS"),
    ("Hindalco",                  "HINDALCO.NS"),
    ("Ambuja Cements",            "AMBUJACEM.NS"),
    ("ACC",                       "ACC.NS"),
    ("Havells India",             "HAVELLS.NS"),
    ("Voltas",                    "VOLTAS.NS"),
    ("Godrej Consumer Products",  "GODREJCP.NS"),
    ("Pidilite Industries",       "PIDILITIND.NS"),
    ("Berger Paints",             "BERGEPAINT.NS"),
    ("Marico",                    "MARICO.NS"),
    ("Dabur India",               "DABUR.NS"),
    ("Emami",                     "EMAMILTD.NS"),
    ("Colgate-Palmolive",         "COLPAL.NS"),
    ("Page Industries",           "PAGEIND.NS"),
    ("Muthoot Finance",           "MUTHOOTFIN.NS"),
    ("Cholamandalam Finance",     "CHOLAFIN.NS"),
    ("Shriram Finance",           "SHRIRAMFIN.NS"),
    ("SBI Cards",                 "SBICARD.NS"),
    ("Lupin",                     "LUPIN.NS"),
    ("Torrent Pharma",            "TORNTPHARM.NS"),
    ("Alkem Laboratories",        "ALKEM.NS"),
    ("Abbott India",              "ABBOTINDIA.NS"),
    ("Pfizer India",              "PFIZER.NS"),
    ("Biocon",                    "BIOCON.NS"),
    ("Aurobindo Pharma",          "AUROPHARMA.NS"),
    ("Ipca Laboratories",         "IPCALAB.NS"),
    ("Crompton Greaves",          "CROMPTON.NS"),
    ("Dixon Technologies",        "DIXON.NS"),
    ("Kaynes Technology",         "KAYNES.NS"),
    ("Bharat Electronics",        "BEL.NS"),
    ("HAL",                       "HAL.NS"),
    ("BHEL",                      "BHEL.NS"),
    ("Siemens India",             "SIEMENS.NS"),
    ("ABB India",                 "ABB.NS"),
    ("Cummins India",             "CUMMINSIND.NS"),
    ("Thermax",                   "THERMAX.NS"),
    ("Ashok Leyland",             "ASHOKLEY.NS"),
    ("Tata Power",                "TATAPOWER.NS"),
    ("Adani Green Energy",        "ADANIGREEN.NS"),
    ("Adani Total Gas",           "ATGL.NS"),
    ("Info Edge",                 "NAUKRI.NS"),
    ("Indiamart Intermesh",       "INDIAMART.NS"),
    ("Nazara Technologies",       "NAZARA.NS"),
    # Banks & NBFCs
    ("Yes Bank",                  "YESBANK.NS"),
    ("Bank of Baroda",            "BANKBARODA.NS"),
    ("Punjab National Bank",      "PNB.NS"),
    ("Canara Bank",               "CANBK.NS"),
    ("Union Bank of India",       "UNIONBANK.NS"),
    ("Bank of India",             "BANKINDIA.NS"),
    ("Indian Bank",               "INDIANB.NS"),
    ("Federal Bank",              "FEDERALBNK.NS"),
    ("IDFC First Bank",           "IDFCFIRSTB.NS"),
    ("Bandhan Bank",              "BANDHANBNK.NS"),
    ("AU Small Finance Bank",     "AUBANK.NS"),
    ("RBL Bank",                  "RBLBANK.NS"),
    ("City Union Bank",           "CUB.NS"),
    ("Karur Vysya Bank",          "KVB.NS"),
    ("South Indian Bank",         "SOUTHBANK.NS"),
    ("DCB Bank",                  "DCBBANK.NS"),
    ("LIC Housing Finance",       "LICHSGFIN.NS"),
    ("HDFC",                      "HDFC.NS"),
    ("Bajaj Finserv",             "BAJAJFINSV.NS"),
    ("Mahindra Finance",          "M&MFIN.NS"),
    ("L&T Finance",               "LTF.NS"),
    ("Piramal Enterprises",       "PEL.NS"),
    ("Manappuram Finance",        "MANAPPURAM.NS"),
    # Pharma & Healthcare
    ("Max Healthcare",            "MAXHEALTH.NS"),
    ("Fortis Healthcare",         "FORTIS.NS"),
    ("Narayana Hrudayalaya",      "NH.NS"),
    ("Krishna Institute",         "KIMS.NS"),
    ("Glenmark Pharma",           "GLENMARK.NS"),
    ("Natco Pharma",              "NATCOPHARM.NS"),
    ("Ajanta Pharma",             "AJANTPHARM.NS"),
    ("Granules India",            "GRANULES.NS"),
    ("Suven Pharmaceuticals",     "SUVENPHAR.NS"),
    # Auto & Auto Ancillary
    ("Bosch India",               "BOSCHLTD.NS"),
    ("Motherson Sumi",            "MOTHERSON.NS"),
    ("Minda Industries",          "MINDAIND.NS"),
    ("Bharat Forge",              "BHARATFORG.NS"),
    ("Exide Industries",          "EXIDEIND.NS"),
    ("Amara Raja Energy",         "AMARAJABAT.NS"),
    ("Balkrishna Industries",     "BALKRISIND.NS"),
    ("TVS Motor",                 "TVSMOTOR.NS"),
    ("Bajaj Electricals",         "BAJAJELEC.NS"),
    # Infra & Real Estate
    ("DLF",                       "DLF.NS"),
    ("Godrej Properties",         "GODREJPROP.NS"),
    ("Oberoi Realty",             "OBEROIRLTY.NS"),
    ("Prestige Estates",          "PRESTIGE.NS"),
    ("Brigade Enterprises",       "BRIGADE.NS"),
    ("Phoenix Mills",             "PHOENIXLTD.NS"),
    ("Ircon International",       "IRCON.NS"),
    ("KEC International",         "KEC.NS"),
    ("Kalpataru Projects",        "KPIL.NS"),
    # Energy & Utilities
    ("Torrent Power",             "TORNTPOWER.NS"),
    ("JSW Energy",                "JSWENERGY.NS"),
    ("CESC",                      "CESC.NS"),
    ("Gujarat Gas",               "GUJGASLTD.NS"),
    ("Petronet LNG",              "PETRONET.NS"),
    ("GAIL",                      "GAIL.NS"),
    ("HPCL",                      "HINDPETRO.NS"),
    # Consumer & Retail
    ("Avenue Supermarts",         "DMART.NS"),
    ("Trent",                     "TRENT.NS"),
    ("Aditya Birla Fashion",      "ABFRL.NS"),
    ("Relaxo Footwear",           "RELAXO.NS"),
    ("V-Mart Retail",             "VMART.NS"),
    ("Westlife Foodworld",        "WESTLIFE.NS"),
    ("Jubilant Foodworks",        "JUBLFOOD.NS"),
    ("Devyani International",     "DEVYANI.NS"),
    # Chemicals & Materials
    ("UPL",                       "UPL.NS"),
    ("PI Industries",             "PIIND.NS"),
    ("SRF",                       "SRF.NS"),
    ("Deepak Nitrite",            "DEEPAKNTR.NS"),
    ("Navin Fluorine",            "NAVINFLUOR.NS"),
    ("Aarti Industries",          "AARTIIND.NS"),
    ("Vinati Organics",           "VINATIORGA.NS"),
    ("Alkyl Amines",              "ALKYLAMINE.NS"),
    # Media & Telecom
    ("Zee Entertainment",         "ZEEL.NS"),
    ("Sun TV Network",            "SUNTV.NS"),
    ("PVR Inox",                  "PVRINOX.NS"),
    ("Dish TV",                   "DISHTV.NS"),
    ("Vodafone Idea",             "IDEA.NS"),
    # Logistics & Trading
    ("Container Corp",            "CONCOR.NS"),
    ("Blue Dart Express",         "BLUEDART.NS"),
    ("Mahindra Logistics",        "MAHLOG.NS"),
    ("TCI Express",               "TCIEXP.NS"),
    ("JSW Infrastructure",        "JSWINFRA.NS"),
    # Misc large-caps often analysed
    ("Adani Power",               "ADANIPOWER.NS"),
    ("Adani Wilmar",              "AWL.NS"),
    ("Adani Transmission",        "ADANITRANS.NS"),
    ("Tata Communications",       "TATACOMM.NS"),
    ("Mphasis",                   "MPHASIS.NS"),
    ("Hexaware Technologies",     "HEXAWARE.NS"),
    ("Zensar Technologies",       "ZENSARTECH.NS"),
    ("KPIT Technologies",         "KPITTECH.NS"),
    ("Birlasoft",                 "BSOFT.NS"),
    ("Mastech Digital",           "MASTECH.NS"),
]


@st.cache_data(ttl=3600, show_spinner=False)
def _ai_resolve_ticker(query: str) -> tuple:
    """
    Ask GPT-4o to resolve a company name or partial ticker to
    (company_name, NSE_ticker). Returns ("", "") on failure.
    Cached for 1 hour to avoid repeated API calls.
    """
    try:
        import openai, os
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            return ("", "")
        client = openai.OpenAI(api_key=api_key)
        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[{
                "role": "system",
                "content": (
                    "You are a financial data expert for Indian stock markets. "
                    "Given a company name or partial ticker, return the official NSE ticker symbol "
                    "and full company name. Reply in EXACTLY this format and nothing else:\n"
                    "NAME: <Full Company Name>\nTICKER: <SYMBOL.NS>\n"
                    "If you cannot identify it, reply: NAME: UNKNOWN\nTICKER: UNKNOWN"
                )
            }, {
                "role": "user",
                "content": f"Company or ticker: {query}"
            }],
            max_tokens=60,
            temperature=0,
        )
        text = resp.choices[0].message.content.strip()
        name, ticker = "", ""
        for line in text.splitlines():
            if line.startswith("NAME:"):
                name = line.replace("NAME:", "").strip()
            elif line.startswith("TICKER:"):
                ticker = line.replace("TICKER:", "").strip()
        if name == "UNKNOWN" or ticker == "UNKNOWN":
            return ("", "")
        # Ensure .NS suffix
        if ticker and not ticker.endswith(".NS"):
            ticker = ticker + ".NS"
        return (name, ticker)
    except Exception:
        return ("", "")


# ── Sidebar ───────────────────────────────────────────────────────────────────
# (_NAV_ITEMS defined above, before CSS block)

# Initialise page — query param wins over session state (survives anchor-nav reloads)
if "page" not in st.session_state:
    st.session_state["page"] = st.query_params.get("page", "About")
elif st.query_params.get("page") and st.query_params.get("page") != st.session_state["page"]:
    st.session_state["page"] = st.query_params["page"]
# Keep query param in sync so the URL reflects current page
st.query_params["page"] = st.session_state["page"]

with st.sidebar:
    # ── Brand (native widgets — avoids HTML iframe overlapping buttons) ────────
    st.markdown(f"### 🔍 LedgerLens")
    st.caption("AI Fraud Detection · India")
    st.divider()

    # ── Nav: pure st.button, active page gets type="primary" ─────────────────
    st.caption("NAVIGATION")
    _active_page = st.session_state.get("page", "About")
    _qp = st.query_params.get("page", "")
    print(f"[DEBUG NAV] query_params={dict(st.query_params)}, session_page={_active_page}, _qp={_qp}")
    for icon, label, _tooltip in _NAV_ITEMS:
        _is_active = (label == _active_page)
        if st.button(
            f"{icon}  {label}",
            key=f"nav_{label}",
            use_container_width=True,
            type="primary" if _is_active else "secondary",
        ):
            print(f"[DEBUG NAV] Switching page to: {label}")
            st.session_state["page"] = label
            st.query_params["page"] = label
            st.rerun()

    st.divider()

    # ── Data Source ───────────────────────────────────────────────────────────
    st.caption("DATA SOURCE")
    data_source = st.selectbox(
        "Financial data from:",
        ["Auto", "yFinance", "NSE Direct", "BSE Direct", "SEBI", "GPT-4o only"],
        index=0,
        label_visibility="collapsed",
        help=(
            "Auto: tries yFinance first, falls back to GPT-4o\n"
            "yFinance: Yahoo Finance — real data, no key needed\n"
            "NSE Direct: NSE India API metadata + GPT-4o\n"
            "BSE Direct: BSE India API metadata + GPT-4o\n"
            "SEBI: data.sebi.gov.in datasets + GPT-4o\n"
            "GPT-4o only: OpenAI knowledge base (always works)"
        )
    )
    st.session_state["data_source"] = data_source
    _src_icons = {
        "Auto": "🔄 Tries all sources",
        "yFinance": "📈 Real-time data",
        "NSE Direct": "🏦 NSE metadata",
        "BSE Direct": "🏦 BSE metadata",
        "SEBI": "🏛️ SEBI datasets",
        "GPT-4o only": "🤖 AI knowledge base",
    }
    st.caption(_src_icons.get(data_source, ""))

    st.divider()

    # ── Theme picker ──────────────────────────────────────────────────────────
    st.caption("THEME")
    chosen_theme = st.selectbox(
        "Theme",
        list(_THEMES.keys()),
        index=list(_THEMES.keys()).index(st.session_state["theme_name"]),
        label_visibility="collapsed",
        key="theme_selector",
    )
    if chosen_theme != st.session_state["theme_name"]:
        st.session_state["theme_name"] = chosen_theme
        st.rerun()

    st.divider()
    st.caption("IIT Kanpur · AIPL Programme")
    st.caption("Team: LedgerLens Finance 2")

# ── Page variable (keep backward compat with old radio-based "page") ──────────
page = "🏠 " + st.session_state["page"] if not st.session_state["page"].startswith("🏠") else st.session_state["page"]
# Normalise to match old radio keys
_PAGE_MAP = {
    "Home":         "🏠 Home",
    "New Analysis": "📤 New Analysis",
    "Review Queue": "📋 Review Queue",
    "Run History":  "📊 Run History",
    "Quick Start":  "🏠 Home",   # redirect to home with sample
    "Settings":     "⚙️ Settings",
    "About":        "📖 About",
}
page = _PAGE_MAP.get(st.session_state["page"], "📖 About")

# ══════════════════════════════════════════════════════════════════════════════
# PAGE FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def _render_about():
    """Render the LedgerLens product landing page inside the app."""
    import streamlit.components.v1 as components
    _about_html = """
<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap">
<style>
*,*::before,*::after{box-sizing:border-box;margin:0;padding:0}
:root{
  --bg:#F7F8FA;--bg2:#FFFFFF;--fg:#0D1117;--fg2:#4B5563;
  --hero-bg:#050C18;--hero-fg:#E8EDF5;--accent:#1A6BF0;
  --accent-light:#EEF4FF;--border:rgba(0,0,0,0.08);--card-bg:#FFFFFF;
  --font-display:'Inter',sans-serif;--font-body:'Inter',sans-serif;
}
body{font-family:var(--font-body);font-size:15px;line-height:1.6;background:var(--bg);color:var(--fg)}
/* hero */
.hero{background:var(--hero-bg);color:var(--hero-fg);padding:3.5rem 1.5rem 3.5rem;position:relative;overflow:hidden}
.hero::before{content:"";position:absolute;inset:0;background:radial-gradient(ellipse 60% 50% at 70% 50%,rgba(26,107,240,0.14) 0%,transparent 70%);pointer-events:none}
.hero-inner{max-width:1050px;margin:0 auto;display:grid;grid-template-columns:1fr 1fr;gap:3rem;align-items:center}
@media(max-width:680px){.hero-inner{grid-template-columns:1fr;gap:2rem}}
.hero-eyebrow{display:inline-flex;align-items:center;gap:.5rem;font-size:.72rem;font-weight:600;letter-spacing:.1em;text-transform:uppercase;color:var(--accent);background:rgba(26,107,240,.12);border:1px solid rgba(26,107,240,.3);padding:.28rem .7rem;border-radius:2rem;margin-bottom:1.25rem}
.hero h1{font-family:'Inter',sans-serif;font-size:clamp(1.9rem,4vw,2.9rem);font-weight:800;line-height:1.1;letter-spacing:-.03em;margin-bottom:1rem}
.hero h1 span{color:var(--accent)}
.hero-desc{font-size:1rem;color:rgba(232,237,245,.72);line-height:1.7;margin-bottom:1.75rem;max-width:44ch}
.btn-primary{background:var(--accent);color:#fff;font-weight:600;font-size:.9rem;padding:.65rem 1.5rem;border-radius:.4rem;border:none;cursor:pointer;text-decoration:none;display:inline-block}
/* score card */
.hero-visual{display:flex;justify-content:center}
.score-card{background:rgba(255,255,255,.05);border:1px solid rgba(255,255,255,.1);border-radius:.9rem;padding:1.5rem;width:100%;max-width:310px;backdrop-filter:blur(8px)}
.score-card-header{display:flex;justify-content:space-between;align-items:flex-start;margin-bottom:1.1rem}
.score-company{font-family:var(--font-display);font-weight:700;font-size:1rem;color:var(--hero-fg)}
.score-year{font-size:.75rem;color:rgba(232,237,245,.5);margin-top:.12rem}
.score-badge{background:rgba(220,38,38,.15);color:#F87171;border:1px solid rgba(220,38,38,.3);font-size:.68rem;font-weight:700;letter-spacing:.06em;padding:.18rem .55rem;border-radius:2rem}
.score-number{font-family:'Inter',sans-serif;font-size:3rem;font-weight:800;letter-spacing:-.03em;font-variant-numeric:tabular-nums;color:#F87171;line-height:1;margin-bottom:.2rem}
.score-label{font-size:.75rem;color:rgba(232,237,245,.5);margin-bottom:1rem}
.fbar{display:flex;align-items:center;gap:.55rem;margin-bottom:.4rem}
.fbar-label{font-size:.68rem;color:rgba(232,237,245,.6);width:2.2rem;flex-shrink:0}
.fbar-track{flex:1;height:4px;background:rgba(255,255,255,.08);border-radius:99px;overflow:hidden}
.fbar-fill{height:100%;border-radius:99px;background:#1A6BF0}
.fbar-val{font-size:.68rem;color:rgba(232,237,245,.6);width:1.8rem;text-align:right}
/* stats */
.stats-bar{background:#1A6BF0;color:#fff;padding:1rem 1.5rem}
.stats-inner{max-width:1050px;margin:0 auto;display:flex;justify-content:space-around;gap:1rem;flex-wrap:wrap}
.stat{text-align:center}
.stat-n{font-family:'Inter',sans-serif;font-size:1.6rem;font-weight:800;letter-spacing:-.02em;font-variant-numeric:tabular-nums;line-height:1}
.stat-l{font-size:.73rem;opacity:.82;margin-top:.15rem}
/* sections */
section{padding:3.5rem 1.5rem}
.section-inner{max-width:1050px;margin:0 auto}
.section-eyebrow{font-size:.7rem;font-weight:700;letter-spacing:.12em;text-transform:uppercase;color:var(--accent);margin-bottom:.6rem}
.section-title{font-family:'Inter',sans-serif;font-size:clamp(1.4rem,3vw,2rem);font-weight:800;line-height:1.15;letter-spacing:-.025em;margin-bottom:.9rem}
.section-sub{font-size:.95rem;color:var(--fg2);max-width:54ch;line-height:1.7}
/* models */
.models-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:1rem;margin-top:2.5rem}
@media(max-width:820px){.models-grid{grid-template-columns:repeat(2,1fr)}}
@media(max-width:520px){.models-grid{grid-template-columns:1fr}}
.model-card{background:var(--card-bg);border:1px solid var(--border);border-radius:.65rem;padding:1.25rem}
.model-id{font-family:var(--font-display);font-size:.7rem;font-weight:700;letter-spacing:.08em;color:var(--accent);margin-bottom:.4rem}
.model-name{font-weight:700;font-size:.92rem;margin-bottom:.35rem}
.model-desc{font-size:.82rem;color:var(--fg2);line-height:1.6}
.model-weight{display:inline-block;margin-top:.6rem;font-size:.68rem;font-weight:600;background:var(--accent-light);color:var(--accent);padding:.18rem .5rem;border-radius:2rem}
/* how it works */
.how-bg{background:var(--bg2)}
.steps{display:flex;flex-direction:column;gap:0;margin-top:2.5rem;position:relative}
.steps::before{content:"";position:absolute;left:1.6rem;top:.4rem;bottom:.4rem;width:2px;background:linear-gradient(to bottom,#1A6BF0,rgba(26,107,240,.1))}
.step{display:flex;gap:1.5rem;align-items:flex-start;padding:0 0 2rem}
.step:last-child{padding-bottom:0}
.step-num{flex-shrink:0;width:3.2rem;height:3.2rem;background:#1A6BF0;color:#fff;font-family:var(--font-display);font-weight:800;font-size:.9rem;border-radius:50%;display:flex;align-items:center;justify-content:center;position:relative;z-index:1;box-shadow:0 0 0 4px var(--bg2)}
.step-body h3{font-family:var(--font-display);font-weight:700;font-size:1rem;margin-bottom:.35rem}
.step-body p{font-size:.875rem;color:var(--fg2);line-height:1.65}
/* bands */
.bands{display:grid;grid-template-columns:repeat(4,1fr);gap:.9rem;margin-top:2.5rem}
@media(max-width:680px){.bands{grid-template-columns:repeat(2,1fr)}}
.band-card{border-radius:.65rem;padding:1.25rem;border:1px solid var(--border)}
.band-low{background:rgba(22,163,74,.06);--bc:#16A34A}
.band-mod{background:rgba(202,138,4,.06);--bc:#CA8A04}
.band-high{background:rgba(234,88,12,.06);--bc:#EA580C}
.band-crit{background:rgba(220,38,38,.06);--bc:#DC2626}
.band-range{font-family:'Inter',sans-serif;font-size:1.3rem;font-weight:800;letter-spacing:-.02em;font-variant-numeric:tabular-nums;color:var(--bc);margin-bottom:.35rem}
.band-name{font-weight:700;font-size:.9rem;color:var(--bc);margin-bottom:.35rem}
.band-desc{font-size:.78rem;color:var(--fg2);line-height:1.6}
/* hitl */
.hitl-grid{display:grid;grid-template-columns:1fr 1fr;gap:2.5rem;align-items:start;margin-top:2.5rem}
@media(max-width:680px){.hitl-grid{grid-template-columns:1fr}}
.gate-list{display:flex;flex-direction:column;gap:.6rem}
.gate-item{display:flex;gap:.85rem;align-items:flex-start;padding:.85rem;background:var(--card-bg);border:1px solid var(--border);border-radius:.55rem}
.gate-id{flex-shrink:0;width:1.9rem;height:1.9rem;background:#1A6BF0;color:#fff;font-family:var(--font-display);font-weight:700;font-size:.68rem;border-radius:.3rem;display:flex;align-items:center;justify-content:center}
.gate-id.auto{background:#16A34A}
.gate-body-name{font-weight:600;font-size:.85rem}
.gate-body-desc{font-size:.75rem;color:var(--fg2);margin-top:.12rem}
.hitl-why h3{font-family:var(--font-display);font-weight:700;font-size:1.15rem;margin-bottom:.85rem}
.hitl-why p{font-size:.88rem;color:var(--fg2);line-height:1.7;margin-bottom:.85rem}
/* features */
.features-grid{display:grid;grid-template-columns:repeat(3,1fr);gap:1.25rem;margin-top:2.5rem}
@media(max-width:820px){.features-grid{grid-template-columns:repeat(2,1fr)}}
@media(max-width:520px){.features-grid{grid-template-columns:1fr}}
.feat-card{padding:1.25rem;background:var(--card-bg);border:1px solid var(--border);border-radius:.65rem}
.feat-icon{font-size:1.4rem;margin-bottom:.6rem}
.feat-title{font-weight:700;font-size:.9rem;margin-bottom:.35rem}
.feat-desc{font-size:.8rem;color:var(--fg2);line-height:1.6}
/* footer */
footer{background:var(--hero-bg);color:rgba(232,237,245,.5);padding:2rem 1.5rem}
.footer-inner{max-width:1050px;margin:0 auto;display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:.85rem}
.footer-logo{font-family:var(--font-display);font-weight:800;font-size:1rem;color:#fff}
.footer-note{font-size:.78rem}
</style>
</head>
<body>
<!-- HERO -->
<div class="hero">
  <div class="hero-inner">
    <div>
      <div class="hero-eyebrow">IIT Kanpur · AIPL Group Project</div>
      <h1>AI-Powered <span>Fraud Risk</span> Detection for Indian Markets</h1>
      <p class="hero-desc">LedgerLens analyses NSE-listed company filings with six AI models — Beneish M-Score, FinBERT, GPT-4o, and more — producing a transparent Fraud Risk Score with mandatory analyst review gates.</p>
    </div>
    <div class="hero-visual">
      <div class="score-card">
        <div class="score-card-header">
          <div><div class="score-company">Rajesh Exports</div><div class="score-year">FY 2024 · Annual Report</div></div>
          <div class="score-badge">HIGH RISK</div>
        </div>
        <div class="score-number">57.6</div>
        <div class="score-label">Fraud Risk Score / 100</div>
        <div class="fbar"><span class="fbar-label">F4</span><div class="fbar-track"><div class="fbar-fill" style="width:71.5%;background:#EF4444"></div></div><span class="fbar-val">71.5</span></div>
        <div class="fbar"><span class="fbar-label">F5</span><div class="fbar-track"><div class="fbar-fill" style="width:47.4%"></div></div><span class="fbar-val">47.4</span></div>
        <div class="fbar"><span class="fbar-label">F6</span><div class="fbar-track"><div class="fbar-fill" style="width:55.9%;background:#F97316"></div></div><span class="fbar-val">55.9</span></div>
        <div class="fbar"><span class="fbar-label">F7</span><div class="fbar-track"><div class="fbar-fill" style="width:73%;background:#EF4444"></div></div><span class="fbar-val">73.0</span></div>
        <div class="fbar"><span class="fbar-label">F8</span><div class="fbar-track"><div class="fbar-fill" style="width:65%;background:#F97316"></div></div><span class="fbar-val">65.0</span></div>
        <div class="fbar"><span class="fbar-label">F9</span><div class="fbar-track"><div class="fbar-fill" style="width:12%;background:#22C55E"></div></div><span class="fbar-val">12.0</span></div>
      </div>
    </div>
  </div>
</div>
<!-- STATS -->
<div class="stats-bar">
  <div class="stats-inner">
    <div class="stat"><div class="stat-n">6</div><div class="stat-l">AI Models in Parallel</div></div>
    <div class="stat"><div class="stat-n">NSE+BSE</div><div class="stat-l">Exchange Coverage</div></div>
    <div class="stat"><div class="stat-n">5</div><div class="stat-l">HITL Review Gates</div></div>
    <div class="stat"><div class="stat-n">100%</div><div class="stat-l">Analyst Sign-off Required</div></div>
  </div>
</div>
<!-- MODELS -->
<section>
  <div class="section-inner">
    <div class="section-eyebrow">The Engine</div>
    <h2 class="section-title">Six AI Models, One Composite Score</h2>
    <p class="section-sub">Every analysis runs F4 through F9 in parallel — quantitative accounting ratios, time-series anomalies, peer benchmarks, related-party network analysis, auditor sentiment, and management tone — weighted and combined into a single explainable FRS.</p>
    <div class="models-grid">
      <div class="model-card"><div class="model-id">F4 · BENEISH M-SCORE</div><div class="model-name">Earnings Manipulation</div><div class="model-desc">Eight financial ratios adapted from Beneish's original model, recalibrated for Indian GAAP reporting conventions and INR scale.</div><span class="model-weight">30% weight</span></div>
      <div class="model-card"><div class="model-id">F5 · TEMPORAL ANOMALY</div><div class="model-name">Time-Series Deviation</div><div class="model-desc">Z-score analysis across three financial years, flagging abrupt shifts in key ratios that deviate from the company's own historical pattern.</div><span class="model-weight">20% weight</span></div>
      <div class="model-card"><div class="model-id">F6 · PEER BENCHMARKING</div><div class="model-name">Industry Percentile</div><div class="model-desc">Ranks each company against NSE sector peers on profitability, leverage, and working-capital metrics — isolating outliers from industry norms.</div><span class="model-weight">15% weight</span></div>
      <div class="model-card"><div class="model-id">F7 · NETWORK GRAPH</div><div class="model-name">Related-Party Risk</div><div class="model-desc">NLP extraction of related-party transactions from disclosures, scored on volume, opacity, and centrality to promoter-linked entities.</div><span class="model-weight">10% weight</span></div>
      <div class="model-card"><div class="model-id">F8 · AUDITOR NLP</div><div class="model-name">Audit Opinion Sentiment</div><div class="model-desc">FinBERT classifies auditor opinion paragraphs — qualified, adverse, emphasis-of-matter — and penalises risk proportional to severity.</div><span class="model-weight">15% weight</span></div>
      <div class="model-card"><div class="model-id">F9 · MD&A TONE</div><div class="model-name">Management Commentary</div><div class="model-desc">GPT-4o analyses MD&A language for optimism-performance divergence, hedging, and obfuscation patterns linked to earnings management.</div><span class="model-weight">10% weight</span></div>
    </div>
  </div>
</section>
<!-- HOW IT WORKS -->
<section class="how-bg">
  <div class="section-inner">
    <div class="section-eyebrow">Pipeline</div>
    <h2 class="section-title">From Filing to Risk Report in Minutes</h2>
    <p class="section-sub">Enter a company name or upload an annual report PDF. Six specialised agents run in sequence — extracting, enriching, scoring, gating, explaining, and answering questions — pausing for mandatory analyst review whenever a risk gate fires.</p>
    <div class="steps">
      <div class="step"><div class="step-num">1</div><div class="step-body"><h3>DataExtractorAgent</h3><p>Fetches financials from yFinance, NSE Direct, BSE Direct, SEBI, or GPT-4o — tries all sources in priority order and falls back automatically. Extracts auditor text, MD&A narrative, and related-party disclosures.</p></div></div>
      <div class="step"><div class="step-num">2</div><div class="step-body"><h3>FilingLinksAgent</h3><p>Resolves company names to BSE/NSE ticker symbols, fetches annual report filing URLs from exchange portals, and stages PDF documents for downstream extraction.</p></div></div>
      <div class="step"><div class="step-num">3</div><div class="step-body"><h3>FraudScorerAgent</h3><p>Runs F4–F9 models concurrently using ThreadPoolExecutor, normalises each to a 0–100 scale, applies weighted aggregation, and evaluates escalation rules (Rule A: boundary breach, Rule B: multi-high elevation).</p></div></div>
      <div class="step"><div class="step-num">4</div><div class="step-body"><h3>ReviewGateAgent</h3><p>Enforces 5 HITL checkpoints — G1 (data quality), G2 (high Beneish), G3 (multi-model elevation), G4 (critical FRS), G5 (final approval) — pausing the pipeline for mandatory analyst sign-off at each trigger.</p></div></div>
      <div class="step"><div class="step-num">5</div><div class="step-body"><h3>ExplainerAgent</h3><p>Computes SHAP-style feature contributions and generates a GPT-4o narrative covering risk summary, key drivers, escalation context, and analyst recommendation.</p></div></div>
      <div class="step"><div class="step-num">6</div><div class="step-body"><h3>ExecutiveQAAgent</h3><p>Claude Sonnet-powered Q&A over the completed analysis — analysts can ask natural language questions about scores, red flags, peer comparisons, and regulatory implications.</p></div></div>
    </div>
  </div>
</section>
<!-- BANDS -->
<section>
  <div class="section-inner">
    <div class="section-eyebrow">Risk Bands</div>
    <h2 class="section-title">What the Score Means</h2>
    <div class="bands">
      <div class="band-card band-low"><div class="band-range">0 – 30</div><div class="band-name">Low Risk</div><div class="band-desc">No material red flags. Standard monitoring cadence recommended.</div></div>
      <div class="band-card band-mod"><div class="band-range">31 – 50</div><div class="band-name">Moderate Risk</div><div class="band-desc">One or more elevated sub-scores. Enhanced scrutiny on next filing cycle.</div></div>
      <div class="band-card band-high"><div class="band-range">51 – 70</div><div class="band-name">High Risk</div><div class="band-desc">Multiple models flagging. Analyst review mandatory before report is finalised.</div></div>
      <div class="band-card band-crit"><div class="band-range">71 – 100</div><div class="band-name">Critical Risk</div><div class="band-desc">Severe signals across models. Escalation to compliance committee and deep-dive audit triggered.</div></div>
    </div>
  </div>
</section>
<!-- HITL -->
<section class="how-bg">
  <div class="section-inner">
    <div class="section-eyebrow">Human-in-the-Loop</div>
    <h2 class="section-title">AI Flags. Analysts Decide.</h2>
    <div class="hitl-grid">
      <div class="gate-list">
        <div class="gate-item"><div class="gate-id">G1</div><div><div class="gate-body-name">Data Quality Check</div><div class="gate-body-desc">Always fires after extraction. Analyst verifies extracted financial data before scoring begins.</div></div></div>
        <div class="gate-item"><div class="gate-id">G2</div><div><div class="gate-body-name">High Beneish Score Alert</div><div class="gate-body-desc">Fires when F4 Beneish M-Score exceeds 70. Analyst must approve to continue.</div></div></div>
        <div class="gate-item"><div class="gate-id">G3</div><div><div class="gate-body-name">Multi-Model Elevation</div><div class="gate-body-desc">Fires when three or more feature scores exceed 60. Signals systemic risk.</div></div></div>
        <div class="gate-item"><div class="gate-id">G4</div><div><div class="gate-body-name">Critical FRS Threshold</div><div class="gate-body-desc">Fires when overall FRS exceeds 65. Full escalation protocol activated.</div></div></div>
        <div class="gate-item"><div class="gate-id">G5</div><div><div class="gate-body-name">Final Report Gate</div><div class="gate-body-desc">Always fires. Analyst gives final approval before the PDF report is generated and stored.</div></div></div>
      </div>
      <div class="hitl-why">
        <h3>Why mandatory gates matter</h3>
        <p>Financial fraud detection is high-stakes. LedgerLens doesn't auto-approve — every run lands in the Review Queue as Pending, and a qualified analyst has the final word.</p>
        <p>The Review Queue tracks every run from pipeline start to analyst sign-off. Paused runs clearly show which gate fired and what action is needed.</p>
        <p>Escalation rules catch edge cases: Rule A flags runs where the FRS sits just below a threshold boundary; Rule B flags runs where multiple sub-scores are elevated even if the composite is not.</p>
      </div>
    </div>
  </div>
</section>
<!-- FEATURES -->
<section>
  <div class="section-inner">
    <div class="section-eyebrow">Platform</div>
    <h2 class="section-title">Built for Analyst Workflow</h2>
    <div class="features-grid">
      <div class="feat-card"><div class="feat-icon">🤖</div><div class="feat-title">AI Agent Pipeline</div><div class="feat-desc">Enter a company name and year — the full pipeline runs automatically. Covers any NSE/BSE-listed company via dynamic ticker resolution, with GPT-4o fallback for unlisted names.</div></div>
      <div class="feat-card"><div class="feat-icon">📄</div><div class="feat-title">PDF Annual Report Upload</div><div class="feat-desc">Upload any NSE/BSE annual report PDF. Text extraction, table parsing, and financial data identification run before scoring.</div></div>
      <div class="feat-card"><div class="feat-icon">✏️</div><div class="feat-title">Manual Data Input</div><div class="feat-desc">Enter financial data directly for companies not covered by automated extraction, or to override specific data points.</div></div>
      <div class="feat-card"><div class="feat-icon">📋</div><div class="feat-title">Review Queue</div><div class="feat-desc">Every run lands as Pending. Analysts review FRS, feature scores, and AI summary before approving or rejecting.</div></div>
      <div class="feat-card"><div class="feat-icon">🧠</div><div class="feat-title">Explainability</div><div class="feat-desc">SHAP feature contributions, a four-paragraph AI narrative, and FinBERT auditor sentiment — not just a score, but a reasoned case.</div></div>
      <div class="feat-card"><div class="feat-icon">📊</div><div class="feat-title">Run History & PDF Reports</div><div class="feat-desc">Full audit trail of every analysis. Download a branded PDF report per run, suitable for regulatory submissions and committee presentations.</div></div>
    </div>
  </div>
</section>
<!-- FOOTER -->
<footer>
  <div class="footer-inner">
    <div class="footer-logo">LedgerLens</div>
    <div class="footer-note">IIT Kanpur · AIPL Group Project · December 2026 · Built for Indian listed company analysis</div>
  </div>
</footer>
</body>
</html>
"""
    components.html(_about_html, height=4800, scrolling=True)


def _render_home():
    _T = _THEMES[st.session_state.get("theme_name", "🌊 Navy & Gold")]
    st.markdown(f"""
    <div class="ll-page-header">
        <div>
            <div class="ll-page-title">🔍 LedgerLens</div>
            <div class="ll-page-sub">AI-Powered Financial Fraud Detection for Indian Listed Companies</div>
        </div>
        <div class="ll-badge">IIT Kanpur · AIPL</div>
    </div>
    """, unsafe_allow_html=True)

    # ── Stat cards ────────────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)
    stats = [
        ("Total Analyses",    _db_count(),                                      "📊"),
        ("High / Critical",   _db_count_band("High") + _db_count_band("Critical"), "🚨"),
        ("Pending Review",    _db_count_status("pending"),                       "⏳"),
        ("Models Active",     "6  (F4–F9)",                                     "🤖"),
    ]
    for col, (label, value, icon) in zip([col1, col2, col3, col4], stats):
        with col:
            st.markdown(f"""
            <div class="ll-stat-card">
                <div style="font-size:1.5rem">{icon}</div>
                <div class="ll-stat-value">{value}</div>
                <div class="ll-stat-label">{label}</div>
            </div>
            """, unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_r = st.columns([2, 1])
    with col_l:
        st.markdown("### How It Works")
        steps = [
            ("1️⃣ Upload",   "Upload annual report PDF or enter data via AI Agent"),
            ("2️⃣ Extract",  "GPT-4o extracts structured financials from the filing"),
            ("3️⃣ Review",   "Analyst reviews and approves extracted data (Human Gate)"),
            ("4️⃣ Score",    "6 AI models run in parallel — Beneish M-Score, Temporal Anomaly, Peer Benchmarking, Network Graph, Auditor NLP, MD&A Tone"),
            ("5️⃣ Report",   "Fraud Risk Score (0–100) with SHAP explanations and downloadable PDF report"),
        ]
        for step, desc in steps:
            st.markdown(f"**{step}** — {desc}")

    with col_r:
        st.markdown("### Quick Start")
        st.caption("Try a pre-loaded sample analysis with Reliance Industries FY2025 data.")
        if st.button("▶ Run Sample Analysis (RIL FY2025)", use_container_width=True, type="primary"):
            st.session_state["run_sample"] = True
            st.session_state["page"] = "New Analysis"
            st.session_state["active_input_tab"] = 1   # go to Manual Input tab (pre-filled with RIL data)
            st.session_state["auto_run_sample"] = True  # auto-trigger the analysis run
            st.query_params["page"] = "New Analysis"
            st.rerun()
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("### Start New Analysis")
        if st.button("📤 Upload PDF / Agent Mode", use_container_width=True):
            st.session_state["page"] = "New Analysis"
            st.query_params["page"] = "New Analysis"
            st.rerun()


def _render_new_analysis():
    # ── Determine current step badge ──────────────────────────────────────────
    _has_result      = "last_result" in st.session_state
    _pending_gate    = st.session_state.get("hitl_pending_gate")
    _pending_run     = st.session_state.get("pending_run")

    if _has_result:
        _step_label = "Step 5 of 5 — Result Ready"
    elif _pending_gate:
        _step_label = "Step 4 of 5 — HITL Gate Review"
    elif _pending_run:
        _step_label = "Step 2 of 5 — Review Extracted Data"
    else:
        _step_label = "Step 1 of 5 — Upload / Enter Data"

    st.markdown(f"""
    <div class="ll-page-header">
        <div>
            <div class="ll-page-title">📤 New Analysis</div>
            <div class="ll-page-sub">Upload annual report PDFs or use AI Agent to fetch and analyse filings</div>
        </div>
        <div class="ll-badge">{_step_label}</div>
    </div>
    """, unsafe_allow_html=True)

    # Pre-fill sample if requested — use peek so both tabs can read it;
    # cleared by auto_run logic or after result is stored
    use_sample = st.session_state.get("run_sample", False)
    # If result already stored from auto-run, clear the sample flags
    if use_sample and "last_result" in st.session_state and not st.session_state.get("auto_run_sample"):
        st.session_state.pop("run_sample", None)
        use_sample = False

    # Which tab produced the last result — keep result rendered inside that tab
    result_tab = st.session_state.get("active_input_tab", 0)

    # Show Quick Start banner — pulse the Manual Input tab label
    if use_sample:
        st.markdown("""
        <div style='background:#1d4ed8;color:white;padding:12px 18px;border-radius:8px;
                    font-size:1rem;font-weight:600;margin-bottom:12px'>
            ⚡ Quick Start activated — click the
            <span style='background:#facc15;color:#1e3a8a;padding:2px 8px;border-radius:4px;margin:0 4px'>
                ✏️ Manual Input
            </span>
            tab below — RIL FY2025 data is pre-filled and will run automatically!
        </div>
        """, unsafe_allow_html=True)

    # Show banner when Quick Start result is ready (Streamlit always opens tab1 on rerun)
    if result_tab == 1 and "last_result" in st.session_state and not use_sample:
        st.success("✅ **Quick Start analysis complete! Click the ✏️ Manual Input tab below to see the full results dashboard.**")

    # Show persisted Quick Start run log above tabs so it's visible on tab1 after rerun
    if "qs_run_log" in st.session_state and result_tab == 1 and "last_result" in st.session_state:
        with st.expander("⚙️ Quick Start run log — RIL FY2025", expanded=False):
            for _line in st.session_state["qs_run_log"]:
                st.write(_line)

    tab1, tab2, tab3 = st.tabs(["📄 PDF Upload (AI Extract)", "✏️ Manual Input ⚡" if use_sample else "✏️ Manual Input", "🤖 Agent Mode"])

    with tab1:
        _tab_pdf_upload(False)
        if result_tab == 0 and "last_result" in st.session_state:
            _render_result(st.session_state["last_result"], key_suffix="t1")

    with tab2:
        _tab_manual_input(use_sample)
        if result_tab == 1 and "last_result" in st.session_state:
            _render_result(st.session_state["last_result"], key_suffix="t2")

    with tab3:
        _tab_agent_mode()
        if result_tab == 2 and "last_result" in st.session_state:
            _render_result(st.session_state["last_result"], key_suffix="t3")



def _tab_pdf_upload(use_sample=False):
    st.markdown('<div class="section-header">Step 1 — Upload Filing</div>',
                unsafe_allow_html=True)

    # ── Company search with suggestions (outside form for reactivity) ──────────
    pdf_search_col, pdf_year_col, pdf_type_col = st.columns([3, 1, 1])
    with pdf_search_col:
        pdf_company_search = st.text_input(
            "Company Name",
            value="Reliance Industries Ltd" if use_sample else st.session_state.get("pdf_selected_company", ""),
            placeholder="e.g. TATA, Infosys, Reliance, HDFC Bank...",
            key="pdf_company_search",
        )
    with pdf_year_col:
        year = st.number_input("Filing Year", value=2025 if use_sample else 2024,
                               min_value=2000, max_value=2030, key="pdf_year")
    with pdf_type_col:
        filing_type = st.selectbox("Filing Type", ["Annual Report", "Quarterly"], key="pdf_filing_type")

    # Company suggestions dropdown
    company = st.session_state.get("pdf_selected_company", "")
    if pdf_company_search and len(pdf_company_search) >= 2 and not use_sample:
        q = pdf_company_search.strip().lower()
        matches = [(n, t) for n, t in _NSE_COMPANIES if q in n.lower() or q in t.lower().replace(".ns", "")]
        if matches:
            match_labels = ["— select company —"] + [f"{n}  ({t.replace('.NS','')})" for n, t in matches]
            choice = st.selectbox("📋 Matching companies — select one:", match_labels, key="pdf_company_choice")
            if choice != "— select company —":
                idx = match_labels.index(choice) - 1
                selected_name = matches[idx][0]
                st.session_state["pdf_selected_company"] = selected_name
                company = selected_name
                st.success(f"✅ Selected: **{selected_name}**")
            else:
                company = pdf_company_search
        else:
            company = pdf_company_search
    elif pdf_company_search:
        company = pdf_company_search

    uploaded_files = st.file_uploader(
        "Upload Annual Report PDFs (up to 3 years for best accuracy)",
        type=["pdf"],
        accept_multiple_files=True,
        help=(
            "Upload 1–3 years of annual reports for the same company. "
            "More years = better F5 Temporal Anomaly trend detection. "
            "Most recent year first, or any order — the app auto-sorts by extracted revenue."
        )
    )
    if uploaded_files:
        st.caption(f"📎 {len(uploaded_files)} PDF(s) uploaded: {', '.join(f.name for f in uploaded_files)}")
        if len(uploaded_files) == 1:
            st.info("💡 Upload 2–3 years of annual reports for more accurate trend analysis, or enter an NSE ticker below to auto-fetch historical data.")

    # ── NSE Ticker lookup with suggestions ───────────────────────────────────
    # _NSE_COMPANIES is defined at module level above
    _ticker_map = {name.lower(): tick for name, tick in _NSE_COMPANIES}
    _all_labels = [f"{name} ({tick})" for name, tick in _NSE_COMPANIES]

    ticker_col1, ticker_col2 = st.columns([2, 3])
    with ticker_col1:
        ticker_search = st.text_input(
            "NSE Ticker / Company Name (optional)",
            value="",
            placeholder="Type company name or ticker e.g. Infosys, INFY",
            help=(
                "Start typing a company name or NSE ticker. "
                "Select from suggestions or type the full ticker (e.g. INFY.NS)."
            ),
            key="ticker_search_input"
        )

        # Filter suggestions based on input
        yf_ticker = ""
        if ticker_search.strip():
            q = ticker_search.strip().lower()
            # Check if it's a direct ticker match (has .NS suffix or all caps)
            direct = ticker_search.strip().upper()
            if not direct.endswith(".NS"):
                direct = direct + ".NS"

            # Find matching companies
            matches = [
                (name, tick) for name, tick in _NSE_COMPANIES
                if q in name.lower() or q in tick.lower()
            ]

            if matches:
                st.caption(f"🔍 {len(matches)} match(es) found:")
                selected_label = st.selectbox(
                    "Select company",
                    options=["— select —"] + [f"{n} ({t})" for n, t in matches],
                    label_visibility="collapsed",
                    key="ticker_select"
                )
                if selected_label != "— select —":
                    yf_ticker = selected_label.split("(")[-1].rstrip(")")
                    st.success(f"✅ Ticker set: **{yf_ticker}**")
                else:
                    # Allow manual entry as fallback
                    yf_ticker = direct if ticker_search.strip() else ""
            else:
                # No match in list — treat input as a manual ticker entry
                yf_ticker = direct
                # Validate by checking format
                if yf_ticker.endswith(".NS") and len(yf_ticker) > 3:
                    st.info(f"🔎 Using ticker: **{yf_ticker}** (not in suggestions list — will validate on fetch)")
                else:
                    st.warning("⚠️ No matching company found. Try the full NSE ticker (e.g. INFY.NS)")
                    yf_ticker = ""

    with ticker_col2:
        st.caption(
            "💡 **Best accuracy:** Upload 2–3 years of PDFs **or** enter a ticker. "
            "Either gives F5 (Temporal Anomaly) the multi-year trend it needs. "
            "Both together is best."
        )
        if yf_ticker:
            st.caption(f"📡 Will fetch historical data for **{yf_ticker}** from Yahoo Finance.")

    # ── NSE Annual Report Links (live fetch) ─────────────────────────────────
    if company and not use_sample:
        _ticker_bare = yf_ticker.replace(".NS", "").strip() if yf_ticker else ""

        fetch_btn_col, _ = st.columns([2, 3])
        with fetch_btn_col:
            fetch_links_clicked = st.button("📎 Fetch Annual Report Links from NSE", key="fetch_nse_links")

        if fetch_links_clicked or st.session_state.get("nse_links_fetched"):
            st.session_state["nse_links_fetched"] = True
            with st.spinner("🔍 Fetching annual report links from NSE..."):

                def _fetch_nse_annual_links(symbol: str):
                    """Hit NSE corporate filings API and return list of annual report dicts."""
                    import requests as _req
                    _HEADERS = {
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                        "Accept": "application/json, text/plain, */*",
                        "Accept-Language": "en-US,en;q=0.9",
                        "Referer": "https://www.nseindia.com/",
                        "X-Requested-With": "XMLHttpRequest",
                    }
                    sess = _req.Session()
                    # Must get session cookie first
                    sess.get("https://www.nseindia.com", headers=_HEADERS, timeout=10)
                    # Corporate filings — annual reports
                    url = (
                        f"https://www.nseindia.com/api/annual-reports"
                        f"?index=equities&symbol={symbol.upper()}&start=0&end=10"
                    )
                    r = sess.get(url, headers=_HEADERS, timeout=15)
                    r.raise_for_status()
                    return r.json()  # list of {fileName, fromDate, toDate, ...}

                def _resolve_nse_symbol(company_name: str, ticker_hint: str):
                    """Resolve company name → NSE symbol via autocomplete API."""
                    import requests as _req
                    _HEADERS = {
                        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
                        "Accept": "application/json, text/plain, */*",
                        "Referer": "https://www.nseindia.com/",
                    }
                    if ticker_hint:
                        return ticker_hint.upper()
                    sess = _req.Session()
                    sess.get("https://www.nseindia.com", headers=_HEADERS, timeout=10)
                    url = f"https://www.nseindia.com/api/search/autocomplete?q={company_name}"
                    r = sess.get(url, headers={**_HEADERS, "Referer": "https://www.nseindia.com/"}, timeout=10)
                    data = r.json()
                    syms = data.get("symbols", [])
                    if syms:
                        return syms[0]["symbol"]
                    return None

                try:
                    sym = _resolve_nse_symbol(company, _ticker_bare)
                    if not sym:
                        st.warning(f"⚠️ Could not resolve NSE symbol for **{company}**. Try entering the ticker manually above.")
                    else:
                        raw = _fetch_nse_annual_links(sym)
                        # NSE API returns either a list directly, or {"data": [...]} or {"annualReports": [...]}
                        if isinstance(raw, list):
                            filings = raw
                        elif isinstance(raw, dict):
                            filings = (
                                raw.get("data") or
                                raw.get("annualReports") or
                                raw.get("annual_reports") or
                                raw.get("filings") or
                                []
                            )
                            # Debug: show raw keys if still empty
                            if not filings:
                                st.caption(f"[DEBUG] NSE response keys: {list(raw.keys())}")
                                st.json(raw)  # show raw so we can adjust
                        else:
                            filings = []

                        if not filings:
                            st.info(f"ℹ️ No annual report filings found for **{sym}** on NSE.")
                        else:
                            st.success(f"✅ Found **{len(filings)}** annual report(s) for **{sym}** on NSE:")
                            if filings:
                                # Show field names from first record once so we can tune labels
                                _sample_keys = list(filings[0].keys())
                                st.caption(f"[DEBUG] Filing keys: {_sample_keys} | Sample: {filings[0]}")
                            for f in filings[:8]:  # show latest 8
                                fname = f.get("fileName", "") or f.get("filename", "") or f.get("file", "")
                                from_date = f.get("fromDate", "") or f.get("from_date", "")
                                to_date   = f.get("toDate", "") or f.get("to_date", "")
                                label = f.get("desc", "") or f.get("description", "") or ""
                                period = f"{from_date} → {to_date}" if from_date else ""
                                if fname:
                                    # fileName is already a full URL (nsearchives.nseindia.in/...)
                                    if fname.startswith("http"):
                                        pdf_url = fname
                                    else:
                                        pdf_url = f"https://nsearchives.nseindia.in/annual_reports/{fname}"
                                    display = label if label else fname.split("/")[-1]
                                    period_str = f"  `{period}`" if period else ""
                                    st.markdown(f"📄 [{display}]({pdf_url}){period_str}")
                            st.caption("💡 Click a link to open/download the PDF, then upload it above.")
                except Exception as e:
                    st.warning(f"⚠️ Could not fetch NSE links: {e}")
                    st.markdown(
                        f"Try manually: [NSE Annual Reports for {company}]"
                        f"(https://www.nseindia.com/companies-listing/corporate-filings-annual-reports)"
                    )

    if use_sample:
        st.info("📌 Using RIL FY2025 sample data — no PDF needed for demo.")

    if st.button("🚀 Extract & Analyse", type="primary",
                 disabled=(not uploaded_files and not use_sample)):
        n_pdfs = len(uploaded_files) if not use_sample else 0
        total_steps = n_pdfs + 2  # extract each PDF + merge + store
        with st.status(f"⚙️ Extracting financial data… (0/{total_steps} steps)", expanded=True) as status_box:
            def pdf_progress(msg, step):
                status_box.update(label=f"⚙️ {msg} ({step}/{total_steps} steps)")
                st.write(f"{'✅' if step > 0 else '🔄'} {msg}")

            if use_sample:
                st.write("📌 Loading RIL FY2025 sample data…")
                fin_data = _get_ril_sample_data()
                st.write("✅ Sample data loaded.")
            else:
                fin_data = _extract_and_merge_pdfs(uploaded_files, progress_cb=pdf_progress)
                # Inject ticker so _run_all_features can fetch yFinance history for F5
                fin_data["ticker"] = yf_ticker.strip().upper() if yf_ticker.strip() else ""
                if fin_data["ticker"]:
                    print(f"[DEBUG] PDF mode ticker set: {fin_data['ticker']}")
                    st.write(f"📡 Ticker set: **{fin_data['ticker']}** (will fetch yFinance history)")
            status_box.update(label="✅ Extraction complete!", state="complete", expanded=False)

            # Store in session for review gate
            run_id = str(uuid.uuid4())
            st.session_state["pending_run"] = {
                "run_id": run_id,
                "company": company,
                "year": year,
                "filing_type": filing_type,
                "extracted": fin_data,
                "source_file": ", ".join(f.name for f in uploaded_files) if uploaded_files else "sample_RIL_FY2025",
            }

            # Save to DB (status=pending)
            _db_create_run(run_id, company, year,
                           "annual" if "Annual" in filing_type else "quarterly",
                           st.session_state["pending_run"]["source_file"])

        st.success("✅ Extraction complete! Review the data below before scoring.")
        st.session_state["active_input_tab"] = 0
        st.rerun()

    # Human Review Gate ────────────────────────────────────────────────────────
    if "pending_run" in st.session_state:
        run = st.session_state["pending_run"]
        st.divider()
        st.markdown('<div class="section-header">Step 2 — Review Extracted Data (Human Gate)</div>',
                    unsafe_allow_html=True)
        st.caption("Verify the AI-extracted values. Edit any incorrect cells before proceeding.")

        fin = run["extracted"]

        # ── Show fin_series summary (all years extracted) ─────────────────────
        fin_series = fin.get("fin_series", [])
        if fin_series:
            st.markdown(f"**📅 Years extracted: {len(fin_series)}**")
            series_rows = []
            for i, yr in enumerate(fin_series):
                label = ["Oldest", "Prior", "Current (t)"][min(i, 2)] if len(fin_series) <= 3 else f"Year {i+1}"
                series_rows.append({
                    "Year": label,
                    "Revenue (₹ Cr)": f"{yr.get('revenue', 0):,.0f}",
                    "Net Income (₹ Cr)": f"{yr.get('net_income', 0):,.0f}",
                    "Total Assets (₹ Cr)": f"{yr.get('total_assets', 0):,.0f}",
                })
            st.dataframe(pd.DataFrame(series_rows), width="stretch", hide_index=True)
            st.divider()
        else:
            st.warning("⚠️ Only 1 year of data extracted — upload 2–3 PDFs for trend analysis (F5).")

        df = pd.DataFrame([
            {"Field": k, "Extracted Value (₹ Cr)": v}
            for k, v in fin.get("financials", {}).items()
        ])
        edited = st.data_editor(df, width="stretch", num_rows="fixed")

        reviewer_notes = st.text_area("Reviewer Notes (optional)",
                                      placeholder="Note any adjustments made...")

        col_a, col_b = st.columns(2)
        with col_a:
            if st.button("✅ Approve & Run Scoring", type="primary"):
                # Merge edits back
                approved_fin = {row["Field"]: row["Extracted Value (₹ Cr)"]
                                for _, row in edited.iterrows()}
                fin["financials"] = approved_fin

                with st.spinner("Running 6 AI models in parallel..."):
                    results = _run_all_features(fin)
                    frs = _run_frs(results)

                _db_save_scores(run["run_id"], results, frs, reviewer_notes)
                st.session_state["last_result"] = {
                    "run_id": run["run_id"],
                    "company": run["company"],
                    "year": run["year"],
                    "results": results,
                    "frs": frs,
                }
                del st.session_state["pending_run"]
                st.success("✅ Scoring complete!")
                st.session_state["active_input_tab"] = 0
                st.rerun()

        with col_b:
            if st.button("🔄 Re-extract"):
                del st.session_state["pending_run"]
                st.session_state["active_input_tab"] = 0
                st.rerun()



def _tab_manual_input(use_sample=False):
    st.caption("Enter financial data directly — all values in **₹ Crore**. Used when you have the numbers but not the PDF.")

    from models.f4_beneish import RIL_FY2025
    saved = st.session_state.get("manual_form_values", {})
    defaults = RIL_FY2025 if use_sample else saved

    # ── Auto-run for Quick Start sample ──────────────────────────────────────
    auto_run = st.session_state.get("auto_run_sample", False)
    if auto_run and use_sample:
        # Store RIL defaults in manual_form_values so form stays pre-filled after rerun
        # Store only numeric fields for the manual input form (string fields like auditor_text are not form inputs)
        st.session_state["manual_form_values"] = {k: v for k, v in RIL_FY2025.items() if isinstance(v, (int, float))}
        # Clear flags before running so rerun doesn't loop
        st.session_state.pop("auto_run_sample", None)
        st.session_state.pop("run_sample", None)
        st.info("⚡ **Quick Start** — running RIL FY2025 sample analysis automatically…")
        # Separate numeric fields from text fields (auditor_text, mda_text are strings)
        _ril_num = {k: float(v) for k, v in RIL_FY2025.items() if isinstance(v, (int, float))}
        _ril_text = {k: v for k, v in RIL_FY2025.items() if isinstance(v, str)}
        fin = {"financials": _ril_num}
        # Collect log lines so they survive st.rerun()
        _qs_log = []
        with st.status("⚙️ Running 6 AI models on RIL FY2025 sample data…", expanded=True) as _qs_status:
            from models import f4_beneish, f5_anomaly, f6_peer, f7_network, f8_auditor_nlp, f9_mda_tone
            f = fin["financials"]
            results = {}

            st.write("📊 F4 — Beneish M-Score (earnings manipulation detection)…")
            try:
                results["f4"] = f4_beneish.compute(f)
                _msg = f"✅ F4 Beneish M-Score — score: {results['f4'].normalised:.1f}"
            except Exception as e:
                results["f4"] = type("R", (), {"normalised": 50, "detail": str(e), "flags": []})()
                _msg = f"⚠️ F4 failed: {e}"
            st.write(_msg); _qs_log.append(_msg)

            st.write("📈 F5 — Temporal Anomaly Detection (time-series analysis)…")
            try:
                fin_series = _build_fin_series_from_pdf(f, "", prebuilt_series=None)
                if len(fin_series) >= 3:
                    results["f5"] = f5_anomaly.compute(fin_series)
                else:
                    rev_g = (f.get("revenue_t",1)-f.get("revenue_t1",1))/max(f.get("revenue_t1",1),1)
                    recv_g = (f.get("receivables_t",0)-f.get("receivables_t1",0))/max(f.get("receivables_t1",1),1)
                    score = min(max((recv_g-rev_g)*100+30,10),70)
                    results["f5"] = type("R",(),{"normalised":score,"detail":f"2-year data only.","flags":[],"is_anomaly":False})()
                _msg = f"✅ F5 Temporal Anomaly — score: {results['f5'].normalised:.1f}"
            except Exception as e:
                results["f5"] = type("R", (), {"normalised": 50, "detail": str(e), "flags": []})()
                _msg = f"⚠️ F5 failed: {e}"
            st.write(_msg); _qs_log.append(_msg)

            st.write("🏭 F6 — Peer Benchmarking (industry comparison)…")
            try:
                from models.f6_peer import SAMPLE_PEERS, RIL_COMPANY
                co_ratios = {
                    "gross_margin": (f.get("revenue_t",1)-f.get("cogs_t",0))/max(f.get("revenue_t",1),1),
                    "asset_turnover": f.get("revenue_t",1)/max(f.get("total_assets_t",1),1),
                    "receivables_ratio": f.get("receivables_t",0)/max(f.get("revenue_t",1),1),
                    "leverage": (f.get("long_term_debt_t",0)+f.get("current_liab_t",0))/max(f.get("total_assets_t",1),1),
                    "roa": f.get("net_income_t",0)/max(f.get("total_assets_t",1),1),
                }
                results["f6"] = f6_peer.compute(co_ratios, SAMPLE_PEERS)
                _msg = f"✅ F6 Peer Benchmarking — score: {results['f6'].normalised:.1f}"
            except Exception as e:
                results["f6"] = type("R", (), {"normalised": 50, "detail": str(e), "flags": []})()
                _msg = f"⚠️ F6 failed: {e}"
            st.write(_msg); _qs_log.append(_msg)

            st.write("🕸️ F7 — Related-Party Network Graph analysis…")
            try:
                from models.f7_network import RIL_TRANSACTIONS
                results["f7"] = f7_network.compute(
                    RIL_TRANSACTIONS,
                    revenue=f.get("revenue_t", 1),
                    related_party_text="",
                )
                _msg = f"✅ F7 Network Graph — score: {results['f7'].normalised:.1f}"
            except Exception as e:
                results["f7"] = type("R", (), {"normalised": 50, "detail": str(e), "flags": []})()
                _msg = f"⚠️ F7 failed: {e}"
            st.write(_msg); _qs_log.append(_msg)

            st.write("📝 F8 — Auditor Opinion NLP (FinBERT sentiment)…")
            try:
                results["f8"] = f8_auditor_nlp.compute(_ril_text.get("auditor_text", ""))
                _msg = f"✅ F8 Auditor NLP — score: {results['f8'].normalised:.1f}"
            except Exception as e:
                results["f8"] = type("R", (), {"normalised": 50, "detail": str(e), "flags": []})()
                _msg = f"⚠️ F8 failed: {e}"
            st.write(_msg); _qs_log.append(_msg)

            st.write("💬 F9 — MD&A Tone Analysis (GPT-4o)…")
            try:
                results["f9"] = f9_mda_tone.compute(_ril_text.get("mda_text", ""))
                _msg = f"✅ F9 MD&A Tone — score: {results['f9'].normalised:.1f}"
            except Exception as e:
                results["f9"] = type("R", (), {"normalised": 50, "detail": str(e), "flags": []})()
                _msg = f"⚠️ F9 failed: {e}"
            st.write(_msg); _qs_log.append(_msg)

            st.write("🎯 Computing Fraud Risk Score (FRS)…")
            frs = _run_frs(results)
            _msg = f"✅ FRS computed: {frs.frs:.1f}/100 — {frs.band}"
            st.write(_msg); _qs_log.append(_msg)

            run_id = str(uuid.uuid4())
            _db_create_run(run_id, "Reliance Industries Ltd", 2025, "annual", "manual_input")
            _db_save_scores(run_id, results, frs, "")
            _qs_status.update(label=f"✅ Sample analysis complete! FRS: {frs.frs:.1f}/100 — {frs.band}", state="complete", expanded=False)
        st.session_state["last_result"] = {
            "run_id": run_id, "company": "Reliance Industries Ltd", "year": 2025,
            "results": results, "frs": frs,
        }
        # Persist log so it can be shown after rerun
        st.session_state["qs_run_log"] = _qs_log
        st.session_state["active_input_tab"] = 1
        st.rerun()

    # ── Company search with suggestions (OUTSIDE form for reactivity) ─────────
    mn_search_col, mn_year_col = st.columns([3, 1])
    with mn_search_col:
        mn_company_search = st.text_input(
            "Company Name",
            value="Reliance Industries Ltd" if use_sample else st.session_state.get("manual_selected_company", ""),
            placeholder="e.g. TATA, Infosys, Reliance, HDFC Bank...",
            key="manual_company_search",
        )
    with mn_year_col:
        year = st.number_input("Filing Year", value=2025 if use_sample else 2024,
                               min_value=2000, max_value=2030, key="manual_year")

    company = st.session_state.get("manual_selected_company", "")
    if mn_company_search and len(mn_company_search) >= 2 and not use_sample:
        q = mn_company_search.strip().lower()
        matches = [(n, t) for n, t in _NSE_COMPANIES if q in n.lower() or q in t.lower().replace(".ns", "")]
        if matches:
            match_labels = ["— select company —"] + [f"{n}  ({t.replace('.NS','')})" for n, t in matches]
            choice = st.selectbox("📋 Matching companies — select one:", match_labels, key="manual_company_choice")
            if choice != "— select company —":
                idx = match_labels.index(choice) - 1
                st.session_state["manual_selected_company"] = matches[idx][0]
                company = matches[idx][0]
                st.success(f"✅ Selected: **{company}**")
            else:
                company = mn_company_search
        else:
            company = mn_company_search
    elif mn_company_search:
        company = mn_company_search

    with st.form("manual_form"):
        # ── Year is captured above outside form; show a hidden placeholder ───
        st.divider()

        st.divider()

        # ── Current Year (t) ─────────────────────────────────────────────────
        st.markdown("#### 📅 Current Year (t) — ₹ Crore")
        st.caption("From the most recent annual report's P&L, Balance Sheet and Cash Flow statement.")

        # Row 1: P&L items
        st.markdown("**Profit & Loss**")
        r1c1, r1c2, r1c3, r1c4 = st.columns(4)
        with r1c1:
            rev_t  = st.number_input("Revenue from Operations",
                                     value=float(defaults.get("revenue_t", 0)),
                                     help="Total revenue / net sales for the year", format="%.0f")
        with r1c2:
            cogs_t = st.number_input("Cost of Goods Sold (COGS)",
                                     value=float(defaults.get("cogs_t", 0)),
                                     help="Employee costs + direct expenses; or Cost of Revenue", format="%.0f")
        with r1c3:
            sga_t  = st.number_input("SG&A / Admin Expenses",
                                     value=float(defaults.get("sga_t", 0)),
                                     help="Selling, General & Administrative expenses", format="%.0f")
        with r1c4:
            ni_t   = st.number_input("Net Profit (PAT)",
                                     value=float(defaults.get("net_income_t", 0)),
                                     help="Profit after tax for the year", format="%.0f")

        st.markdown("**Balance Sheet**")
        r2c1, r2c2, r2c3, r2c4 = st.columns(4)
        with r2c1:
            ta_t   = st.number_input("Total Assets",
                                     value=float(defaults.get("total_assets_t", 0)),
                                     help="Total assets from Balance Sheet", format="%.0f")
        with r2c2:
            ca_t   = st.number_input("Current Assets",
                                     value=float(defaults.get("current_assets_t", 0)),
                                     help="Total current assets", format="%.0f")
        with r2c3:
            rec_t  = st.number_input("Trade Receivables",
                                     value=float(defaults.get("receivables_t", 0)),
                                     help="Accounts receivable / debtors", format="%.0f")
        with r2c4:
            ppe_t  = st.number_input("Property, Plant & Equipment",
                                     value=float(defaults.get("ppe_t", 0)),
                                     help="Net block / tangible fixed assets", format="%.0f")

        r3c1, r3c2, r3c3, r3c4 = st.columns(4)
        with r3c1:
            cl_t   = st.number_input("Current Liabilities",
                                     value=float(defaults.get("current_liab_t", 0)),
                                     help="Total current liabilities", format="%.0f")
        with r3c2:
            ltd_t  = st.number_input("Long-term Debt / Borrowings",
                                     value=float(defaults.get("long_term_debt_t", 0)),
                                     help="Non-current borrowings + lease liabilities", format="%.0f")
        with r3c3:
            dep_t  = st.number_input("Depreciation & Amortisation",
                                     value=float(defaults.get("depreciation_t", 0)),
                                     help="D&A charged during the year", format="%.0f")
        with r3c4:
            cfo_t  = st.number_input("Cash from Operations (CFO)",
                                     value=float(defaults.get("cfo_t", 0)),
                                     help="Net cash generated from operating activities", format="%.0f")

        st.divider()

        # ── Prior Year (t-1) ──────────────────────────────────────────────────
        st.markdown("#### 📅 Prior Year (t-1) — ₹ Crore")
        st.caption("From the previous year's annual report (or comparative column in the most recent report).")

        p1c1, p1c2, p1c3, p1c4 = st.columns(4)
        with p1c1:
            rev_t1  = st.number_input("Revenue (t-1)",
                                      value=float(defaults.get("revenue_t1", 0)), format="%.0f")
        with p1c2:
            cogs_t1 = st.number_input("COGS (t-1)",
                                      value=float(defaults.get("cogs_t1", 0)), format="%.0f")
        with p1c3:
            sga_t1  = st.number_input("SG&A (t-1)",
                                      value=float(defaults.get("sga_t1", 0)), format="%.0f")
        with p1c4:
            ni_t1   = st.number_input("Net Profit (t-1)",
                                      value=float(defaults.get("net_income_t1", 0)), format="%.0f")

        p2c1, p2c2, p2c3, p2c4 = st.columns(4)
        with p2c1:
            ta_t1   = st.number_input("Total Assets (t-1)",
                                      value=float(defaults.get("total_assets_t1", 0)), format="%.0f")
        with p2c2:
            rec_t1  = st.number_input("Trade Receivables (t-1)",
                                      value=float(defaults.get("receivables_t1", 0)), format="%.0f")
        with p2c3:
            ppe_t1  = st.number_input("PPE (t-1)",
                                      value=float(defaults.get("ppe_t1", 0)), format="%.0f")
        with p2c4:
            dep_t1  = st.number_input("Depreciation (t-1)",
                                      value=float(defaults.get("depreciation_t1", 0)), format="%.0f")

        p3c1, p3c2, _, _ = st.columns(4)
        with p3c1:
            cl_t1  = st.number_input("Current Liabilities (t-1)",
                                     value=float(defaults.get("current_liab_t1", 0)), format="%.0f")
        with p3c2:
            ltd_t1 = st.number_input("Long-term Debt (t-1)",
                                     value=float(defaults.get("long_term_debt_t1", 0)), format="%.0f")

        st.divider()
        submitted = st.form_submit_button("🚀 Run Analysis", type="primary", width="stretch")

    if submitted:
        st.session_state["manual_form_values"] = {
            "revenue_t": rev_t, "revenue_t1": rev_t1,
            "receivables_t": rec_t, "receivables_t1": rec_t1,
            "cogs_t": cogs_t, "cogs_t1": cogs_t1,
            "sga_t": sga_t, "sga_t1": sga_t1,
            "total_assets_t": ta_t, "total_assets_t1": ta_t1,
            "current_assets_t": ca_t, "ppe_t": ppe_t, "ppe_t1": ppe_t1,
            "depreciation_t": dep_t, "depreciation_t1": dep_t1,
            "net_income_t": ni_t, "net_income_t1": ni_t1,
            "cfo_t": cfo_t,
            "long_term_debt_t": ltd_t, "long_term_debt_t1": ltd_t1,
            "current_liab_t": cl_t, "current_liab_t1": cl_t1,
        }

        fin = {"financials": {
            "revenue_t": rev_t, "revenue_t1": rev_t1,
            "receivables_t": rec_t, "receivables_t1": rec_t1,
            "cogs_t": cogs_t, "cogs_t1": cogs_t1,
            "sga_t": sga_t, "sga_t1": sga_t1,
            "total_assets_t": ta_t, "total_assets_t1": ta_t1,
            "current_assets_t": ca_t, "ppe_t": ppe_t, "ppe_t1": ppe_t1,
            "depreciation_t": dep_t, "depreciation_t1": dep_t1,
            "net_income_t": ni_t, "net_income_t1": ni_t1,
            "cfo_t": cfo_t,
            "long_term_debt_t": ltd_t, "long_term_debt_t1": ltd_t1,
            "current_liab_t": cl_t, "current_liab_t1": cl_t1,
        }}

        with st.spinner("Running 6 AI models..."):
            run_id = str(uuid.uuid4())
            results = _run_all_features(fin)
            frs = _run_frs(results)
            _db_create_run(run_id, company, int(year), "annual", "manual_input")
            _db_save_scores(run_id, results, frs, "")

        st.session_state["last_result"] = {
            "run_id": run_id, "company": company, "year": year,
            "results": results, "frs": frs,
        }
        st.session_state["active_input_tab"] = 1
        st.rerun()


def _render_saved_agent_logs(suppress_key=None):
    """Always render any saved agent logs from session state (survives tab switches).
    suppress_key: skip rendering this key (it's currently running live below)."""
    log_keys = [k for k in st.session_state if k.startswith("agent_log_")]
    for log_key in sorted(log_keys):
        if log_key == suppress_key:
            continue  # skip — this run is showing live progress below
        saved_log = st.session_state.get(log_key, [])
        if saved_log:
            # Extract company/year from key name: "agent_log_TCS_2025"
            label = log_key.replace("agent_log_", "").replace("_", " ", 1)
            with st.expander(f"📋 Agent Pipeline Log — {label}", expanded=False):
                st.code("\n".join(saved_log), language=None)
                st.caption("Log from most recent agent run. Copy for debugging or records.")
                if st.button("🗑 Clear this log", key=f"clear_{log_key}"):
                    del st.session_state[log_key]
                    st.rerun()


def _tab_agent_mode():
    """🤖 Agent Mode — enter company name, pipeline does the rest."""
    st.markdown("### 🤖 AI Agent Pipeline")
    st.caption("Enter a company name or NSE/BSE symbol — the agent will search BSE/NSE/Screener.in and run the full analysis automatically.")

    # ── Smart company search (OUTSIDE form so it's reactive) ─────────────────
    search_col, year_col = st.columns([3, 1])
    with search_col:
        agent_search = st.text_input(
            "Company Name or NSE Symbol",
            placeholder="e.g. TATA, Reliance, INFY, HDFC Bank...",
            key="agent_company_search",
            help="Type company name or ticker — matching suggestions will appear below",
        )
    with year_col:
        year = st.number_input("FY Year", value=2024, min_value=2020, max_value=2026, key="agent_year")

    # Suggestion logic — same _NSE_COMPANIES list as PDF tab
    company = st.session_state.get("agent_selected_company", "")
    if agent_search and len(agent_search) >= 2:
        q = agent_search.strip().lower()
        matches = [(n, t) for n, t in _NSE_COMPANIES if q in n.lower() or q in t.lower().replace(".ns", "")]
        if matches:
            match_labels = [f"{n}  ({t.replace('.NS','')})" for n, t in matches]
            choice = st.selectbox(
                "📋 Matching companies — select one:",
                options=["— type to search —"] + match_labels,
                key="agent_company_selectbox",
            )
            if choice != "— type to search —":
                selected_name = matches[match_labels.index(choice)][0]
                st.session_state["agent_selected_company"] = selected_name
                company = selected_name
                st.success(f"✅ Selected: **{selected_name}**")
        else:
            # No match in list — ask AI to resolve
            company = agent_search
            with st.spinner("🤖 AI looking up company..."):
                ai_name, ai_ticker = _ai_resolve_ticker(agent_search)
            if ai_name and ai_ticker:
                st.success(f"🤖 AI resolved: **{ai_name}** → `{ai_ticker}`")
                company = ai_name
                # Auto-set ticker override if not already set
                if not st.session_state.get("agent_ticker_resolved"):
                    st.session_state["agent_ticker_resolved"] = ai_ticker
            else:
                st.caption("ℹ️ No suggestions — using your input directly.")
    elif agent_search:
        company = agent_search

    # ── NSE Ticker lookup with suggestions (OUTSIDE form so it's reactive) ───────
    st.caption("**NSE/BSE Ticker override** — optional. Use if yFinance auto-lookup fails.")
    ticker_search_col, ticker_result_col = st.columns([2, 3])
    with ticker_search_col:
        agent_ticker_search = st.text_input(
            "Search ticker or company name",
            placeholder="e.g. Infosys, INFY, Reliance...",
            key="agent_ticker_search",
            help="Type to search — select from suggestions to set the ticker override for yFinance.",
        )
    agent_ticker_override = st.session_state.get("agent_ticker_resolved", "")
    if agent_ticker_search and len(agent_ticker_search) >= 2:
        q = agent_ticker_search.strip().lower()
        t_matches = [(n, t) for n, t in _NSE_COMPANIES if q in n.lower() or q in t.lower().replace(".ns", "")]
        if t_matches:
            t_labels = [f"{n}  ({t.replace('.NS','')})" for n, t in t_matches]
            with ticker_result_col:
                t_choice = st.selectbox(
                    "Select to set ticker override:",
                    options=["— select —"] + t_labels,
                    key="agent_ticker_selectbox",
                )
            if t_choice != "— select —":
                selected_tick = t_matches[t_labels.index(t_choice)][1]
                st.session_state["agent_ticker_resolved"] = selected_tick
                agent_ticker_override = selected_tick
                st.success(f"✅ Ticker override set: **{selected_tick}**")
        else:
            # No match in list — ask AI to resolve ticker
            with ticker_result_col:
                with st.spinner("🤖 AI resolving ticker..."):
                    ai_name, ai_ticker = _ai_resolve_ticker(agent_ticker_search)
            if ai_name and ai_ticker:
                st.session_state["agent_ticker_resolved"] = ai_ticker
                agent_ticker_override = ai_ticker
                with ticker_result_col:
                    st.success(f"🤖 AI resolved: **{ai_name}** → `{ai_ticker}`")
            else:
                raw = agent_ticker_search.strip().upper()
                if not raw.endswith(".NS"):
                    raw = raw + ".NS"
                st.session_state["agent_ticker_resolved"] = raw
                agent_ticker_override = raw
                with ticker_result_col:
                    st.caption(f"ℹ️ Not found — will try `{raw}` directly.")

    with st.form("agent_form"):
        st.info("💡 The agent will search **Screener.in**, **BSE India**, and **NSE India** for financial filings, then run all F4–F9 models automatically.")
        if agent_ticker_override:
            st.success(f"🎯 Ticker override active: **{agent_ticker_override}** — yFinance will use this directly.")
        submitted = st.form_submit_button("🚀 Run Agent Pipeline", type="primary", width="stretch")

    if submitted and company:
        # ── Clear ALL stale state from any previous run ────────────────────────
        st.session_state.pop("last_result", None)
        st.session_state.pop("hitl_pending_gate", None)
        st.session_state.pop("hitl_rejected", None)
        st.session_state.pop("hitl_approved_state", None)
        st.session_state.pop("_hitl_complete_state", None)
        # Remove old logs for this company/year so they don't prepend to new run
        log_key = f"agent_log_{company}_{year}"
        st.session_state.pop(log_key, None)
        # Store which company is currently running so we can suppress old logs
        st.session_state["_agent_running"] = log_key

    # ── Always show saved logs (survives tab switches and reruns) ─────────────
    # But suppress the log for a run that just started (it's shown live below)
    _render_saved_agent_logs(suppress_key=st.session_state.get("_agent_running"))

    # ── Stage 2: Analyst approves/rejects pending HITL gate ──────────────────
    pending_gate = st.session_state.get("hitl_pending_gate")
    if pending_gate and not submitted:
        company  = pending_gate["company"]
        year     = pending_gate["year"]
        gate     = pending_gate["gate"]
        state_s1 = pending_gate["state_s1"]
        log_key  = f"agent_log_{company}_{year}"

        st.markdown("---")
        st.markdown(f"#### 🔵 HITL Gate {gate['gate_num']}: {gate['name']} — Analyst Review Required")

        # Show what triggered this gate
        frs   = state_s1.frs_result.frs if state_s1.frs_result else 0
        band  = state_s1.frs_result.band if state_s1.frs_result else "Unknown"
        fscore = state_s1.frs_result.feature_scores if state_s1.frs_result else {}

        col_info, col_score = st.columns([2, 1])
        with col_info:
            st.warning(f"⚠️ **{gate['description']}**")
            st.caption("The pipeline has paused. Review the scores below before approving.")
        with col_score:
            band_color = {"Low": "🟢", "Medium": "🟡", "High": "🟠", "Critical": "🔴"}.get(band, "⚪")
            st.metric("FRS Score", f"{frs:.1f}", delta=f"{band_color} {band}")

        # Show individual model scores
        if fscore:
            st.markdown("**Model Scores (F4–F9):**")
            score_cols = st.columns(6)
            model_names = {
                "F4": "Beneish", "F5": "Anomaly", "F6": "Peer",
                "F7": "Network", "F8": "Auditor", "F9": "MD&A"
            }
            for i, (fid, sc) in enumerate(sorted(fscore.items())):
                with score_cols[i]:
                    color = "🔴" if sc > 70 else "🟠" if sc > 55 else "🟢"
                    st.metric(f"{color} {model_names.get(fid, fid)}", f"{sc:.1f}")

        # Analyst note
        analyst_note = st.text_area(
            "Analyst note (optional):",
            placeholder="Reason for approval or rejection...",
            key="hitl_analyst_note",
            height=80,
        )

        col_a, col_r = st.columns(2)
        with col_a:
            if st.button("✅ Approve — Continue to Report", type="primary", key="hitl_approve"):
                # Record approval and proceed to Stage 2
                state_s1.gate_approvals[gate["id"]] = True
                existing_log = st.session_state.get(log_key, [])
                existing_log.append(f"✅ Gate {gate['id']} approved by analyst. Note: {analyst_note or 'None'}")
                st.session_state[log_key] = existing_log
                st.session_state["hitl_approved_state"] = state_s1
                st.session_state.pop("hitl_pending_gate", None)
                st.rerun()
        with col_r:
            if st.button("❌ Reject — Stop Pipeline", key="hitl_reject"):
                state_s1.gate_approvals[gate["id"]] = False
                existing_log = st.session_state.get(log_key, [])
                existing_log.append(f"⛔ Gate {gate['id']} REJECTED by analyst. Note: {analyst_note or 'None'}")
                st.session_state[log_key] = existing_log
                st.session_state.pop("hitl_pending_gate", None)
                st.session_state.pop("hitl_approved_state", None)
                st.session_state["hitl_rejected"] = {
                    "company": company, "year": year, "gate": gate["id"], "frs": frs
                }
                st.rerun()

    # ── Show rejection notice ─────────────────────────────────────────────────
    rejected_info = st.session_state.get("hitl_rejected")
    if rejected_info and not submitted:
        st.error(
            f"⛔ Analysis for **{rejected_info['company']} FY{rejected_info['year']}** "
            f"was stopped at Gate {rejected_info['gate']} by the analyst. "
            f"FRS was {rejected_info['frs']:.1f}. No report generated."
        )

    # ── Stage 2: Post-approval — run Explain + Report ────────────────────────
    approved_state = st.session_state.pop("hitl_approved_state", None)
    if approved_state and not submitted:
        company = approved_state.company
        year    = approved_state.year
        log_key = f"agent_log_{company}_{year}"

        st.markdown("---")
        st.markdown("#### ⚙️ Resuming Pipeline — Generating Report...")
        status_box2 = st.empty()
        log_lines2  = list(st.session_state.get(log_key, []))

        def update_status2(msg):
            log_lines2.append(msg)
            status_box2.markdown("\n\n".join(log_lines2[-20:]))
            st.session_state[log_key] = list(log_lines2)

        with st.spinner("Running ExplainerAgent + ReportAgent..."):
            try:
                from agents.explainer import run_explainer
                frs_score   = approved_state.frs_result.frs
                band        = approved_state.frs_result.band
                feature_scores = approved_state.frs_result.feature_scores
                update_status2("🤖 **ExplainerAgent** — computing SHAP values and generating narrative...")
                approved_state.explanation = run_explainer(
                    company=company, year=year,
                    frs_score=frs_score, band=band,
                    feature_scores=feature_scores,
                    status_callback=update_status2,
                )
                update_status2("✅ **ExplainerAgent** complete")
                # G5 auto-approve
                approved_state.gate_approvals["G5"] = True
                update_status2("✅ Gate G5 auto-approved")
                update_status2("🤖 **ReportAgent** — assembling final report...")
                approved_state.report_ready = True
                update_status2(f"✅ **Pipeline complete** — {company} FY{year} analysis ready")
            except Exception as e:
                st.error(f"Stage 2 error: {e}")
                return

        status_box2.empty()
        st.session_state.pop("_agent_running", None)
        # Store result for dashboard rendering below
        st.session_state["_hitl_complete_state"] = approved_state
        st.session_state["active_input_tab"] = 2
        st.rerun()

    if submitted and company:
        st.markdown("---")
        st.markdown("#### ⚙️ Agent Pipeline Progress")

        # Live status container — step-by-step progress
        log_key = f"agent_log_{company}_{year}"
        log_lines = []
        step_counter = [0]
        # Pipeline has ~10 major steps: data fetch + 6 models + FRS + explainer + gate
        TOTAL_AGENT_STEPS = 10

        with st.status(f"⚙️ Agent pipeline starting… (0/{TOTAL_AGENT_STEPS} steps)", expanded=True) as agent_status:
            status_box = st.empty()  # kept for gate handler backward compat

            def update_status(msg):
                log_lines.append(msg)
                st.session_state[log_key] = list(log_lines)
                # Count major steps by emoji markers
                if any(msg.startswith(m) for m in ("✅", "📊", "🔍", "📄", "🤖", "⚠️", "🧠", "📈")):
                    step_counter[0] = min(step_counter[0] + 1, TOTAL_AGENT_STEPS)
                agent_status.update(
                    label=f"⚙️ {msg[:80]} ({step_counter[0]}/{TOTAL_AGENT_STEPS} steps)"
                )
                st.write(msg)

            # ── Run pipeline (Stage 1: Extract + Score; G1/G5 auto, G2/G3/G4 pause) ─
            try:
                from agents.pipeline import run_pipeline
                _hitl_gate_triggered = {}

                def _stage1_gate_callback(gate):
                    """Auto-approve G1/G5; pause pipeline at G2/G3/G4."""
                    gid = gate["id"]
                    if gid in ("G1", "G5"):
                        update_status(f"✅ Gate {gid} auto-approved")
                        return True
                    # G2/G3/G4 — store gate + partial state, signal pipeline to stop
                    _hitl_gate_triggered["gate"] = gate
                    return False   # returning False stops the pipeline here

                from models.frs_engine import EscalationConfig
                _esc = EscalationConfig(
                    rule_a_enabled=st.session_state.get("esc_rule_a_enabled", False),
                    rule_a_boundary=float(st.session_state.get("esc_rule_a_boundary", 55.0)),
                    rule_b_enabled=st.session_state.get("esc_rule_b_enabled", True),
                    rule_b_frs_min=float(st.session_state.get("esc_rule_b_frs_min", 50.0)),
                    rule_b_count=int(st.session_state.get("esc_rule_b_count", 2)),
                    rule_b_high_threshold=float(st.session_state.get("esc_rule_b_high_threshold", 65.0)),
                )
                state = run_pipeline(
                    company=company,
                    year=int(year),
                    status_callback=update_status,
                    gate_callback=_stage1_gate_callback,
                    data_source=st.session_state.get("data_source", "Auto"),
                    ticker_override=st.session_state.get("agent_ticker_resolved", ""),
                    escalation_config=_esc,
                )
            except Exception as e:
                st.error(f"Pipeline error: {e}")
                agent_status.update(label="❌ Pipeline error", state="error")
                return

            agent_status.update(label=f"✅ Pipeline complete ({TOTAL_AGENT_STEPS}/{TOTAL_AGENT_STEPS} steps)", state="complete", expanded=False)

        status_box.empty()

        # ── If a G2/G3/G4 gate fired, pause and ask analyst ──────────────────
        if _hitl_gate_triggered.get("gate"):
            gate = _hitl_gate_triggered["gate"]
            update_status(f"⏸️ Pipeline paused at Gate {gate['id']}: {gate['name']} — awaiting analyst approval")
            # Save run to DB NOW (status=pending) so it appears in Review Queue
            # regardless of whether analyst approves or rejects
            _hitl_run_id = str(uuid.uuid4())
            _db_create_run(_hitl_run_id, company, int(year), "annual", "agent_pipeline_hitl")
            if state.frs_result:
                _db_save_scores(_hitl_run_id, state.feature_results, state.frs_result,
                                f"[HITL gate {gate['id']} fired — awaiting analyst review]")
                _db_set_pending(_hitl_run_id)  # _db_save_scores sets complete; reset to pending for queue
            st.session_state["hitl_pending_gate"] = {
                "company": company, "year": year,
                "gate": gate, "state_s1": state,
                "run_id": _hitl_run_id,
            }
            st.session_state.pop("hitl_rejected", None)
            st.session_state.pop("_agent_running", None)
            st.session_state["active_input_tab"] = 2
            st.rerun()

        # No HITL gate fired — pipeline ran fully, continue to dashboard
        st.session_state.pop("_agent_running", None)

        # ── Show HITL Gates (summary) ─────────────────────────────────────────
        if state.gates:
            st.markdown("#### 🔵 Human-in-the-Loop Review Gates")
            for gate in state.gates:
                gid = gate["id"]
                approved = state.gate_approvals.get(gid, True)
                status_icon = "✅" if approved else "❌"
                with st.expander(f"{status_icon} Gate {gate['gate_num']}: {gate['name']}", expanded=False):
                    st.write(gate["description"])

        # ── Handle errors ──────────────────────────────────────────────────────
        if state.extraction_error:
            st.error(f"❌ {state.extraction_error}")
            st.info("💡 Try using **Manual Input** tab to enter financial data directly.")
            return

        if not state.frs_result:
            st.error("Analysis could not be completed. Check the progress log above.")
            return

        # ── Show SHAP explanation ──────────────────────────────────────────────
        if state.explanation:
            st.markdown("#### 🧠 AI Explanation (ExplainerAgent)")
            shap = state.explanation.get("shap_values", {})
            if shap:
                import plotly.graph_objects as go
                fnames = state.explanation.get("feature_names", {})
                _algo_short = {
                    "F4": "Beneish M-Score · 8-ratio earnings manipulation model",
                    "F5": "Temporal Anomaly · z-score time-series deviation",
                    "F6": "Peer Benchmarking · industry percentile ranking",
                    "F7": "Network Graph · related-party centrality analysis",
                    "F8": "Auditor NLP · FinBERT sentiment classification",
                    "F9": "MD&A Tone · GPT-4o language analysis",
                }
                _weights = {"F4": "30%", "F5": "20%", "F6": "15%", "F7": "10%", "F8": "15%", "F9": "10%"}
                fig_shap = go.Figure(go.Bar(
                    x=[shap.get(f, 0) for f in sorted(shap)],
                    y=[f"{fnames.get(f, f)} ({_weights.get(f,'')})" for f in sorted(shap)],
                    orientation="h",
                    marker_color=["#EF4444" if shap.get(f, 0) > 0 else "#22C55E"
                                  for f in sorted(shap)],
                    customdata=[_algo_short.get(f, f) for f in sorted(shap)],
                    hovertemplate="<b>%{y}</b><br>Contribution: %{x:+.2f}<br>%{customdata}<extra></extra>",
                ))
                fig_shap.update_layout(
                    title="SHAP Feature Contributions (red=increases risk, green=reduces risk)",
                    height=300, margin=dict(l=10, r=10, t=40, b=10),
                )
                st.plotly_chart(fig_shap, width="stretch", key="shap_chart")

            narrative = state.explanation.get("narrative", "")
            if narrative:
                st.markdown("**AI Narrative:**")
                st.info(narrative)

        # ── Store result and render dashboard ─────────────────────────────────
        run_id = str(uuid.uuid4())
        _db_create_run(run_id, company, int(year), "annual", "agent_pipeline")
        _db_save_scores(run_id, state.feature_results, state.frs_result,
                        state.explanation.get("narrative", "") if state.explanation else "")
        # Keep status as "pending" so run appears in Review Queue for analyst sign-off.
        # _db_save_scores sets it to "complete"; reset it back to pending here.
        _db_set_pending(run_id)

        # Clear QA chat history from previous company before storing new result
        old_result = st.session_state.get("last_result")
        if old_result and old_result.get("run_id"):
            st.session_state.pop(f"qa_history_{old_result['run_id']}", None)

        st.session_state["last_result"] = {
            "run_id": run_id,
            "company": company,
            "year": year,
            "results": state.feature_results,
            "frs": state.frs_result,
            "explanation": state.explanation,
            "data_source": state.data_source,
        }
        st.session_state["active_input_tab"] = 2  # stay on Agent Mode tab
        st.rerun()

    # ── Render dashboard after HITL Stage 2 completes ────────────────────────
    hitl_state = st.session_state.pop("_hitl_complete_state", None)
    if hitl_state and hitl_state.frs_result:
        company = hitl_state.company
        year    = hitl_state.year
        state   = hitl_state

        # Show gate summary
        st.markdown("#### 🔵 Human-in-the-Loop Review Gates")
        for gate in state.gates:
            gid = gate["id"]
            approved = state.gate_approvals.get(gid, True)
            status_icon = "✅" if approved else "❌"
            label = "Analyst Approved" if approved else "Analyst Rejected"
            with st.expander(f"{status_icon} Gate {gate['gate_num']}: {gate['name']} — {label}", expanded=False):
                st.write(gate["description"])

        # Save to DB and render dashboard
        # Reuse the run_id created when the HITL gate fired (if available)
        run_id = st.session_state.get("hitl_pending_gate", {}).get("run_id") or str(uuid.uuid4())
        if not st.session_state.get("hitl_pending_gate", {}).get("run_id"):
            _db_create_run(run_id, company, int(year), "annual", "agent_pipeline_hitl")
        _db_save_scores(run_id, state.feature_results, state.frs_result,
                        state.explanation.get("narrative", "") if state.explanation else "")
        # Keep as pending — analyst must approve from Review Queue
        _db_set_pending(run_id)
        old_result = st.session_state.get("last_result")
        if old_result and old_result.get("run_id"):
            st.session_state.pop(f"qa_history_{old_result['run_id']}", None)
        st.session_state["last_result"] = {
            "run_id": run_id, "company": company, "year": year,
            "results": state.feature_results, "frs": state.frs_result,
            "explanation": state.explanation, "data_source": state.data_source,
        }
        st.rerun()

    elif submitted and not company:
        st.warning("Please enter a company name or NSE symbol.")


def _render_result(data, key_suffix=""):
    """Render the full FRS result dashboard."""
    frs    = data["frs"]
    res    = data["results"]
    co     = data["company"]
    yr     = data["year"]
    _key   = f"{data.get('run_id','')}_{key_suffix}"

    st.divider()
    st.markdown(f"## 📊 Analysis Result — {co} FY{yr}")

    # ── FRS Gauge ─────────────────────────────────────────────────────────────
    col_gauge, col_band, col_summary = st.columns([1, 1, 2])
    with col_gauge:
        fig = go.Figure(go.Indicator(
            mode="gauge+number",
            value=frs.frs,
            domain={"x": [0, 1], "y": [0, 1]},
            title={"text": "Fraud Risk Score"},
            gauge={
                "axis": {"range": [0, 100]},
                "bar":  {"color": frs.band_color},
                "steps": [
                    {"range": [0,  25], "color": "#D4EDDA"},
                    {"range": [25, 50], "color": "#FFF3CD"},
                    {"range": [50, 75], "color": "#FFE0B2"},
                    {"range": [75,100], "color": "#FFCDD2"},
                ],
                "threshold": {"line": {"color": "red", "width": 3},
                              "thickness": 0.75, "value": 60},
            }
        ))
        fig.update_layout(height=250, margin=dict(t=30, b=0, l=10, r=10))
        st.plotly_chart(fig, width="stretch", key=f"gauge_{_key}")

    with col_band:
        st.markdown(f"<div style='text-align:center;font-size:3rem'>{frs.band_emoji}</div>",
                    unsafe_allow_html=True)
        st.markdown(f"<div style='text-align:center;font-size:1.5rem;font-weight:800;"
                    f"color:{frs.band_color}'>{frs.band}</div>", unsafe_allow_html=True)
        st.markdown(f"<div style='text-align:center;font-size:0.9rem;color:#666'>"
                    f"{frs.band_description}</div>", unsafe_allow_html=True)

    with col_summary:
        st.markdown("**AI Summary**")
        for _para in frs.summary.split("\n\n"):
            _para = _para.strip()
            if _para:
                st.info(_para)

    st.divider()

    # ── Feature breakdown ─────────────────────────────────────────────────────
    st.markdown("### Feature Score Breakdown")
    feat_names = {
        "F4": "Beneish M-Score", "F5": "Temporal Anomaly",
        "F6": "Peer Benchmarking", "F7": "Network Graph",
        "F8": "Auditor NLP", "F9": "MD&A Tone",
    }
    # Algorithm descriptions — short for hover tooltips, long for expanders
    feat_algorithms_short = {
        "F4": "Beneish M-Score · 8-ratio earnings manipulation model",
        "F5": "Time-series anomaly · z-score deviation vs 3–5yr trend",
        "F6": "Peer benchmarking · percentile vs industry median ratios",
        "F7": "Network graph · related-party centrality (NetworkX)",
        "F8": "Auditor NLP · FinBERT sentiment classification",
        "F9": "MD&A Tone · GPT-4o language hedging analysis",
    }
    feat_algorithms = {
        "F4": "Beneish M-Score (8-ratio model) — detects earnings manipulation via DSRI, GMI, AQI, SGI, DEPI, SGAI, LVGI, TATA ratios. Score > −1.78 flags likely manipulation.",
        "F5": "Statistical time-series anomaly — compares current financials against 3–5 year historical trend using z-score and growth rate deviation.",
        "F6": "Peer benchmarking — compares key ratios (margin, leverage, receivables) against industry median using percentile ranking across peer group.",
        "F7": "Network graph analysis (NetworkX) — maps related-party relationships, flags circular transactions and high-centrality nodes indicating fraud risk.",
        "F8": "NLP sentiment analysis (FinBERT / keyword fallback) — classifies auditor opinion as positive/neutral/negative, flags adverse opinion indicators.",
        "F9": "MD&A tone analysis (GPT-4o) — evaluates management language for hedging, uncertainty, and inconsistency with reported financials.",
    }
    feat_weights = {"F4": "30%", "F5": "20%", "F6": "15%", "F7": "10%", "F8": "15%", "F9": "10%"}

    cols = st.columns(6)
    for i, (fid, fname) in enumerate(feat_names.items()):
        sc = frs.feature_scores.get(fid, 50)
        risk_color = "#E74C3C" if sc > 70 else "#F39C12" if sc > 45 else "#2ECC71"
        risk_label = "High Risk" if sc > 70 else "Medium Risk" if sc > 45 else "Low Risk"
        with cols[i]:
            st.metric(
                label=f"{fid}: {fname}",
                value=f"{sc:.1f}",
                help=f"**Weight in FRS: {feat_weights[fid]}**\n\n{feat_algorithms[fid]}\n\n"
                     f"Score: {sc:.1f}/100 → {risk_label}\n(0 = Low Risk, 100 = High Risk)"
            )
            st.markdown(
                f"<div style='text-align:center;font-size:0.7rem;color:{risk_color};font-weight:600'>"
                f"{risk_label} · {feat_weights[fid]}</div>",
                unsafe_allow_html=True
            )

    # Bar chart with rich hover callout
    fig2 = go.Figure(go.Bar(
        x=list(feat_names.keys()),
        y=[frs.feature_scores.get(f, 50) for f in feat_names],
        text=[f"{frs.feature_scores.get(f,50):.1f}" for f in feat_names],
        textposition="outside",
        textfont=dict(size=14, color="black"),
        marker_color=[
            "#E74C3C" if frs.feature_scores.get(f,50) > 70
            else "#F39C12" if frs.feature_scores.get(f,50) > 45
            else "#2ECC71" for f in feat_names
        ],
        customdata=[[
            feat_names[f],
            feat_weights[f],
            frs.feature_scores.get(f, 50),
            ("🔴 High Risk" if frs.feature_scores.get(f,50) > 70
             else "🟡 Medium Risk" if frs.feature_scores.get(f,50) > 45
             else "🟢 Low Risk"),
            feat_algorithms[f],
        ] for f in feat_names],
        hovertemplate=(
            "<span style='font-size:15px'><b>%{customdata[0]}</b></span><br>"
            "<span style='font-size:13px'>Score: <b>%{y:.1f} / 100</b> &nbsp;|&nbsp; Weight: <b>%{customdata[1]}</b></span><br>"
            "<span style='font-size:13px'>%{customdata[3]}</span><br><br>"
            "<span style='font-size:12px;color:#555'>%{customdata[4]}</span>"
            "<extra></extra>"
        ),
        hoverlabel=dict(
            bgcolor="white",
            bordercolor="#3b82f6",
            font=dict(size=13, color="black"),
            align="left",
        ),
    ))
    fig2.update_layout(
        title="Feature Scores (0 = Low Risk, 100 = High Risk) — hover bars for details",
        yaxis=dict(range=[0, 115]),
        height=320, margin=dict(t=40, b=20),
        shapes=[dict(type="line", x0=-0.5, x1=5.5, y0=60, y1=60,
                     line=dict(color="red", dash="dash", width=2))]
    )
    st.plotly_chart(fig2, width="stretch", key=f"bars_{_key}")

    # ── Detail expanders per feature ──────────────────────────────────────────
    st.markdown("### Feature Details")
    # Agent pipeline stores keys as uppercase ("F4"), manual path as lowercase ("f4")
    # Normalise to uppercase for a single lookup path
    _res_upper = {k.upper(): v for k, v in res.items()} if res else {}
    feature_data = {
        "F4": _res_upper.get("F4"), "F5": _res_upper.get("F5"),
        "F6": _res_upper.get("F6"), "F7": _res_upper.get("F7"),
        "F8": _res_upper.get("F8"), "F9": _res_upper.get("F9"),
    }
    for fid, fname in feat_names.items():
        r = feature_data.get(fid)
        sc = frs.feature_scores.get(fid, 50)
        risk_icon = "🔴" if sc > 70 else "🟡" if sc > 45 else "🟢"
        with st.expander(f"{risk_icon} {fid} — {fname}  |  Score: {sc:.1f}/100  |  Weight: {feat_weights[fid]}"):
            # Algorithm label
            st.markdown(
                f"<div style='background:#f0f4ff;border-left:3px solid #3b82f6;padding:8px 12px;"
                f"border-radius:4px;font-size:0.82rem;color:#1e40af;margin-bottom:8px'>"
                f"ℹ️ {feat_algorithms[fid]}</div>",
                unsafe_allow_html=True
            )
            if r:
                st.caption(r.detail if hasattr(r, "detail") else str(r))
                if hasattr(r, "flags") and r.flags:
                    for flag in r.flags:
                        st.markdown(f'<div class="flag-warning">{flag}</div>',
                                    unsafe_allow_html=True)
            else:
                st.caption("No detail available for this feature.")

    # ── Executive Q&A Agent ───────────────────────────────────────────────────
    st.divider()
    st.markdown("### 🧠 Ask the AI Analyst")
    st.caption("Ask Claude any question about this analysis — powered by Anthropic Claude Sonnet")

    run_id = data.get("run_id", "default")
    chat_key = f"qa_history_{run_id}"
    if chat_key not in st.session_state:
        st.session_state[chat_key] = []

    # ── Dynamic suggested questions based on actual analysis ─────────────────
    _feat_names = {
        "F4": "Beneish M-Score", "F5": "Temporal Anomaly",
        "F6": "Peer Benchmarking", "F7": "Related-Party Network",
        "F8": "Auditor NLP", "F9": "MD&A Tone",
    }
    _fscores = frs.feature_scores if hasattr(frs, "feature_scores") else {}
    _band    = frs.band if hasattr(frs, "band") else "Moderate"
    _frs_val = frs.frs  if hasattr(frs, "frs")  else 50.0

    # Sort features high→low; fall back to fixed order if no scores
    _sorted_feats = sorted(_fscores.items(), key=lambda x: x[1], reverse=True) if _fscores else []
    _top_fid   = _sorted_feats[0][0]  if _sorted_feats else "F4"
    _top_score = _sorted_feats[0][1]  if _sorted_feats else 50
    _low_fid   = _sorted_feats[-1][0] if _sorted_feats else "F9"
    _low_score = _sorted_feats[-1][1] if _sorted_feats else 50
    _n_elevated = sum(1 for _, s in _sorted_feats if s > 60)
    _n_low      = sum(1 for _, s in _sorted_feats if s < 35)
    _top_name  = _feat_names.get(_top_fid, _top_fid)
    _low_name  = _feat_names.get(_low_fid, _low_fid)

    suggestions = []

    # Q1 — always about the top-scoring (worst) model, with actual number
    suggestions.append(
        f"{_top_name} is the highest risk factor at {_top_score:.0f}/100 for {co} — what does that mean?"
    )

    # Q2 — varies by band
    if _band == "Critical":
        suggestions.append(f"FRS is {_frs_val:.0f}/100 (Critical) — what immediate actions should the audit committee take for {co}?")
    elif _band == "High":
        suggestions.append(f"FRS is {_frs_val:.0f}/100 (High Risk) for {co} — what should analysts investigate first?")
    elif _band == "Moderate":
        suggestions.append(f"FRS is {_frs_val:.0f}/100 (Moderate) for {co} — which specific sub-scores are driving this?")
    else:
        suggestions.append(f"FRS is {_frs_val:.0f}/100 (Low Risk) for {co} — are there any early warning signs to watch?")

    # Q3 — Beneish-specific if notable, else peer comparison
    _f4 = _fscores.get("F4", 50)
    if _f4 > 65:
        suggestions.append(f"Beneish M-Score of {_f4:.0f}/100 suggests earnings manipulation risk — which of the 8 Beneish ratios are flagging?")
    elif _f4 < 35:
        suggestions.append(f"Beneish M-Score is low at {_f4:.0f}/100 for {co} — does this rule out earnings manipulation entirely?")
    else:
        suggestions.append(f"How does {co}'s financial profile compare to its NSE sector peers on leverage and profitability?")

    # Q4 — multi-model elevation OR lowest-scoring model
    if _n_elevated >= 3:
        suggestions.append(f"{_n_elevated} of 6 models are elevated for {co} — does this indicate a systemic issue or data quality problem?")
    elif _n_low >= 2:
        suggestions.append(f"{_low_name} scored low at {_low_score:.0f}/100 — what does a low score on this model tell us?")
    else:
        _f8 = _fscores.get("F8", 50)
        suggestions.append(f"Auditor NLP score is {_f8:.0f}/100 — were there any qualifications or emphasis-of-matter paragraphs in the audit report?")

    # Q5 — forward-looking / action
    if _band in ("High", "Critical"):
        suggestions.append(f"What regulatory or compliance implications does a {_band} risk rating carry for {co} under SEBI guidelines?")
    else:
        suggestions.append(f"What financial data for {co} FY{yr} had the biggest impact on the final FRS score?")

    st.markdown("**Suggested questions:**")
    scols = st.columns(len(suggestions))
    for i, suggestion in enumerate(suggestions):
        with scols[i]:
            if st.button(suggestion, key=f"sugg_{_key}_{i}"):
                st.session_state[f"qa_input_{_key}"] = suggestion

    # Chat history display
    for turn in st.session_state[chat_key]:
        with st.chat_message(turn["role"]):
            st.markdown(turn["content"])

    # Input
    user_q = st.chat_input(
        "Ask anything about this analysis...",
        key=f"qa_chat_{_key}",
    )
    # Also check if a suggestion was clicked
    if not user_q and f"qa_input_{_key}" in st.session_state:
        user_q = st.session_state.pop(f"qa_input_{_key}")

    if user_q:
        # Show user message
        with st.chat_message("user"):
            st.markdown(user_q)
        st.session_state[chat_key].append({"role": "user", "content": user_q})

        # Get Claude response
        with st.chat_message("assistant"):
            with st.spinner("Claude is analyzing..."):
                from agents.qa_agent import ask_claude, build_context
                context = build_context(data)
                response = ask_claude(
                    question=user_q,
                    context=context,
                    chat_history=st.session_state[chat_key][:-1],
                )
            st.markdown(response)
        st.session_state[chat_key].append({"role": "assistant", "content": response})

    # ── Export ────────────────────────────────────────────────────────────────
    st.divider()
    # Pre-generate PDF so download_button works in a single click
    if f"pdf_cache_{co}_{yr}" not in st.session_state:
        st.session_state[f"pdf_cache_{co}_{yr}"] = _generate_pdf_report(data)
    pdf_bytes = st.session_state[f"pdf_cache_{co}_{yr}"]
    st.download_button(
        "📥 Download PDF Report",
        data=pdf_bytes,
        file_name=f"LedgerLens_{co.replace(' ','_')}_{yr}.pdf",
        mime="application/pdf",
        key=f"dl_pdf_{_key}",
    )


def _render_review_queue():
    st.title("📋 Review Queue")

    # ── If a run is open for review, show it inline ───────────────────────────
    active_id = st.session_state.get("review_run_id")
    if active_id:
        db = SessionLocal()
        run = db.query(AnalysisRun).filter(AnalysisRun.run_id == active_id).first()
        frs_row = db.query(FRSResult).filter(FRSResult.run_id == active_id).first()
        feat_rows = db.query(FeatureScore).filter(FeatureScore.run_id == active_id).all()
        db.close()

        if run:
            st.markdown(f"### 🔍 Reviewing: {run.company_name} FY{run.filing_year}")
            col1, col2, col3 = st.columns(3)
            col1.metric("FRS", f"{frs_row.frs:.1f}" if frs_row else "—")
            col2.metric("Band", frs_row.band if frs_row else "—")
            col3.metric("Source", run.source_file or "—")

            if feat_rows:
                st.markdown("**Feature Scores**")
                feat_data = {f.feature_id: float(f.normalised or 0) for f in feat_rows}
                st.bar_chart(feat_data)
            elif not frs_row:
                st.warning("⚠️ No scoring data saved for this run — PDF was extracted but scoring was not completed.")
                st.caption("This happens when a session ends before clicking 'Approve & Run Scoring' in the PDF upload tab.")
                if st.button("🔄 Go to PDF Upload tab to re-score", key="rq_rescore"):
                    st.session_state.pop("review_run_id", None)
                    st.session_state["page"] = "New Analysis"
                    st.query_params["page"] = "New Analysis"
                    st.rerun()

            if frs_row and frs_row.summary:
                st.markdown("**AI Summary**")
                for para in frs_row.summary.split("\n\n"):
                    if para.strip():
                        st.info(para.strip())

            # Detect if this run is a HITL-paused run still awaiting pipeline resumption
            _is_hitl_paused = (
                run.source_file == "agent_pipeline_hitl"
                and frs_row
                and frs_row.summary
                and "[HITL gate" in (frs_row.summary or "")
            )

            col_approve, col_reject, col_back = st.columns([1, 1, 2])
            if _is_hitl_paused:
                st.warning(
                    f"⚠️ **Pipeline paused at a HITL gate** — this run is not yet complete. "
                    f"To resume, go to **New Analysis → AI Agent tab**, re-run {run.company_name} FY{run.filing_year}, "
                    f"and click **'✅ Approve — Continue to Report'** when the gate fires."
                )
                col_approve.button("✅ Approve & Mark Complete", key="rq_approve", disabled=True)
            elif col_approve.button("✅ Approve & Mark Complete", key="rq_approve"):
                db2 = SessionLocal()
                r = db2.query(AnalysisRun).filter(AnalysisRun.run_id == active_id).first()
                if r:
                    r.status = "reviewed"
                    db2.commit()
                db2.close()
                st.session_state.pop("review_run_id", None)
                st.session_state["rq_message"] = ("success", f"✅ {run.company_name} FY{run.filing_year} approved.")
                st.rerun()
            if col_reject.button("❌ Reject", key="rq_reject"):
                db2 = SessionLocal()
                r = db2.query(AnalysisRun).filter(AnalysisRun.run_id == active_id).first()
                if r:
                    r.status = "rejected"
                    db2.commit()
                db2.close()
                st.session_state.pop("review_run_id", None)
                st.session_state["rq_message"] = ("warning", f"❌ {run.company_name} FY{run.filing_year} rejected.")
                st.rerun()
            if col_back.button("← Back to Queue", key="rq_back"):
                st.session_state.pop("review_run_id", None)
                st.rerun()
            return
        else:
            # run_id not found in DB — clear and show error
            st.session_state.pop("review_run_id", None)
            st.error(f"Run `{active_id[:8]}…` not found in database.")

    # ── Queue list ────────────────────────────────────────────────────────────
    # Show flash message from approve/reject action
    msg = st.session_state.pop("rq_message", None)
    if msg:
        if msg[0] == "success":
            st.success(msg[1])
        else:
            st.warning(msg[1])

    st.caption("Runs awaiting analyst review.")
    db = SessionLocal()
    all_runs = db.query(AnalysisRun).order_by(AnalysisRun.created_at.desc()).all()
    db.close()

    pending_runs  = [r for r in all_runs if r.status == "pending"]
    reviewed_runs = [r for r in all_runs if r.status in ("reviewed", "rejected", "complete")]

    if not pending_runs:
        st.info("No pending reviews.")
    else:
        for run in pending_runs:
            with st.expander(f"🟡 {run.company_name} FY{run.filing_year} — {run.created_at:%d %b %Y}"):
                st.write(f"Run ID: `{run.run_id}`")
                st.write(f"Source: {run.source_file or '—'}")
                if st.button("Open Review", key=f"rev_{run.run_id}"):
                    st.session_state["review_run_id"] = run.run_id
                    st.rerun()

    if reviewed_runs:
        with st.expander(f"📁 Reviewed / Completed ({len(reviewed_runs)})", expanded=False):
            for run in reviewed_runs:
                icon = "✅" if run.status in ("reviewed", "complete") else "❌"
                st.write(f"{icon} **{run.company_name}** FY{run.filing_year} — {run.status} — {run.created_at:%d %b %Y}")


def _render_history():
    st.title("📊 Run History")
    db = SessionLocal()
    runs = db.query(AnalysisRun).order_by(AnalysisRun.created_at.desc()).limit(50).all()
    frss = {f.run_id: f for f in db.query(FRSResult).all()}
    db.close()

    if not runs:
        st.info("No analyses yet. Start a new analysis!")
        return

    rows = []
    for r in runs:
        f = frss.get(r.run_id)
        rows.append({
            "Company": r.company_name, "Year": r.filing_year,
            "Status": r.status,
            "FRS": f"{f.frs:.1f}" if f else "—",
            "Band": f.band if f else "—",
            "Date": r.created_at.strftime("%d %b %Y %H:%M"),
            "Run ID": r.run_id[:8] + "...",
        })
    st.dataframe(pd.DataFrame(rows), width="stretch")


def _render_settings():
    st.title("⚙️ Settings")
    st.markdown("### API Keys")
    st.caption("Keys are stored as environment variables, never in the database.")

    oai  = st.text_input("OpenAI API Key", type="password",
                          placeholder="sk-...",
                          value=os.getenv("OPENAI_API_KEY", ""))
    anth = st.text_input("Anthropic API Key", type="password",
                          placeholder="sk-ant-...",
                          value=os.getenv("ANTHROPIC_API_KEY", ""))

    if st.button("Save to .env"):
        _env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".env")
        _env_path = os.path.normpath(_env_path)
        with open(_env_path, "w") as f:
            f.write(f"OPENAI_API_KEY={oai}\nANTHROPIC_API_KEY={anth}\n"
                    f"DATABASE_URL={os.getenv('DATABASE_URL','sqlite:///./ledgerlens.db')}\n")
        st.success(f"Saved to {_env_path} — restart the app to apply.")

    st.divider()
    st.markdown("### Feature Weights")
    st.caption("Adjust how each feature contributes to the Fraud Risk Score.")
    from models.frs_engine import DEFAULT_WEIGHTS
    for fid, w in DEFAULT_WEIGHTS.items():
        st.slider(f"{fid} weight", 0.0, 0.5, value=w, step=0.05, key=f"w_{fid}")

    st.divider()
    st.markdown("### 🔺 FRS Band Escalation Rules")
    st.caption(
        "Rules that can escalate a Medium/Low band to High Risk when specific conditions are met. "
        "Either rule firing independently triggers escalation."
    )

    with st.expander("Rule A — FRS Boundary Override", expanded=True):
        st.caption(
            "If FRS >= threshold, treat as **High Risk** regardless of weighted average. "
            "Useful when you want a hard floor for escalation."
        )
        rule_a_enabled = st.toggle(
            "Enable Rule A", value=st.session_state.get("esc_rule_a_enabled", False),
            key="esc_rule_a_enabled"
        )
        rule_a_boundary = st.slider(
            "FRS boundary (escalate Medium → High if FRS >=)",
            min_value=40.0, max_value=70.0,
            value=float(st.session_state.get("esc_rule_a_boundary", 55.0)),
            step=0.5, key="esc_rule_a_boundary",
            disabled=not rule_a_enabled,
        )

    with st.expander("Rule B — Multi-High Sub-score Escalation", expanded=True):
        st.caption(
            "If FRS >= minimum AND N or more sub-scores are High Risk (>= threshold), "
            "escalate to High Risk. Catches cases where high-weight clean scores mask dangerous outliers."
        )
        rule_b_enabled = st.toggle(
            "Enable Rule B", value=st.session_state.get("esc_rule_b_enabled", True),
            key="esc_rule_b_enabled"
        )
        col1, col2, col3 = st.columns(3)
        with col1:
            rule_b_frs_min = st.number_input(
                "Min FRS to consider",
                min_value=0.0, max_value=70.0,
                value=float(st.session_state.get("esc_rule_b_frs_min", 50.0)),
                step=1.0, key="esc_rule_b_frs_min",
                disabled=not rule_b_enabled,
            )
        with col2:
            rule_b_count = st.number_input(
                "Min High sub-scores",
                min_value=1, max_value=6,
                value=int(st.session_state.get("esc_rule_b_count", 2)),
                step=1, key="esc_rule_b_count",
                disabled=not rule_b_enabled,
            )
        with col3:
            rule_b_high_threshold = st.number_input(
                "Sub-score High threshold",
                min_value=50.0, max_value=90.0,
                value=float(st.session_state.get("esc_rule_b_high_threshold", 65.0)),
                step=1.0, key="esc_rule_b_high_threshold",
                disabled=not rule_b_enabled,
            )

    st.info(
        "⚡ Changes take effect on the next analysis run. "
        "Escalated results will show the triggering rule in the AI Summary."
    )


# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def _get_ril_sample_data():
    from models.f4_beneish import RIL_FY2025
    from models.f8_auditor_nlp import SAMPLE_CLEAN
    from models.f9_mda_tone import SAMPLE_MDA
    from models.f7_network import RIL_TRANSACTIONS
    return {
        "financials": RIL_FY2025,
        "auditor_text": SAMPLE_CLEAN,
        "mda_text": SAMPLE_MDA,
        "transactions": RIL_TRANSACTIONS,
        "revenue": RIL_FY2025["revenue_t"],
    }


def _extract_and_merge_pdfs(uploaded_files: list, progress_cb=None) -> dict:
    """
    Extract financials from 1–3 annual report PDFs and merge into a single fin_data dict.
    The most recent year becomes _t, the prior year becomes _t1.
    A third year (t-2) is stored in fin_data["fin_series"] for F5 trend analysis.
    PDFs are sorted by extracted revenue (descending = most recent first).
    progress_cb(msg, step) — called after each major step if provided.
    """
    def _progress(msg, step):
        if progress_cb:
            progress_cb(msg, step)

    if not uploaded_files:
        return {}
    if len(uploaded_files) == 1:
        _progress(f"📄 Scanning PDF: {uploaded_files[0].name}", 0)
        result = _extract_from_pdf(uploaded_files[0])
        _progress(f"✅ Extracted: {uploaded_files[0].name}", 1)
        return result

    n = len(uploaded_files)
    print(f"[DEBUG MERGE] Extracting {n} PDFs…")
    _progress(f"📄 Extracting {n} PDFs in parallel…", 0)

    # Pre-read all uploaded file bytes BEFORE threading (Streamlit UploadedFile is not thread-safe)
    pdf_items = []
    for uf in uploaded_files:
        pdf_items.append({"name": uf.name, "bytes": uf.read()})

    def _extract_one(item):
        import io as _io
        # Wrap bytes back into a file-like object for _extract_from_pdf
        class _FakePDF:
            def __init__(self, name, data):
                self.name = name
                self._data = data
            def read(self):
                return self._data
        print(f"[DEBUG MERGE] Processing: {item['name']}")
        d = _extract_from_pdf(_FakePDF(item["name"], item["bytes"]))
        d["_source_name"] = item["name"]
        return d

    from concurrent.futures import ThreadPoolExecutor, as_completed
    extracted = [None] * n
    with ThreadPoolExecutor(max_workers=n) as pool:
        future_to_idx = {pool.submit(_extract_one, pdf_items[i]): i for i in range(n)}
        done = 0
        for future in as_completed(future_to_idx):
            idx = future_to_idx[future]
            extracted[idx] = future.result()
            done += 1
            _progress(f"✅ Extracted PDF {done}/{n}", done)

    # Sort by revenue descending — highest revenue = most recent year (usually)
    extracted.sort(key=lambda d: d.get("financials", {}).get("revenue_t", 0), reverse=True)
    print(f"[DEBUG MERGE] Sorted order: {[d['_source_name'] for d in extracted]}")

    # Most recent PDF → base fin_data
    base = extracted[0]
    f_base = base.get("financials", {})

    if len(extracted) >= 2:
        f_prev = extracted[1].get("financials", {})
        # Overwrite _t1 fields with the actual prior-year PDF data (more accurate than same-PDF t1)
        for key in ["revenue", "receivables", "cogs", "total_assets", "ppe",
                    "depreciation", "net_income", "long_term_debt", "current_liab", "sga"]:
            pdf_val = f_prev.get(f"{key}_t", 0)
            if pdf_val:
                f_base[f"{key}_t1"] = pdf_val
                print(f"[DEBUG MERGE] {key}_t1 updated from PDF2: {pdf_val}")

    # Build a fin_series for F5 from all available PDFs
    fin_series = []
    for d in reversed(extracted):   # oldest first
        f = d.get("financials", {})
        if f.get("revenue_t", 0) > 0:
            fin_series.append({
                "revenue":        f.get("revenue_t", 0),
                "revenue_prev":   f.get("revenue_t1", 0),
                "cogs":           f.get("cogs_t", 0),
                "net_income":     f.get("net_income_t", 0),
                "total_assets":   f.get("total_assets_t", 0),
                "equity":         max(f.get("total_assets_t", 1) - f.get("long_term_debt_t", 0) - f.get("current_liab_t", 0), 1),
                "total_debt":     f.get("long_term_debt_t", 0),
                "current_assets": f.get("current_assets_t", 0),
                "current_liab":   f.get("current_liab_t", 0),
                "receivables":    f.get("receivables_t", 0),
            })

    print(f"[DEBUG MERGE] fin_series from PDFs: {len(fin_series)} years")
    base["financials"] = f_base
    base["fin_series"] = fin_series   # passed to _build_fin_series_from_pdf
    # Use auditor/mda from most recent PDF (already in base)
    _progress(f"✅ Merged {len(extracted)} PDFs → {len(fin_series)} years of data ready", n + 1)
    return base


def _extract_from_pdf(uploaded_file) -> dict:
    """Use pdfplumber to extract text from financial statement pages, then parse."""
    import pdfplumber, io, re
    raw_bytes = uploaded_file.read()

    # ---- Pass 1: scan ALL pages to locate financial statement sections ----
    # Match only when the keyword appears as a PAGE HEADING (first ~80 chars of page text),
    # so we pick the actual standalone statement page and not audit report references.
    fin_keywords = {
        # Match anywhere in first line — many reports prefix "Standalone" or "Consolidated"
        "pl":  re.compile(r"(statement of profit|profit and loss|profit & loss)", re.I),
        "bs":  re.compile(r"balance sheet", re.I),
        "cf":  re.compile(r"(statement of cash flows?|cash flow statement)", re.I),
    }
    # Auditor report: heading detection (first line of page)
    auditor_kw = re.compile(
        r"(independent auditor|auditor.s report|report on the audit|report of the statutory auditor)", re.I
    )
    # MD&A: management discussion or directors' report as heading
    mda_kw = re.compile(
        r"(management.s discussion|management discussion|directors. report|board.s report|"
        r"management report|discussion and analysis)", re.I
    )

    section_pages = {"pl": [], "bs": [], "cf": [], "auditor": [], "mda": []}

    # ---- Pass 1: fast heading scan using pypdfium2 (5-10x faster than pdfplumber) ----
    # pypdfium2 uses a compiled C library — much faster on Cloud's slow CPU.
    # We only need the first line of each page to detect section headings.
    print("[DEBUG PDF] Scanning pages to locate financial statements, auditor report, and MD&A…")
    try:
        import pypdfium2 as pdfium
        doc = pdfium.PdfDocument(io.BytesIO(raw_bytes))
        total_pages = len(doc)
        print(f"[DEBUG PDF] Total pages: {total_pages} (using pypdfium2 fast scan)")
        scan_limit = min(total_pages, 400)
        print(f"[DEBUG PDF] Scanning up to {scan_limit} pages (stop-early when all sections found)")
        for i in range(scan_limit):
            page = doc.get_page(i)
            textpage = page.get_textpage()
            # get_text_range() with no args extracts all text; handle both API styles
            try:
                page_text = textpage.get_text_range() or ""
            except TypeError:
                page_text = textpage.get_text_range(0, -1) or ""
            first_line = page_text.split("\n")[0].strip()
            page.close()
            # Skip continuation pages (contd.)
            if re.search(r"\(contd\.?\)", first_line, re.I):
                continue
            for key, pat in fin_keywords.items():
                if pat.search(first_line):
                    section_pages[key].append(i)
            if auditor_kw.search(first_line):
                section_pages["auditor"].append(i)
            if mda_kw.search(first_line):
                section_pages["mda"].append(i)
            # Stop early once all 5 sections found
            if all(section_pages[k] for k in ["pl", "bs", "cf", "auditor", "mda"]):
                print(f"[DEBUG PDF] All sections found at page {i} — stopping scan early (pypdfium2)")
                break
        doc.close()
    except Exception as pdfium_err:
        # Fallback to pdfplumber if pypdfium2 unavailable
        print(f"[DEBUG PDF] pypdfium2 error ({pdfium_err.__class__.__name__}: {pdfium_err}), falling back to pdfplumber")
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            total_pages = len(pdf.pages)
            print(f"[DEBUG PDF] Total pages: {total_pages} (pdfplumber fallback)")
            scan_limit = min(total_pages, 400)
            for i in range(scan_limit):
                page = pdf.pages[i]
                # Crop to top 20% — heading is always here, faster than full page extract
                top_strip = page.crop((0, 0, page.width, page.height * 0.20))
                first_line = (top_strip.extract_text() or "").split("\n")[0].strip()
                if re.search(r"\(contd\.?\)", first_line, re.I):
                    continue
                for key, pat in fin_keywords.items():
                    if pat.search(first_line):
                        section_pages[key].append(i)
                if auditor_kw.search(first_line):
                    section_pages["auditor"].append(i)
                if mda_kw.search(first_line):
                    section_pages["mda"].append(i)
                if all(section_pages[k] for k in ["pl", "bs", "cf", "auditor", "mda"]):
                    print(f"[DEBUG PDF] All sections found at page {i} — stopping scan early (pdfplumber crop)")
                    break

    print(f"[DEBUG PDF] P&L pages (0-idx): {section_pages['pl']}")
    print(f"[DEBUG PDF] Balance Sheet pages: {section_pages['bs']}")
    print(f"[DEBUG PDF] Cash Flow pages: {section_pages['cf']}")
    print(f"[DEBUG PDF] Auditor report pages: {section_pages['auditor']}")
    print(f"[DEBUG PDF] MD&A pages: {section_pages['mda']}")

    # ---- Pass 2: extract text from found sections ----
    # Use only the FIRST occurrence of each statement (not notes/supplementary pages)
    # and read 2 consecutive pages (the statement often spans 2 pages).
    def extract_first_section(page_indices, num_pages=2):
        """Extract num_pages starting at the first detected page index."""
        if not page_indices:
            return ""
        start = page_indices[0]
        text = ""
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            for idx in range(start, min(start + num_pages, len(pdf.pages))):
                text += (pdf.pages[idx].extract_text() or "") + "\n"
        return text

    pl_text = extract_first_section(section_pages["pl"], num_pages=2)
    bs_text = extract_first_section(section_pages["bs"], num_pages=2)
    cf_text = extract_first_section(section_pages["cf"], num_pages=2)
    # Auditor report: extract up to 4 pages (Indian auditor reports are 3-5 pages)
    auditor_text = extract_first_section(section_pages["auditor"], num_pages=4)
    # MD&A / Directors' Report: extract up to 6 pages
    mda_text = extract_first_section(section_pages["mda"], num_pages=6)
    print(f"[DEBUG PDF] Auditor text chars: {len(auditor_text)}, MD&A text chars: {len(mda_text)}")

    # Fallback: if sections not found, read pages 180-250 (typical location for 300+ page reports)
    if not pl_text and not bs_text:
        print("[DEBUG PDF] Financial statement pages not found by keyword scan, trying pages 180-250")
        with pdfplumber.open(io.BytesIO(raw_bytes)) as pdf:
            for i in range(min(179, len(pdf.pages)-1), min(250, len(pdf.pages))):
                page_text = pdf.pages[i].extract_text() or ""
                if fin_keywords["pl"].search(page_text[:300]):
                    pl_text += page_text + "\n"
                elif fin_keywords["bs"].search(page_text[:300]):
                    bs_text += page_text + "\n"
                elif fin_keywords["cf"].search(page_text[:300]):
                    cf_text += page_text + "\n"

    full_fin_text = pl_text + "\n" + bs_text + "\n" + cf_text
    print(f"[DEBUG PDF] Extracted P&L chars: {len(pl_text)}, BS chars: {len(bs_text)}, CF chars: {len(cf_text)}")

    # ---- Try GPT-4o structured extraction first ----
    openai_key = os.getenv("OPENAI_API_KEY", "")
    if openai_key and openai_key.startswith("sk-"):
        result = _gpt_extract(full_fin_text[:12000])
        # Inject auditor + MD&A text extracted from PDF so F8/F9 get real input
        result["auditor_text"] = auditor_text[:8000]
        result["mda_text"] = mda_text[:8000]
        print(f"[DEBUG PDF] GPT path: auditor_text={len(auditor_text)} chars, mda_text={len(mda_text)} chars")
        return result

    # ---- Regex-based fallback parser ----
    fin = _regex_parse_financials(pl_text, bs_text, cf_text)
    print(f"[DEBUG PDF] Regex-parsed financials: {fin}")

    print(f"[DEBUG PDF] auditor_text preview: {auditor_text[:200]!r}")
    print(f"[DEBUG PDF] mda_text preview: {mda_text[:200]!r}")

    return {
        "financials": fin,
        "raw_text": full_fin_text[:5000],
        "auditor_text": auditor_text[:8000],   # F8 uses up to ~8k chars
        "mda_text": mda_text[:8000],           # F9 uses up to ~8k chars
        "transactions": [],
        "revenue": fin.get("revenue_t", 0),
    }


def _regex_parse_financials(pl_text: str, bs_text: str, cf_text: str) -> dict:
    """
    Regex heuristic parser for Indian annual reports (₹ crore, IndAS format).
    Handles both 'current  prior' and 'prior  current' column orderings.
    """
    import re

    def find_two_nums(text, patterns):
        """Search text for first pattern that matches; return (current, prior) tuple."""
        for pat in patterns:
            m = re.search(pat, text, re.I | re.M)
            if m:
                try:
                    a = float(m.group(1).replace(",", ""))
                    b = float(m.group(2).replace(",", ""))
                    return a, b
                except Exception:
                    pass
        return 0.0, 0.0

    def find_one_num(text, patterns):
        """Return first number matched."""
        for pat in patterns:
            m = re.search(pat, text, re.I | re.M)
            if m:
                try:
                    return float(m.group(1).replace(",", ""))
                except Exception:
                    pass
        return 0.0

    # Value pattern: Indian number notation (1,36,592) — at least 3 chars to avoid note refs
    N_VAL = r"([\d,]{3,}(?:\.\d+)?)"
    # Note column pattern: skip optional note references like "2.18" or "2.1, 2.2.2, and 2.3"
    # KEY: note refs always contain a dot (e.g. 2.18, 2.2.2). Values are plain integers.
    # So we only skip tokens that CONTAIN a dot, leaving plain integers for N_VAL to capture.
    NOTE = r"(?:\s+(?:\d+\.\d+[\d.]*(?:[,\s]+(?:and\s+)?\d+\.\d+[\d.]*)*))?"

    # ---- P&L ----
    rev_t, rev_t1 = find_two_nums(pl_text, [
        rf"Revenue from operations{NOTE}\s+{N_VAL}\s+{N_VAL}",
        rf"Revenue from Operations{NOTE}\s+{N_VAL}\s+{N_VAL}",
        rf"Net revenue{NOTE}\s+{N_VAL}\s+{N_VAL}",
    ])

    dep_t, dep_t1 = find_two_nums(pl_text, [
        rf"Depreciation and [Aa]mortization{NOTE}\s+{N_VAL}\s+{N_VAL}",
        rf"Depreciation and amortisation{NOTE}\s+{N_VAL}\s+{N_VAL}",
        rf"Depreciation{NOTE}\s+{N_VAL}\s+{N_VAL}",
    ])

    ni_t, ni_t1 = find_two_nums(pl_text, [
        rf"Profit for the year{NOTE}\s+{N_VAL}\s+{N_VAL}",
        rf"Net profit for the year{NOTE}\s+{N_VAL}\s+{N_VAL}",
        rf"Profit \(loss\) for the year{NOTE}\s+{N_VAL}\s+{N_VAL}",
    ])

    # SG&A — IT companies typically don't split out; use consultancy+communication as proxy
    sga_t, sga_t1 = find_two_nums(pl_text, [
        rf"Selling.*?general.*?admin{NOTE}\s+{N_VAL}\s+{N_VAL}",
        rf"SG&A{NOTE}\s+{N_VAL}\s+{N_VAL}",
        rf"Consultancy and professional charges{NOTE}\s+{N_VAL}\s+{N_VAL}",   # proxy
    ])

    # COGS — often not separately disclosed for IT; use employee costs as proxy
    cogs_t, cogs_t1 = find_two_nums(pl_text, [
        rf"Cost of goods sold{NOTE}\s+{N_VAL}\s+{N_VAL}",
        rf"Cost of sales{NOTE}\s+{N_VAL}\s+{N_VAL}",
        rf"Employee benefit expenses{NOTE}\s+{N_VAL}\s+{N_VAL}",   # proxy for IT firms
    ])

    # ---- Balance Sheet ----
    ppe_t, ppe_t1 = find_two_nums(bs_text, [
        rf"Property,? plant and equipment{NOTE}\s+{N_VAL}\s+{N_VAL}",
        rf"Property, Plant and Equipment{NOTE}\s+{N_VAL}\s+{N_VAL}",
        rf"Tangible assets{NOTE}\s+{N_VAL}\s+{N_VAL}",
    ])

    tot_assets_t, tot_assets_t1 = find_two_nums(bs_text, [
        rf"Total assets{NOTE}\s+{N_VAL}\s+{N_VAL}",
        rf"TOTAL ASSETS{NOTE}\s+{N_VAL}\s+{N_VAL}",
    ])

    curr_assets_t, _ = find_two_nums(bs_text, [
        rf"Total current assets{NOTE}\s+{N_VAL}\s+{N_VAL}",
        rf"Current assets.*?Total{NOTE}\s+{N_VAL}\s+{N_VAL}",
    ])

    recv_t, recv_t1 = find_two_nums(bs_text, [
        rf"Trade receivables{NOTE}\s+{N_VAL}\s+{N_VAL}",
        rf"Sundry debtors{NOTE}\s+{N_VAL}\s+{N_VAL}",
    ])

    curr_liab_t, curr_liab_t1 = find_two_nums(bs_text, [
        rf"Total current liabilities{NOTE}\s+{N_VAL}\s+{N_VAL}",
        rf"Current liabilities.*?Total{NOTE}\s+{N_VAL}\s+{N_VAL}",
    ])

    # Long-term debt = non-current lease liabilities (Infosys has no traditional LT debt)
    lt_debt_t, lt_debt_t1 = find_two_nums(bs_text, [
        rf"Long[- ]term borrowings{NOTE}\s+{N_VAL}\s+{N_VAL}",
        rf"Non.current.*?borrowings{NOTE}\s+{N_VAL}\s+{N_VAL}",
        rf"Lease liabilities{NOTE}\s+{N_VAL}\s+{N_VAL}",   # fallback for IT firms (non-current matches first)
    ])

    # ---- Cash Flow ----
    cfo_t = find_one_num(cf_text, [
        rf"Net cash generated by operating activities{NOTE}\s+{N_VAL}",
        rf"Net cash (?:provided by|from) operating activities{NOTE}\s+{N_VAL}",
        rf"Cash generated from operations{NOTE}\s+{N_VAL}",
    ])

    result = {
        "revenue_t":         rev_t,
        "revenue_t1":        rev_t1,
        "receivables_t":     recv_t,
        "receivables_t1":    recv_t1,
        "cogs_t":            cogs_t,
        "cogs_t1":           cogs_t1,
        "total_assets_t":    tot_assets_t,
        "total_assets_t1":   tot_assets_t1,
        "current_assets_t":  curr_assets_t,
        "ppe_t":             ppe_t,
        "ppe_t1":            ppe_t1,
        "depreciation_t":    dep_t,
        "depreciation_t1":   dep_t1,
        "net_income_t":      ni_t,
        "net_income_t1":     ni_t1,
        "cfo_t":             cfo_t,
        "long_term_debt_t":  lt_debt_t,
        "long_term_debt_t1": lt_debt_t1,
        "current_liab_t":    curr_liab_t,
        "current_liab_t1":   curr_liab_t1,
        "sga_t":             sga_t,
        "sga_t1":            sga_t1,
    }
    return result


def _gpt_extract(text: str) -> dict:
    from openai import OpenAI
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    prompt = """Extract financial figures from this annual report text. Return JSON:
{
  "revenue_t": <current year revenue in crore>,
  "revenue_t1": <prior year>,
  "receivables_t": <current>, "receivables_t1": <prior>,
  "cogs_t": <current>, "cogs_t1": <prior>,
  "total_assets_t": <current>, "total_assets_t1": <prior>,
  "current_assets_t": <current>, "ppe_t": <current>, "ppe_t1": <prior>,
  "depreciation_t": <current>, "depreciation_t1": <prior>,
  "net_income_t": <current>, "cfo_t": <current cash from operations>,
  "long_term_debt_t": <current>, "long_term_debt_t1": <prior>,
  "current_liab_t": <current>, "current_liab_t1": <prior>,
  "sga_t": <current selling+admin expenses>, "sga_t1": <prior>
}
If a value is not found, use 0. All values in ₹ crore. Only return JSON."""
    resp = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt + "\n\n" + text[:8000]}],
        response_format={"type": "json_object"},
        max_tokens=600
    )
    fin = json.loads(resp.choices[0].message.content)
    return {"financials": fin, "auditor_text": "", "mda_text": "",
            "transactions": [], "revenue": fin.get("revenue_t", 0)}


def _build_fin_series_from_pdf(f: dict, ticker: str = "", prebuilt_series: list = None) -> list:
    """
    Build a multi-year time series for F5 from PDF financials + yFinance history.
    PDF gives us t (current) and t1 (prior year).
    yFinance fills in t2, t3, t4 for trend context.
    Returns list of dicts oldest-first, as expected by f5_anomaly.compute().
    """
    # If multiple PDFs were uploaded, use their pre-built series directly
    if prebuilt_series and len(prebuilt_series) >= 2:
        print(f"[DEBUG F5] Using prebuilt series from {len(prebuilt_series)} PDFs")
        series = prebuilt_series
    else:
        # Build from single PDF (t and t1 only)
        series = _build_two_year_series(f)

    # Extend with yFinance if ticker provided and series still < 3 years
    if ticker and len(series) < 3:
        series = _extend_series_with_yfinance(series, ticker)
    elif ticker:
        # Even if we have 3 years from PDFs, still try to add more from yFinance
        series = _extend_series_with_yfinance(series, ticker)

    return series


def _build_two_year_series(f: dict) -> list:
    """Build a 2-year series from a single PDF's _t and _t1 fields."""
    yr_t = {
        "revenue":       f.get("revenue_t", 0),
        "revenue_prev":  f.get("revenue_t1", 0),
        "cogs":          f.get("cogs_t", 0),
        "net_income":    f.get("net_income_t", 0),
        "total_assets":  f.get("total_assets_t", 0),
        "equity":        max(f.get("total_assets_t", 1) - f.get("long_term_debt_t", 0) - f.get("current_liab_t", 0), 1),
        "total_debt":    f.get("long_term_debt_t", 0),
        "current_assets": f.get("current_assets_t", 0),
        "current_liab":  f.get("current_liab_t", 0),
        "receivables":   f.get("receivables_t", 0),
    }
    yr_t1 = {
        "revenue":       f.get("revenue_t1", 0),
        "revenue_prev":  f.get("revenue_t1", 0),  # t2 not available from PDF
        "cogs":          f.get("cogs_t1", 0),
        "net_income":    f.get("net_income_t1", f.get("net_income_t", 0)),
        "total_assets":  f.get("total_assets_t1", 0),
        "equity":        max(f.get("total_assets_t1", 1) - f.get("long_term_debt_t1", 0) - f.get("current_liab_t1", 0), 1),
        "total_debt":    f.get("long_term_debt_t1", 0),
        "current_assets": f.get("current_assets_t", 0),  # t1 not always available
        "current_liab":  f.get("current_liab_t1", 0),
        "receivables":   f.get("receivables_t1", 0),
    }

    return [yr_t1, yr_t]  # 2 years from PDF


def _extend_series_with_yfinance(series: list, ticker: str) -> list:
    """
    Prepend older historical years from yFinance to an existing series.
    series is oldest-first; we prepend years older than series[0].
    Skips years whose revenue is close to ones already in the series.
    """
    existing_revs = {round(y["revenue"], -2) for y in series}  # rounded to nearest 100 Cr
    try:
        import yfinance as yf
        stock = yf.Ticker(ticker)
        inc = stock.financials        # columns are year-end dates, latest first
        bal = stock.balance_sheet
        if inc is None or inc.empty or bal is None or bal.empty:
            print(f"[DEBUG F5] yFinance returned empty data for {ticker}")
            return series

        added = 0
        for col_idx in range(0, min(5, inc.shape[1])):
            try:
                rev = float(inc.loc["Total Revenue", inc.columns[col_idx]]) / 1e7
                # Skip if this year is already in the series (from PDF)
                if round(rev, -2) in existing_revs:
                    print(f"[DEBUG F5] yFinance col {col_idx} rev={rev:.0f} already in series, skipping")
                    continue
                rev_p = float(inc.loc["Total Revenue", inc.columns[min(col_idx+1, inc.shape[1]-1)]]) / 1e7
                ni    = float(inc.loc["Net Income", inc.columns[col_idx]]) / 1e7
                cogs_row = "Cost Of Revenue" if "Cost Of Revenue" in inc.index else "Total Expenses"
                cogs  = float(inc.loc[cogs_row, inc.columns[col_idx]]) / 1e7 if cogs_row in inc.index else rev * 0.6
                ta    = float(bal.loc["Total Assets", bal.columns[col_idx]]) / 1e7
                cl    = float(bal.loc["Current Liabilities", bal.columns[col_idx]]) / 1e7 if "Current Liabilities" in bal.index else ta * 0.2
                ca    = float(bal.loc["Current Assets",      bal.columns[col_idx]]) / 1e7 if "Current Assets"      in bal.index else ta * 0.3
                rec   = float(bal.loc["Accounts Receivable", bal.columns[col_idx]]) / 1e7 if "Accounts Receivable" in bal.index else rev * 0.2
                td    = float(bal.loc["Long Term Debt",      bal.columns[col_idx]]) / 1e7 if "Long Term Debt"      in bal.index else 0
                eq    = max(ta - td - cl, 1)
                yr_hist = {"revenue": rev, "revenue_prev": rev_p, "cogs": cogs,
                           "net_income": ni, "total_assets": ta, "equity": eq,
                           "total_debt": td, "current_assets": ca,
                           "current_liab": cl, "receivables": rec}
                series.insert(0, yr_hist)   # prepend (oldest first)
                existing_revs.add(round(rev, -2))
                added += 1
                print(f"[DEBUG F5] Added yFinance year col_idx={col_idx}: rev={rev:.0f} Cr")
            except Exception as ye:
                print(f"[DEBUG F5] yFinance col {col_idx} error: {ye}")

        print(f"[DEBUG F5] yFinance added {added} years → total series: {len(series)} years")
    except Exception as e:
        print(f"[DEBUG F5] yFinance historical fetch failed: {e}")
    return series


def _run_all_features(fin_data: dict) -> dict:
    from models import f4_beneish, f5_anomaly, f6_peer, f7_network, f8_auditor_nlp, f9_mda_tone
    from models.f6_peer import SAMPLE_PEERS, RIL_COMPANY

    f = fin_data.get("financials", {})
    results = {}

    try:
        results["f4"] = f4_beneish.compute(f)
    except Exception as e:
        results["f4"] = type("R", (), {"normalised": 50, "detail": str(e), "flags": []})()

    try:
        # Build real time series: multi-PDF series OR single PDF + yFinance history
        ticker = fin_data.get("ticker", "")
        prebuilt = fin_data.get("fin_series", None)
        fin_series = _build_fin_series_from_pdf(f, ticker, prebuilt_series=prebuilt)
        print(f"[DEBUG F5] fin_series years={len(fin_series)}, ticker={ticker!r}, prebuilt={len(prebuilt) if prebuilt else 0}")
        if len(fin_series) >= 3:
            results["f5"] = f5_anomaly.compute(fin_series)
        else:
            # Only 2 years — not enough for IsolationForest; compute ratio-based score instead
            rev_growth = (f.get("revenue_t", 1) - f.get("revenue_t1", 1)) / max(f.get("revenue_t1", 1), 1)
            asset_growth = (f.get("total_assets_t", 1) - f.get("total_assets_t1", 1)) / max(f.get("total_assets_t1", 1), 1)
            recv_growth = (f.get("receivables_t", 0) - f.get("receivables_t1", 0)) / max(f.get("receivables_t1", 1), 1)
            # Red flag: receivables growing much faster than revenue
            recv_vs_rev = recv_growth - rev_growth
            score = min(max(recv_vs_rev * 100 + 30, 10), 70)
            print(f"[DEBUG F5] 2-year fallback: rev_growth={rev_growth:.2%} recv_growth={recv_growth:.2%} score={score:.1f}")
            results["f5"] = type("R", (), {
                "normalised": score,
                "detail": f"2-year data only. Rev growth {rev_growth:.1%}, Recv growth {recv_growth:.1%}.",
                "flags": ["⚠ Limited to 2 years — upload older PDFs or use Agent mode for full trend analysis"],
                "is_anomaly": recv_vs_rev > 0.05,
            })()
    except Exception as e:
        results["f5"] = type("R", (), {"normalised": 50, "detail": str(e), "flags": []})()

    try:
        co_ratios = {
            "gross_margin": (f.get("revenue_t",1) - f.get("cogs_t",0)) / max(f.get("revenue_t",1),1),
            "net_margin":   f.get("net_income_t",0) / max(f.get("revenue_t",1),1),
            "roa":          f.get("net_income_t",0) / max(f.get("total_assets_t",1),1),
            "debt_to_equity": f.get("long_term_debt_t",0) / max(f.get("total_assets_t",1) - f.get("long_term_debt_t",0) - f.get("current_liab_t",0), 1),
            "current_ratio": f.get("current_assets_t",1) / max(f.get("current_liab_t",1),1),
            "revenue_growth": (f.get("revenue_t",1) - f.get("revenue_t1",1)) / max(f.get("revenue_t1",1),1),
            "receivables_days": f.get("receivables_t",0) / max(f.get("revenue_t",1)/365,1),
        }
        results["f6"] = f6_peer.compute(co_ratios, SAMPLE_PEERS)
    except Exception as e:
        results["f6"] = type("R", (), {"normalised": 50, "detail": str(e), "flags": []})()


    try:
        txns = fin_data.get("transactions", [])
        rev  = fin_data.get("revenue", f.get("revenue_t", 1))
        results["f7"] = f7_network.compute(txns, rev)
    except Exception as e:
        results["f7"] = type("R", (), {"normalised": 50, "detail": str(e), "flags": []})()

    try:
        results["f8"] = f8_auditor_nlp.compute(fin_data.get("auditor_text", ""))
    except Exception as e:
        results["f8"] = type("R", (), {"normalised": 50, "detail": str(e), "flags": []})()

    try:
        fin_ctx = {"actual_revenue_growth":
                   (f.get("revenue_t",1) - f.get("revenue_t1",1)) / max(f.get("revenue_t1",1),1)}
        results["f9"] = f9_mda_tone.compute(fin_data.get("mda_text",""), fin_ctx)
    except Exception as e:
        results["f9"] = type("R", (), {"normalised": 50, "detail": str(e), "flags": []})()

    return results


def _run_frs(results: dict):
    from models.frs_engine import compute as frs_compute
    scores = {
        "F4": getattr(results.get("f4"), "normalised", 50),
        "F5": getattr(results.get("f5"), "normalised", 50),
        "F6": getattr(results.get("f6"), "normalised", 50),
        "F7": getattr(results.get("f7"), "normalised", 50),
        "F8": getattr(results.get("f8"), "normalised", 50),
        "F9": getattr(results.get("f9"), "normalised", 50),
    }
    return frs_compute(scores)


def _pdf_safe(text: str) -> str:
    """Replace Unicode characters unsupported by FPDF's latin-1 Helvetica font."""
    replacements = {
        "—": "-",   # em dash —
        "–": "-",   # en dash –
        "‘": "'",   # left single quote '
        "’": "'",   # right single quote '
        "“": '"',   # left double quote "
        "”": '"',   # right double quote "
        "…": "...", # ellipsis …
        " ": " ",   # non-breaking space
    }
    for src, dst in replacements.items():
        text = text.replace(src, dst)
    # strip anything still outside latin-1
    return text.encode("latin-1", errors="replace").decode("latin-1")


def _build_gauge_png(frs) -> bytes:
    """Render FRS gauge chart to PNG bytes using matplotlib (headless-safe, no Kaleido)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    import io

    fig, ax = plt.subplots(figsize=(4.2, 2.8), subplot_kw=dict(polar=True))
    fig.patch.set_facecolor('white')

    score = frs.frs
    # Gauge spans upper half circle: left (pi) = 0, right (0) = 100
    bands = [(0, 45, '#D4EDDA'), (45, 58, '#FFF3CD'), (58, 72, '#FFE0B2'), (72, 100, '#FFCDD2')]
    for lo, hi, color in bands:
        theta1 = np.pi * (1 - hi / 100)
        theta2 = np.pi * (1 - lo / 100)
        ax.barh(1, theta2 - theta1, left=theta1, height=0.45, color=color, edgecolor='white', linewidth=0.5)

    # Needle pointing to score
    needle_angle = np.pi * (1 - score / 100)
    ax.annotate('', xy=(needle_angle, 0.85), xytext=(np.pi / 2, 0.05),
                arrowprops=dict(arrowstyle='->', color='#333333', lw=2.5))

    ax.set_theta_zero_location('W')
    ax.set_theta_direction(-1)
    ax.set_ylim(0, 1.4)
    ax.set_yticks([])
    ax.set_xticks([np.pi, np.pi * 0.75, np.pi * 0.5, np.pi * 0.25, 0])
    ax.set_xticklabels(['0', '25', '50', '75', '100'], fontsize=7, color='#666')
    ax.spines['polar'].set_visible(False)

    ax.text(np.pi / 2, 1.35, "Fraud Risk Score", ha='center', va='center', fontsize=10, color='#333')
    ax.text(np.pi / 2, 0.42, f"{score:.1f}", ha='center', va='center',
            fontsize=22, fontweight='bold', color=frs.band_color)
    ax.text(np.pi / 2, 0.20, frs.band, ha='center', va='center', fontsize=9, color=frs.band_color)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _build_bars_png(frs) -> bytes:
    """Render feature score bar chart to PNG bytes using matplotlib (headless-safe, no Kaleido)."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import io

    feat_names = {
        "F4": "F4: Beneish M-Score", "F5": "F5: Temporal Anomaly",
        "F6": "F6: Peer Benchmarking", "F7": "F7: Network Graph",
        "F8": "F8: Auditor NLP", "F9": "F9: MD&A Tone",
    }
    scores = [frs.feature_scores.get(f, 50) for f in feat_names]
    colors = ["#E74C3C" if s > 72 else "#E67E22" if s > 58 else "#F39C12" if s > 45 else "#2ECC71"
              for s in scores]

    fig, ax = plt.subplots(figsize=(7.2, 3.2))
    fig.patch.set_facecolor('white')
    ax.set_facecolor('white')

    bars = ax.bar(list(feat_names.values()), scores, color=colors, width=0.6, edgecolor='white')
    for bar, sc in zip(bars, scores):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1.5,
                f"{sc:.1f}", ha='center', va='bottom', fontsize=9, fontweight='bold')

    ax.axhline(y=58, linestyle='--', color='orange', linewidth=1.2, label='High Risk threshold (58)')
    ax.set_ylim(0, 115)
    ax.set_ylabel('Score (0–100)', fontsize=9)
    ax.tick_params(axis='x', labelrotation=-20, labelsize=8)
    ax.tick_params(axis='y', labelsize=8)
    ax.grid(axis='y', color='#eeeeee', linewidth=0.8)
    ax.legend(fontsize=8)
    ax.set_title('Feature Score Analysis', fontsize=10, pad=8)

    buf = io.BytesIO()
    plt.savefig(buf, format='png', dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)
    buf.seek(0)
    return buf.read()


def _generate_gpt_narrative(co: str, yr: int, frs, results: dict) -> str:
    """Generate a detailed GPT-4o analyst narrative for the PDF report."""
    try:
        import openai, os
        api_key = os.getenv("OPENAI_API_KEY", "")
        if not api_key:
            return frs.summary  # fallback to rich static summary

        client = openai.OpenAI(api_key=api_key)

        feat_lines = "\n".join(
            f"- {fid}: {getattr(res, 'score', res):.1f}/100 — {getattr(res, 'band', '')}"
            for fid, res in results.items()
            if hasattr(res, 'score') or isinstance(res, (int, float))
        )
        escalation_note = ""
        if getattr(frs, "escalated", False):
            escalation_note = f"\nNote: Band was escalated by rule engine. Reason: {frs.escalation_reason}"

        prompt = f"""You are a senior forensic accounting analyst. Write a detailed risk assessment narrative for the following LedgerLens AI fraud detection analysis.

Company: {co}
Financial Year: FY{yr}
Fraud Risk Score: {frs.frs:.1f}/100
Risk Band: {frs.band} Risk{escalation_note}

Feature Scores:
{feat_lines}

Write a professional 3-paragraph analyst narrative:
1. Executive summary of the overall risk assessment and what it means
2. Analysis of the key risk drivers — which features flagged and what they imply about potential manipulation
3. Specific recommended actions for the analyst/auditor

Keep language precise, professional, and avoid hedging excessively. Do not repeat the numbers robotically — interpret them. Max 250 words."""

        resp = client.chat.completions.create(
            model="gpt-4o",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=400,
            temperature=0.4,
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        print(f"[DEBUG PDF] GPT narrative failed: {e}")
        return frs.summary  # fallback to rich static summary


def _generate_pdf_report(data: dict) -> bytes:
    from fpdf import FPDF
    import tempfile, os

    frs     = data["frs"]
    co      = data["company"]
    yr      = data["year"]
    results = data.get("results", {})

    FEAT_META = {
        "F4": {
            "name": "F4: Beneish M-Score",
            "desc": "Detects earnings manipulation using 8 financial ratios (DSRI, GMI, AQI, SGI, DEPI, SGAI, ACCRUALS, LVGI). Score > -2.22 flags possible manipulation.",
            "weight": "25%",
            "key": "f4",
        },
        "F5": {
            "name": "F5: Temporal Anomaly Detection",
            "desc": "Identifies unusual year-over-year patterns in revenue, receivables, margins and cash flows using statistical deviation analysis.",
            "weight": "20%",
            "key": "f5",
        },
        "F6": {
            "name": "F6: Peer Benchmarking",
            "desc": "Compares gross margin, asset turnover, receivables ratio, leverage and ROA against sector peers. Outliers signal potential manipulation.",
            "weight": "15%",
            "key": "f6",
        },
        "F7": {
            "name": "F7: Related-Party Network Graph",
            "desc": "Maps related-party transactions using NetworkX graph analysis. Flags circular flows (loan/guarantee cycles), PageRank concentration and RPT as % of revenue.",
            "weight": "15%",
            "key": "f7",
        },
        "F8": {
            "name": "F8: Auditor Opinion NLP",
            "desc": "Analyses auditor report language using FinBERT sentiment + keyword classification. Clean opinion = Low Risk (15); Qualified/Adverse = High Risk (65-90).",
            "weight": "15%",
            "key": "f8",
        },
        "F9": {
            "name": "F9: MD&A Tone Analysis",
            "desc": "Evaluates Management Discussion & Analysis tone for over-optimism, vague language, or risk-minimising phrasing using NLP keyword scoring.",
            "weight": "10%",
            "key": "f9",
        },
    }

    BAND_COLORS = {
        "Low":      (46, 204, 113),
        "Medium":   (243, 156, 18),
        "High":     (230, 126, 34),
        "Critical": (231, 76, 60),
    }

    def section_header(pdf, title):
        pdf.ln(3)
        pdf.set_fill_color(240, 240, 240)
        pdf.set_font("Helvetica", "B", 12)
        pdf.cell(0, 9, f"  {title}", ln=True, fill=True)
        pdf.ln(2)

    def risk_band_label(score):
        if score < 45:   return "Low Risk"
        if score < 58:   return "Medium Risk"
        if score < 72:   return "High Risk"
        return "Critical Risk"

    pdf = FPDF()
    pdf.set_margins(15, 15, 15)
    pdf.add_page()

    # ── Header ────────────────────────────────────────────────────────────────
    pdf.set_font("Helvetica", "B", 22)
    pdf.set_text_color(30, 60, 114)
    pdf.cell(0, 14, "LedgerLens", ln=False, align="L")
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(100, 100, 100)
    pdf.cell(0, 14, "AI-Powered Financial Fraud Risk Report", ln=True, align="R")
    pdf.set_draw_color(30, 60, 114)
    pdf.set_line_width(0.8)
    pdf.line(15, pdf.get_y(), 195, pdf.get_y())
    pdf.ln(4)

    pdf.set_font("Helvetica", "B", 14)
    pdf.set_text_color(0, 0, 0)
    pdf.cell(0, 9, _pdf_safe(co), ln=True)
    pdf.set_font("Helvetica", "", 11)
    pdf.set_text_color(80, 80, 80)
    pdf.cell(0, 7, _pdf_safe(f"Filing Year: FY{yr}   |   Generated: {datetime.now():%d %b %Y, %H:%M}"), ln=True)
    pdf.ln(5)

    # ── FRS Score Box ─────────────────────────────────────────────────────────
    band_rgb = BAND_COLORS.get(frs.band, (150, 150, 150))
    pdf.set_fill_color(*band_rgb)
    pdf.set_text_color(255, 255, 255)
    pdf.set_font("Helvetica", "B", 18)
    pdf.cell(0, 14, _pdf_safe(f"Fraud Risk Score: {frs.frs:.1f} / 100   |   {frs.band_emoji} {frs.band} Risk"), ln=True, fill=True, align="C")
    pdf.set_fill_color(245, 245, 245)
    pdf.set_text_color(50, 50, 50)
    pdf.set_font("Helvetica", "I", 10)
    pdf.multi_cell(0, 7, _pdf_safe(f"  {frs.band_description}"), fill=True)
    pdf.ln(4)

    # ── Embedded Charts ───────────────────────────────────────────────────────
    try:
        gauge_png = _build_gauge_png(frs)
        bars_png  = _build_bars_png(frs)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as gf:
            gf.write(gauge_png); gauge_path = gf.name
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as bf:
            bf.write(bars_png);  bars_path  = bf.name

        # Gauge — centred, half width
        pdf.image(gauge_path, x=55, w=100)
        pdf.ln(2)
        # Bar chart — full width
        pdf.image(bars_path, x=15, w=180)
        pdf.ln(4)

        os.unlink(gauge_path)
        os.unlink(bars_path)
    except Exception as chart_err:
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_text_color(150, 150, 150)
        pdf.cell(0, 7, f"(Charts unavailable: {chart_err})", ln=True)
        pdf.set_text_color(0, 0, 0)

    # ── Feature Score Summary Table ───────────────────────────────────────────
    section_header(pdf, "Feature Score Summary")
    pdf.set_font("Helvetica", "B", 10)
    pdf.set_fill_color(220, 230, 245)
    pdf.set_text_color(0, 0, 0)
    col_w = [65, 25, 25, 25, 45]
    headers = ["Feature", "Score", "Weight", "Contrib.", "Risk Band"]
    for i, h in enumerate(headers):
        pdf.cell(col_w[i], 8, h, border=1, fill=True, align="C")
    pdf.ln()

    pdf.set_font("Helvetica", "", 10)
    for fid, meta in FEAT_META.items():
        sc   = frs.feature_scores.get(fid, 50)
        wt   = frs.weighted_contributions.get(fid, 0)
        band = risk_band_label(sc)
        br, bg, bb = BAND_COLORS.get(band.split()[0], (150,150,150))
        fill = (sc > 58)
        if fill:
            pdf.set_fill_color(255, 235, 235)
        else:
            pdf.set_fill_color(255, 255, 255)
        pdf.cell(col_w[0], 7, _pdf_safe(meta["name"]), border=1, fill=fill)
        pdf.cell(col_w[1], 7, f"{sc:.1f}", border=1, align="C", fill=fill)
        pdf.cell(col_w[2], 7, meta["weight"], border=1, align="C", fill=fill)
        pdf.cell(col_w[3], 7, f"{wt:.2f}", border=1, align="C", fill=fill)
        pdf.set_text_color(br, bg, bb)
        pdf.cell(col_w[4], 7, band, border=1, align="C", fill=fill)
        pdf.set_text_color(0, 0, 0)
        pdf.ln()
    pdf.ln(4)

    # ── Per-Feature Detail ────────────────────────────────────────────────────
    section_header(pdf, "Detailed Feature Analysis")

    # Agent pipeline stores keys as uppercase ("F4"), manual path as lowercase ("f4")
    # Normalise to uppercase for a single lookup path (mirrors UI fix in _render_result)
    _pdf_results_upper = {k.upper(): v for k, v in results.items()} if results else {}

    for fid, meta in FEAT_META.items():
        r   = _pdf_results_upper.get(meta["key"].upper())
        sc  = frs.feature_scores.get(fid, 50)
        band = risk_band_label(sc)
        br, bg, bb = BAND_COLORS.get(band.split()[0], (150,150,150))

        # Feature title line
        pdf.set_font("Helvetica", "B", 11)
        pdf.set_text_color(br, bg, bb)
        pdf.cell(0, 8, _pdf_safe(f"{meta['name']}  —  {sc:.1f}/100  ({band})"), ln=True)
        pdf.set_text_color(60, 60, 60)

        # Description — always reset X before multi_cell so width-0 has full page room
        pdf.set_font("Helvetica", "I", 9)
        pdf.set_left_margin(15)
        pdf.set_x(15)
        pdf.multi_cell(0, 6, _pdf_safe(meta["desc"]))

        # Detail from model result
        if r:
            try:
                detail = getattr(r, "detail", "") or ""
                if detail:
                    # Truncate + strip to avoid FPDF rendering errors on unusual chars
                    detail_safe = _pdf_safe(str(detail))[:800].strip()
                    if detail_safe:
                        pdf.set_font("Helvetica", "", 10)
                        pdf.set_text_color(0, 0, 0)
                        pdf.set_left_margin(15)
                        pdf.set_x(15)
                        pdf.multi_cell(0, 6, f"Finding: {detail_safe}")

                # Flags
                flags = getattr(r, "flags", []) or []
                if flags:
                    pdf.set_font("Helvetica", "B", 10)
                    pdf.set_text_color(200, 80, 0)
                    for flag in flags:
                        flag_safe = _pdf_safe(str(flag))[:300].strip()
                        if flag_safe:
                            pdf.set_left_margin(15)
                            pdf.set_x(15)
                            pdf.multi_cell(0, 6, f"  {flag_safe}")
                    pdf.set_text_color(0, 0, 0)
            except Exception:
                # Never let a bad detail string crash the whole PDF
                pdf.set_text_color(0, 0, 0)
                pass

        pdf.set_draw_color(200, 200, 200)
        pdf.set_line_width(0.3)
        pdf.line(15, pdf.get_y(), 195, pdf.get_y())
        pdf.ln(4)

    # ── AI Summary (GPT-4o narrative, falls back to rich static summary) ─────
    section_header(pdf, "AI Risk Assessment Summary")
    pdf.set_font("Helvetica", "", 10)
    pdf.set_text_color(0, 0, 0)
    _narrative = _generate_gpt_narrative(co, yr, frs, results)
    for _para in _narrative.split("\n\n"):
        _para = _para.strip()
        if _para:
            pdf.multi_cell(0, 6, _pdf_safe(_para))
            pdf.ln(3)
    pdf.ln(2)

    # ── Disclaimer ────────────────────────────────────────────────────────────
    pdf.set_font("Helvetica", "I", 8)
    pdf.set_text_color(130, 130, 130)
    pdf.multi_cell(0, 5, _pdf_safe(
        "DISCLAIMER: This report is generated by LedgerLens AI models for academic and research purposes only. "
        "It does not constitute financial, legal or investment advice. Scores are based on quantitative models "
        "and NLP analysis — always consult a qualified auditor or forensic accountant before taking any action. "
        "IIT Kanpur AIPL Group Project."
    ))

    return bytes(pdf.output())


# ── DB helpers ────────────────────────────────────────────────────────────────
def _db_count():
    db = SessionLocal(); n = db.query(AnalysisRun).count(); db.close(); return n

def _db_count_band(band):
    db = SessionLocal()
    n = db.query(FRSResult).filter(FRSResult.band == band).count()
    db.close(); return n

def _db_count_status(status):
    db = SessionLocal()
    n = db.query(AnalysisRun).filter(AnalysisRun.status == status).count()
    db.close(); return n

def _db_create_run(run_id, company, year, ftype, source):
    db = SessionLocal()
    run = AnalysisRun(run_id=run_id, company_name=company, filing_year=year,
                      filing_type=ftype, source_file=source, status="pending")
    db.add(run); db.commit(); db.close()

def _db_set_pending(run_id):
    """Reset run status to pending so it shows up in the Review Queue."""
    db = SessionLocal()
    run = db.query(AnalysisRun).filter(AnalysisRun.run_id == run_id).first()
    if run:
        run.status = "pending"
        db.commit()
    db.close()

def _db_save_scores(run_id, results, frs, notes):
    db = SessionLocal()
    run = db.query(AnalysisRun).filter(AnalysisRun.run_id == run_id).first()
    if run:
        run.status = "complete"
        run.completed_at = datetime.now(timezone.utc).replace(tzinfo=None)

    feat_names = {"f4":"F4","f5":"F5","f6":"F6","f7":"F7","f8":"F8","f9":"F9"}
    for key, fid in feat_names.items():
        r = results.get(key)
        if r:
            sc = FeatureScore(
                run_id=run_id, feature_id=fid,
                feature_name=fid,
                raw_score=getattr(r, "normalised", 50),
                normalised=getattr(r, "normalised", 50),
                weight=0.0,
                detail_json=json.dumps({"detail": getattr(r, "detail", "")})
            )
            db.add(sc)

    frs_row = FRSResult(run_id=run_id, frs=frs.frs, band=frs.band, summary=frs.summary)
    db.add(frs_row)
    db.commit(); db.close()


# ── Pages ─────────────────────────────────────────────────────────────────────

if page == "🏠 Home":
    _render_home()
elif page == "📤 New Analysis":
    _render_new_analysis()
elif page == "📋 Review Queue":
    _render_review_queue()
elif page == "📊 Run History":
    _render_history()
elif page == "⚙️ Settings":
    _render_settings()
elif page == "📖 About":
    _render_about()
