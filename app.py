import re
import streamlit as st
import requests
from html import escape
from urllib.parse import quote
from pathlib import Path
import base64


# =====================================================
# 1. APPLICATION CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="DocuMind AI | Workspace",
    page_icon=":material/description:",
    layout="wide",
    initial_sidebar_state="expanded"
)

API_URL = "http://127.0.0.1:8000"

# Path to your own logo (png / jpg / svg / webp)
LOGO_PATH = "assets/logo-text.png"
CHAT_LOGO_PATH = "assets/chat-icon.png"

# =====================================================
# 2. SESSION STATE
# =====================================================

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

if "active_menu" not in st.session_state:
    st.session_state.active_menu = "Dashboard"

# Last "Ask about" choice: a stored filename, or None for all documents.
if "ask_document" not in st.session_state:
    st.session_state.ask_document = None


# =====================================================
# 3. API HELPER FUNCTIONS
# =====================================================

def get_documents():

    response = requests.get(
        f"{API_URL}/documents",
        timeout=15
    )

    response.raise_for_status()

    return response.json()


def get_error_message(error):

    if isinstance(error, requests.exceptions.HTTPError):

        if error.response is not None:

            try:
                return error.response.json().get(
                    "detail",
                    error.response.text
                )

            except ValueError:
                return error.response.text

    return str(error)


def upload_document(uploaded_file):

    response = requests.post(
        f"{API_URL}/upload",
        files={
            "file": (
                uploaded_file.name,
                uploaded_file.getvalue(),
                "application/pdf"
            )
        },
        timeout=600
    )

    response.raise_for_status()

    return response.json()


def delete_document(filename):

    encoded_filename = quote(filename, safe="")

    response = requests.delete(
        f"{API_URL}/documents/{encoded_filename}",
        timeout=30
    )

    response.raise_for_status()

    return response.json()


def ask_ai(question, document=None):

    payload = {"question": question}

    if document:
        payload["document"] = document

    response = requests.post(
        f"{API_URL}/ask",
        json=payload,
        timeout=300
    )

    response.raise_for_status()

    return response.json()


# =====================================================
# 4. ICONS (thin-line SVG)
# =====================================================

ICON_PATHS = {
    "file": '<path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/>'
            '<path d="M14 2v6h6"/><path d="M16 13H8"/><path d="M16 17H8"/>',
    "folder": '<path d="M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9'
              'L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z"/>',
    "layers": '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91'
              'a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/>'
              '<path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>'
              '<path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/>',
    "cpu": '<rect x="4" y="4" width="16" height="16" rx="2"/><rect x="9" y="9" width="6" height="6"/>'
           '<path d="M15 2v2M15 20v2M2 15h2M2 9h2M20 15h2M20 9h2M9 2v2M9 20v2"/>',
    "chat": '<path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/>',
    "book": '<path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1 0-5H20"/>',
    "upload": '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
              '<path d="M17 8l-5-5-5 5"/><path d="M12 3v12"/>',
    "sparkle": '<path d="M12 3l1.8 5.2L19 10l-5.2 1.8L12 17l-1.8-5.2L5 10l5.2-1.8z"/>'
               '<path d="M19 17v4M17 19h4"/>',
    "inbox": '<path d="M22 12h-6l-2 3h-4l-2-3H2"/>'
             '<path d="M5.45 5.11 2 12v6a2 2 0 0 0 2 2h16a2 2 0 0 0 2-2v-6l-3.45-6.89'
             'A2 2 0 0 0 16.76 4H7.24a2 2 0 0 0-1.79 1.11z"/>',
    "clock": '<circle cx="12" cy="12" r="10"/><path d="M12 6v6l4 2"/>',
    "check": '<path d="M20 6 9 17l-5-5"/>',
    "arrow": '<path d="M7 17 17 7"/><path d="M7 7h10v10"/>',
    "pulse": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
}


def clean_html(html):

    # Markdown treats indented lines after a blank line as a code block,
    # so indentation and blank lines are removed before rendering.
    return "\n".join(
        line.strip() for line in html.splitlines() if line.strip()
    )


def logo_html():

    path = Path(LOGO_PATH)

    if path.exists():

        mime = {
            ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
            ".svg": "image/svg+xml", ".webp": "image/webp"
        }.get(path.suffix.lower(), "image/png")

        encoded = base64.b64encode(path.read_bytes()).decode()

        return f'<img class="sidebar-logo-img" src="data:{mime};base64,{encoded}" alt="DocuMind AI">'

    return f'<div class="brand-mark">{icon("file", 22, 2)}</div>'

def chat_logo_html():

    path = Path(CHAT_LOGO_PATH)

    if path.exists():

        mime = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".svg": "image/svg+xml",
            ".webp": "image/webp"
        }.get(path.suffix.lower(), "image/png")

        encoded = base64.b64encode(path.read_bytes()).decode()

        return (
            f'<img class="chat-empty-logo" '
            f'src="data:{mime};base64,{encoded}" '
            f'alt="DocuMind AI">'
        )

    return icon("chat", 48, 1.5)

def icon(name, size=18, stroke=1.75):

    return (
        f'<svg width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        f'stroke="currentColor" stroke-width="{stroke}" stroke-linecap="round" '
        f'stroke-linejoin="round" aria-hidden="true">{ICON_PATHS[name]}</svg>'
    )


# =====================================================
# 5. CUSTOM CSS
# =====================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    --navy: #15161f;
    --navy-line: rgba(255, 255, 255, 0.08);
    --ink: #111218;
    --text: #1f2029;
    --muted: #71727d;
    --subtle: #a1a2ab;
    --line: #ececef;
    --soft: #f4f4f6;
    --side: #fafafb;
    --pad-x: 2.5rem;
}

/* ---------- GLOBAL ---------- */

.stApp { background: #ffffff; color: var(--text); }

.stApp p, .stApp div, .stApp label, .stApp button,
.stApp input, .stApp textarea, .stApp h1, .stApp h2, .stApp h3 {
    font-family: 'Inter', -apple-system, 'Segoe UI', sans-serif;
    -webkit-font-smoothing: antialiased;
}

.block-container {
    max-width: 100% !important;
    padding: 0 var(--pad-x) 1.5rem var(--pad-x) !important;
}

footer, [data-testid="stDecoration"], [data-testid="stToolbarActions"],
[data-testid="stAppDeployButton"], [data-testid="stMainMenu"],
[data-testid="stStatusWidget"] { display: none !important; }

header[data-testid="stHeader"] { background: transparent; pointer-events: none; z-index: 1000; }
header[data-testid="stHeader"] * { pointer-events: auto; }

:focus-visible { outline: 2px solid var(--ink) !important; outline-offset: 2px; }


/* ---------- BUTTONS (umum) ---------- */

.stButton > button {
    border-radius: 9px;
    font-weight: 600;
    font-size: 13px;
    min-height: 38px;
    background: #ffffff;
    color: var(--ink);
    border: 1px solid #d9dae0;
    box-shadow: none;
    transition: background-color .12s, border-color .12s;
}

.stButton > button:hover { background: var(--soft); border-color: #c6c7cf; color: var(--ink); }

.stButton > button[kind="primary"] { background: var(--navy); border-color: var(--navy); color: #ffffff; }
.stButton > button[kind="primary"]:hover { background: #2a2c3a; border-color: #2a2c3a; color: #ffffff; }


/* ---------- SIDEBAR ---------- */

[data-testid="stSidebar"] { background: var(--side); border-right: 1px solid var(--line); }

/* the sidebar close button moves to the corner so the brand stays at the top */
[data-testid="stSidebarHeader"] {
    position: absolute;
    top: 20px;
    right: 8px;
    z-index: 5;
    height: auto !important;
    padding: 0 !important;
}

[data-testid="stSidebarContent"] { overflow-x: hidden; }

[data-testid="stSidebarUserContent"] { padding: 22px 16px 0 16px !important; }

/* isi sidebar setinggi layar: brand & menu di atas, engine di dasar */
[data-testid="stSidebar"] [data-testid="stVerticalBlock"]:has(.st-key-sidebar_bottom) {
    min-height: calc(100dvh - 40px);
}

.sidebar-brand {
    display: flex;
    justify-content: center;
    align-items: center;
    padding: 8px 8px 22px 8px;
    margin-bottom: 20px;
    border-bottom: 1px solid var(--line);
}

.sidebar-logo-img {
    display: block;
    max-width: 130px;
    max-height: 56px;
    object-fit: contain;
}

.sidebar-brand .brand-mark { width: 48px; height: 48px; }

.brand-row { display: flex; align-items: center; gap: 10px; }

.brand-mark {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: var(--navy);
    color: #ffffff;
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    box-shadow: 0 0 0 3px #ffffff, 0 0 0 4px var(--line);
}

.sidebar-logo { font-size: 15px; font-weight: 700; color: var(--ink); letter-spacing: -0.3px; }

.sidebar-description { color: var(--muted); font-size: 12px; margin-top: 10px; line-height: 1.5; }

.sidebar-section {
    color: var(--subtle);
    font-size: 11px;
    font-weight: 600;
    letter-spacing: 0.8px;
    text-transform: uppercase;
    margin: 0 0 8px 12px;
}

/* menu: tombol teks rata kiri, tanpa ikon & tanpa titik radio */
.st-key-sidebar_nav { gap: 2px !important; }

.st-key-sidebar_nav .stButton > button {
    width: 100%;
    min-height: 38px;
    padding: 0 12px;
    background: transparent;
    border: 1px solid transparent;
    color: var(--muted);
    font-weight: 500;
    font-size: 13.5px;
    justify-content: flex-start;
}

.st-key-sidebar_nav .stButton > button > div,
.st-key-sidebar_nav .stButton > button p { justify-content: flex-start; text-align: left; width: 100%; }

.st-key-sidebar_nav .stButton > button:hover { background: #f0f0f3; color: var(--ink); }

.st-key-sidebar_nav .stButton > button[kind="primary"] {
    background: #ffffff;
    border-color: var(--line);
    color: var(--ink);
    font-weight: 600;
    box-shadow: 0 1px 2px rgba(17, 18, 24, .05);
}

.st-key-sidebar_nav .stButton > button[kind="primary"]:hover { background: #ffffff; color: var(--ink); }




/* ---------- STICKY HEADBAR ---------- */

div[data-testid="stVerticalBlock"] > div:has(> .st-key-topbar),
.st-key-topbar {
    position: sticky;
    top: 0;
    z-index: 999;
}

/* latar putih & garis bawah dibentangkan selebar area konten tanpa margin negatif */
.st-key-topbar {
    background: #ffffff;
    padding: 18px 0 16px 0 !important;
    margin-bottom: 28px;
    box-shadow: 0 0 0 100vmax #ffffff, 0 1px 0 100vmax var(--line);
    clip-path: inset(0 -100vmax -1px -100vmax);
}

.st-key-topbar [data-testid="stElementContainer"],
.st-key-topbar [data-testid="stMarkdownContainer"],
.st-key-topbar [data-testid="stMarkdownContainer"] > * { margin: 0 !important; }

.st-key-topbar [data-testid="stHorizontalBlock"] { align-items: center; }

.tb-left { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }

.tb-crumb { display: flex; align-items: center; gap: 8px; font-size: 13px; color: var(--muted); }
.tb-crumb b { color: var(--ink); font-weight: 600; }
.tb-sep { width: 1px; height: 18px; background: var(--line); margin: 0 6px; }

.tb-chip {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 6px 11px;
    border-radius: 999px;
    background: var(--soft);
    font-size: 12px;
    font-weight: 500;
    color: var(--text);
}

.tb-chip svg { color: var(--muted); }



.tb-brand { line-height: 1.2; }
.tb-title { font-size: 17px; font-weight: 700; color: var(--ink); letter-spacing: -0.4px; }
.tb-caption { font-size: 11.5px; color: var(--muted); margin-top: 3px; }


/* ---------- PAGE HEADER ---------- */

.page-title {
    font-size: 26px;
    font-weight: 700;
    color: var(--ink);
    letter-spacing: -0.8px;
}

.page-subtitle {
    display: flex;
    align-items: center;
    gap: 6px;
    color: var(--muted);
    font-size: 13px;
    margin: 6px 0 24px 0;
}

.section-title {
    font-size: 15px;
    font-weight: 600;
    color: var(--ink);
    letter-spacing: -0.2px;
    margin: 6px 0 12px 0;
}

.icon-box {
    width: 34px;
    height: 34px;
    border-radius: 9px;
    border: 1px solid var(--line);
    color: var(--ink);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}


/* ---------- HERO (kartu putih, isi di tengah) ---------- */

.hero-card {
    border: 1px solid var(--line);
    border-radius: 16px;
    min-height: 336px;
    padding: 32px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
}

.hero-illus {
    display: flex;
    justify-content: center;
    align-items: center;
    margin-bottom: 20px;
}

.hero-logo {
    width: 110px;
    height: 110px;
    object-fit: contain;
    display: block;
}

.hero-logo-fallback {
    width: 110px;
    height: 110px;
    border-radius: 50%;
}

.hero-label { color: var(--muted); font-size: 12px; font-weight: 600; letter-spacing: .6px; text-transform: uppercase; }

.hero-title {
    color: var(--ink);
    font-size: 22px;
    font-weight: 700;
    letter-spacing: -0.6px;
    margin: 8px 0 8px 0;
}

.hero-description { color: var(--muted); font-size: 13.5px; line-height: 1.65; max-width: 440px; }


/* ---------- DARK PANEL (statistik) ---------- */

.dark-panel {
    background: var(--navy);
    border-radius: 16px;
    padding: 4px 24px;
    min-height: 336px;
    display: flex;
    flex-direction: column;
}

.dp-row {
    flex: 1;
    padding: 22px 0;
    border-bottom: 1px solid var(--navy-line);
    display: flex;
    flex-direction: column;
    justify-content: center;
}

.dp-row:last-child { border-bottom: none; }

.dark-panel.compact { min-height: 236px; }

.dp-top { display: flex; align-items: center; justify-content: space-between; }
.dp-label { color: #a6a8b8; font-size: 12.5px; font-weight: 500; }

.dp-ic {
    width: 30px;
    height: 30px;
    border-radius: 50%;
    background: rgba(255, 255, 255, .08);
    color: #ffffff;
    display: flex;
    align-items: center;
    justify-content: center;
}

.dp-ic.light { background: #ffffff; color: var(--navy); }

.dp-value {
    color: #ffffff;
    font-size: 28px;
    font-weight: 700;
    letter-spacing: -0.8px;
    margin-top: 6px;
    font-variant-numeric: tabular-nums;
}

.dp-value small { font-size: 14px; font-weight: 600; letter-spacing: 0; color: #d4d5df; margin-left: 4px; }

.earn-bar {
    background: var(--navy);
    border-radius: 12px;
    padding: 12px 18px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    color: #ffffff;
}

.earn-bar .val { display: flex; align-items: center; gap: 10px; font-size: 20px; font-weight: 700; letter-spacing: -0.5px; }
.earn-bar .cap { color: #a6a8b8; font-size: 12px; }


/* ---------- QUICK ACCESS ---------- */

[class*="st-key-qa_"] {
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 20px;
    gap: 16px;
    transition: border-color .15s, box-shadow .15s;
}

[class*="st-key-qa_"]:hover { border-color: #d9dae0; box-shadow: 0 6px 20px rgba(17, 18, 24, .05); }

.info-head { display: flex; align-items: center; gap: 12px; }
.info-card-title { color: var(--ink); font-weight: 600; font-size: 14.5px; }
.info-card-description { color: var(--muted); font-size: 13px; line-height: 1.6; margin-top: 12px; }


/* ---------- TABLE (header gelap) ---------- */

.data-table, .st-key-doc_list {
    border: 1px solid var(--line);
    border-radius: 14px;
    overflow: hidden;
}

.st-key-doc_list { gap: 0 !important; }

.t-head {
    display: grid;
    grid-template-columns: 1fr 160px;
    gap: 16px;
    background: var(--navy);
    color: #ffffff;
    font-size: 12px;
    font-weight: 600;
    padding: 12px 20px;
}

.t-head.with-action { grid-template-columns: 1fr 160px 110px; }
.t-head .r { text-align: right; }

.t-row {
    display: grid;
    grid-template-columns: 1fr 160px;
    gap: 16px;
    align-items: center;
    padding: 12px 20px;
    border-top: 1px solid var(--line);
}

.t-row:first-of-type { border-top: none; }

.doc-cell { display: flex; align-items: center; gap: 12px; min-width: 0; }

.doc-icon {
    width: 32px;
    height: 32px;
    border-radius: 50%;
    background: var(--soft);
    color: var(--ink);
    display: flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
}

.document-name {
    color: var(--text);
    font-weight: 500;
    font-size: 13.5px;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}

.chunk-cell { text-align: right; font-size: 13px; color: var(--text); font-variant-numeric: tabular-nums; }
.chunk-cell span { color: var(--subtle); }

.doc-head {
    display: grid;
    grid-template-columns: 5fr 1.6fr 1.1fr;
    column-gap: 16px;
    align-items: center;
    background: var(--navy);
    padding: 13px 20px;
}
.t-h { color: #ffffff; font-size: 12px; font-weight: 600; }
.t-h.r { text-align: right; }

/* drop the default negative markdown margin so rows do not overlap */
.st-key-doc_list [data-testid="stMarkdownContainer"],
.st-key-doc_list [data-testid="stMarkdownContainer"] > *,
.st-key-doc_list [data-testid="stElementContainer"] { margin: 0 !important; }

[class*="st-key-doc_row_"] { padding: 10px 20px; border-top: 1px solid var(--line); }

[class*="st-key-doc_row_"] [data-testid="stHorizontalBlock"] { align-items: center; gap: 16px !important; }

[class*="st-key-doc_row_"] .stButton { display: flex; justify-content: flex-end; }

.empty-state { text-align: center; padding: 36px 10px; color: var(--muted); font-size: 13px; }
.empty-state .doc-icon { margin: 0 auto 12px auto; width: 40px; height: 40px; }


/* ---------- LIBRARY ---------- */

/* ---------- LIBRARY ---------- */

.st-key-upload_box {
    border: 1px solid var(--line);
    border-radius: 16px;
    padding: 24px;
    min-height: 236px;
    background: #ffffff;
    gap: 0.85rem !important;
}

.st-key-upload_box [data-testid="stMarkdownContainer"] {
    margin-bottom: 0 !important;
}

/* Upload heading - centered */
.upload-head {
    display: flex;
    align-items: center;
    justify-content: center;
    text-align: center;
    width: 100%;
    margin-bottom: 8px;
}

.upload-title {
    font-size: 15px;
    font-weight: 650;
    color: var(--ink);
    line-height: 1.4;
    text-align: center;
}

.upload-sub {
    font-size: 12.5px;
    color: var(--muted);
    margin-top: 4px;
    line-height: 1.6;
    max-width: 500px;
    text-align: center;
    margin-left: auto;
    margin-right: auto;
}

/* File uploader */
.st-key-upload_box [data-testid="stFileUploader"] {
    width: 100%;
    margin-top: 2px;
}

.st-key-upload_box [data-testid="stFileUploaderDropzone"] {
    min-height: 142px;
    padding: 22px 18px;
    background: #fbfbfc;
    border: 1px dashed #c9cad2;
    border-radius: 12px;
    transition: background .15s, border-color .15s;

    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
}

.st-key-upload_box [data-testid="stFileUploaderDropzone"]:hover {
    background: #f6f6f8;
    border-color: #92939e;
}

/* Center uploader instructions */
.st-key-upload_box [data-testid="stFileUploaderDropzoneInstructions"] {
    display: flex !important;
    flex-direction: column !important;
    align-items: center !important;
    justify-content: center !important;
    text-align: center !important;
    gap: 8px !important;
    width: 100%;
}

.st-key-upload_box [data-testid="stFileUploaderDropzoneInstructions"] span {
    color: var(--text);
    font-size: 12.5px;
    text-align: center !important;
}

.st-key-upload_box [data-testid="stFileUploaderDropzoneInstructions"] small {
    color: var(--muted);
    font-size: 11.5px;
    text-align: center !important;
}

/* Upload button */
.st-key-upload_box [data-testid="stFileUploaderDropzone"] button {
    min-height: 34px;
    padding: 0 14px;
    border-radius: 8px;
    border: 1px solid #d9dae0;
    background: #ffffff;
    color: var(--ink);
    font-size: 12px;
    font-weight: 600;
    margin: 0 auto !important;
}

.st-key-upload_box [data-testid="stFileUploaderDropzone"] button:hover {
    background: var(--soft);
    border-color: #c6c7cf;
    color: var(--ink);
}

/* Center caption */
.st-key-upload_box [data-testid="stCaptionContainer"] {
    width: 100%;
    text-align: center !important;
}

.st-key-upload_box [data-testid="stCaptionContainer"] p {
    text-align: center !important;
}

/* Selected file */
.upload-selected {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 10px;
    padding: 11px 13px;
    margin-top: 2px;
    border: 1px solid var(--line);
    border-radius: 10px;
    background: #fbfbfc;
    color: var(--text);
    font-size: 12.5px;
    line-height: 1.4;
    overflow-wrap: anywhere;
    text-align: center;
}

.upload-selected svg {
    flex: 0 0 auto;
    color: var(--muted);
}

.st-key-upload_box .stButton > button {
    min-height: 42px;
    border-radius: 9px;
    font-size: 12.5px;
}

[data-testid="stMetric"] {
    border: 1px solid var(--line);
    border-radius: 12px;
    padding: 14px 18px;
}

[data-testid="stMetric"] { border: 1px solid var(--line); border-radius: 12px; padding: 14px 18px; }
[data-testid="stMetricLabel"] p { color: var(--muted); font-weight: 500; font-size: 12.5px; }
[data-testid="stMetricValue"] { color: var(--ink); font-weight: 700; }

[class*="st-key-delete_"] .stButton > button,
[class*="st-key-delete_"] button {
    min-height: 32px;
    width: 100%;
    max-width: 96px;
    margin-left: auto;
    padding: 0 12px;
    font-size: 12.5px;
    background: #ffffff;
    border: 1px solid var(--line);
    color: var(--muted);
}

[class*="st-key-delete_"] button:hover { color: #dc2626; background: #fef2f2; border-color: #fecaca; }


/* ---------- CHAT ---------- */

.st-key-clear_chat { margin-bottom: 24px; }
.pill svg { flex-shrink: 0; }

@media (max-width: 1100px) { .pill { white-space: normal; line-height: 1.3; } }

.pill {
    white-space: nowrap;
    line-height: 1;
    display: inline-flex;
    align-items: center;
    gap: 6px;
    background: var(--soft);
    color: var(--text);
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 500;
}

.empty-chat {
    border: 1px solid var(--line);
    border-radius: 16px;
    text-align: center;
    padding: 48px 20px;
    margin-top: 14px;
}
            
.chat-empty-logo {
    width: 100px;
    height: 100px;
    object-fit: contain;
    display: block;
    margin: 0 auto;
}

.empty-chat-title { font-size: 17px; font-weight: 700; color: var(--ink); letter-spacing: -0.3px; }

.empty-chat-description {
    color: var(--muted);
    font-size: 13px;
    margin: 6px auto 0 auto;
    max-width: 460px;
    line-height: 1.6;
}

[data-testid="stChatMessage"] { background: transparent; border: none; padding: 10px 4px; margin-bottom: 4px; }

[data-testid="stChatMessage"]:has(.user-msg) {
    background: #fbfbfc;
    border: 1px solid var(--line);
    border-radius: 14px;
    padding: 12px 16px;
}
            
/* ---------- CHAT AVATAR ALIGNMENT ---------- */

/* Center user avatar vertically with the question text */
[data-testid="stChatMessage"]:has(.user-msg) {
    align-items: center !important;
}

/* Keep user avatar vertically centered */
[data-testid="stChatMessage"]:has(.user-msg)
[data-testid="stChatMessageAvatarUser"] {
    align-self: center !important;
    margin-top: 0 !important;
}

/* Keep assistant avatar styling */
[data-testid="stChatMessage"]:not(:has(.user-msg))
[data-testid="stChatMessageAvatarCustom"] {
    align-self: flex-start;
}

[data-testid="stChatMessageAvatarCustom"],
[data-testid="stChatMessageAvatarUser"],
[data-testid="stChatMessageAvatarAssistant"] { background: var(--soft) !important; border-radius: 50%; }

[data-testid="stChatMessage"]:not(:has(.user-msg)) [data-testid="stChatMessageAvatarCustom"] {
    background: var(--navy) !important;
}

[data-testid="stChatMessage"]:not(:has(.user-msg)) [data-testid="stChatMessageAvatarCustom"] [data-testid="stIconMaterial"] {
    color: #ffffff !important;
}

[data-testid="stChatInput"] {
    border-radius: 14px;
    border: 1px solid #dcdde3;
    background: #ffffff;
    box-shadow: 0 8px 24px rgba(17, 18, 24, .05);
}

[data-testid="stExpander"] details { border: 1px solid var(--line); border-radius: 12px; }
[data-testid="stExpander"] summary p { font-size: 13px; font-weight: 500; }
[data-testid="stAlert"] { border-radius: 12px; }


/* ---------- FOOTER ---------- */

.app-footer {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 12px;
    margin: 40px calc(var(--pad-x) * -1) 0 calc(var(--pad-x) * -1);
    padding: 18px var(--pad-x) 4px var(--pad-x);
    border-top: 1px solid var(--line);
    font-size: 12px;
    color: var(--muted);
}

.footer-built { display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }
.footer-built span { display: inline-flex; align-items: center; gap: 5px; color: var(--text); font-weight: 500; }


/* ---------- RESPONSIVE ---------- */

@media (max-width: 900px) {
    :root { --pad-x: 1.1rem; }
    .st-key-topbar { padding-top: 3.6rem !important; }
    .tb-chip { display: none; }
    .hero-card, .dark-panel { min-height: auto; }
    .t-head, .t-row { grid-template-columns: 1fr 90px; }
}

</style>
""", unsafe_allow_html=True)


# =====================================================
# 6. LAYOUT HELPERS
# =====================================================

MENU_ITEMS = ["Dashboard", "AI Chat", "Document Library"]

DOC_COLS = [5, 1.6, 1.1]


def set_menu(item):

    st.session_state.active_menu = item


def render_topbar():

    with st.container(key="topbar"):

        st.markdown(
            '<div class="tb-brand">'
            '<div class="tb-title">DocuMind AI</div>'
            '<div class="tb-caption">AI-Powered Document Workspace</div>'
            '</div>',
            unsafe_allow_html=True
        )


def render_page_header(title, subtitle, icon_name="clock"):

    st.markdown(f"""
    <div class="page-title">{title}</div>
    <div class="page-subtitle">{icon(icon_name, 14)} {subtitle}</div>
    """, unsafe_allow_html=True)


def readable_name(stored_name):
    """Drop the random prefix added at upload time (it keeps stored files unique)."""

    return re.sub(r"^[0-9a-f]{32}_", "", stored_name)


def document_row(filename, chunks):

    return clean_html(f"""
    <div class="t-row">
        <div class="doc-cell">
            <div class="doc-icon">{icon("file", 15)}</div>
            <div class="document-name">{escape(readable_name(filename))}</div>
        </div>
        <div class="chunk-cell">{chunks} <span>text chunks</span></div>
    </div>
    """)


def dark_stats_panel(rows, extra_class=""):

    html = ""

    for label, value, icon_name, light in rows:

        html += f"""
        <div class="dp-row">
            <div class="dp-top">
                <span class="dp-label">{label}</span>
                <span class="dp-ic {'light' if light else ''}">{icon(icon_name, 14, 2)}</span>
            </div>
            <div class="dp-value">{value}</div>
        </div>
        """

    return clean_html(f'<div class="dark-panel {extra_class}">{html}</div>')


# =====================================================
# 7. SIDEBAR NAVIGATION
# =====================================================

with st.sidebar:

    st.markdown(
        f'<div class="sidebar-brand">{logo_html()}</div>'
        '<div class="sidebar-section">Workspace</div>',
        unsafe_allow_html=True
    )

    with st.container(key="sidebar_nav"):

        for item in MENU_ITEMS:

            st.button(
                item,
                key=f"nav_{item}",
                type="primary" if st.session_state.active_menu == item else "secondary",
                use_container_width=True,
                on_click=set_menu,
                args=(item,)
            )


menu = st.session_state.active_menu


# =====================================================
# 8. DASHBOARD
# =====================================================

if menu == "Dashboard":

    render_topbar()

    render_page_header(
        "Dashboard",
        "Manage your documents and explore your AI workspace.",
        "sparkle"
    )

    hero_col, stats_col = st.columns([1.15, 1], gap="medium")

    with hero_col:

        hero_logo = logo_html().replace("sidebar-logo-img", "hero-logo").replace(
            "brand-mark", "brand-mark hero-logo-fallback"
        )

        st.markdown(clean_html(f"""
        <div class="hero-card">
            <div class="hero-illus">
                {hero_logo}
            </div>
            <div class="hero-label">Welcome to DocuMind AI</div>
            <div class="hero-title">Your Documents. Your AI Assistant.</div>
            <div class="hero-description">
                Transform your PDF documents into searchable knowledge.
                Upload documents, ask questions, and discover information
                using Retrieval-Augmented Generation.
            </div>
        </div>
        """), unsafe_allow_html=True)

    try:

        data = get_documents()

        documents = data.get("documents", [])

        total_documents = data.get("total_documents", 0)

        total_chunks = sum(
            item.get("total_chunks", 0)
            for item in documents
        )

        with stats_col:

            st.markdown(
                dark_stats_panel([
                    ("Total Documents", total_documents, "folder", False),
                    ("Total Text Chunks", total_chunks, "layers", True),
                    ("AI Engine", "Gemini <small>RAG</small>", "pulse", False),
                ]),
                unsafe_allow_html=True
            )

        st.write("")

        st.markdown(
            '<div class="section-title">Quick Access</div>',
            unsafe_allow_html=True
        )

        qa1, qa2 = st.columns(2, gap="medium")

        with qa1:

            with st.container(key="qa_chat"):

                st.markdown(f"""
                <div class="info-head">
                    <div class="icon-box">{icon("chat", 16)}</div>
                    <div class="info-card-title">AI Document Chat</div>
                </div>
                <div class="info-card-description">
                    Ask questions about your documents and receive
                    AI-generated answers with document references.
                </div>
                """, unsafe_allow_html=True)

                if st.button(
                    "Open AI Chat",
                    key="dashboard_chat",
                    use_container_width=True
                ):

                    st.session_state.active_menu = "AI Chat"
                    st.rerun()

        with qa2:

            with st.container(key="qa_library"):

                st.markdown(f"""
                <div class="info-head">
                    <div class="icon-box">{icon("book", 16)}</div>
                    <div class="info-card-title">Document Library</div>
                </div>
                <div class="info-card-description">
                    Upload, manage, and organize your PDF documents
                    in your personal knowledge library.
                </div>
                """, unsafe_allow_html=True)

                if st.button(
                    "Open Document Library",
                    key="dashboard_library",
                    use_container_width=True
                ):

                    st.session_state.active_menu = "Document Library"
                    st.rerun()

        st.write("")

        st.markdown(
            '<div class="section-title">Your Recent Documents</div>',
            unsafe_allow_html=True
        )

        if documents:

            rows = "".join(
                document_row(document["filename"], document["total_chunks"])
                for document in documents[:5]
            )

            st.markdown(clean_html(f"""
            <div class="data-table">
                <div class="t-head"><span>Document</span><span class="r">Text Chunks</span></div>
                {rows}
            </div>
            """), unsafe_allow_html=True)

        else:

            st.info(
                "Your document library is empty. "
                "Upload a PDF to get started."
            )

    except requests.exceptions.RequestException as error:

        with stats_col:

            st.error(
                "Backend API is unavailable. "
                "Please make sure FastAPI is running."
            )

            st.caption(get_error_message(error))


# =====================================================
# 9. DOCUMENT LIBRARY
# =====================================================

elif menu == "Document Library":

    render_topbar()

    render_page_header(
        "Document Library",
        "Upload, manage, and organize your PDF knowledge base.",
        "folder"
    )

    try:

        data = get_documents()
        library_error = None

    except requests.exceptions.RequestException as error:

        data = None
        library_error = error

    upload_col, stats_col = st.columns([1.15, 1], gap="medium")

    # UPLOAD SECTION

    with upload_col:

        with st.container(key="upload_box"):

            st.markdown(f"""
            <div class="upload-head">
                <div>
                    <div class="upload-title">Upload New Document</div>
                    <div class="upload-sub">
                        Add a PDF to your knowledge base. DocuMind AI will extract
                        its text and prepare it for document search and AI chat.
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            uploaded_file = st.file_uploader(
                "Choose a PDF file",
                type=["pdf"],
                key="pdf_uploader",
                label_visibility="collapsed"
            )

            st.caption("PDF files only · Select or drag and drop a document")

            if uploaded_file is not None:

                st.markdown(
                    f'<div class="upload-selected">'
                    f'{icon("file", 16)}'
                    f'<span>{escape(uploaded_file.name)}</span>'
                    f'</div>',
                    unsafe_allow_html=True
                )

                if st.button(
                    "Upload and Process Document",
                    type="primary",
                    use_container_width=True
                ):

                    with st.spinner(
                        "Processing PDF and generating embeddings..."
                    ):

                        try:

                            result = upload_document(uploaded_file)

                            st.success(
                                "Document uploaded successfully!"
                            )

                            st.markdown("**Processing Summary**")

                            col1, col2, col3 = st.columns(3)

                            col1.metric(
                                "Total Pages",
                                result["total_pages"]
                            )

                            col2.metric(
                                "Text Chunks",
                                result["total_chunks"]
                            )

                            col3.metric(
                                "Database Chunks",
                                result.get("database_total_chunks", result.get("total_documents_in_database", 0))
                            )

                            st.rerun()

                        except requests.exceptions.RequestException as error:

                            st.error(
                                f"Upload failed: {get_error_message(error)}"
                            )

    # STATS

    with stats_col:

        if data is not None:

            documents = data.get("documents", [])

            total_documents = data.get("total_documents", 0)

            total_chunks = sum(
                item.get("total_chunks", 0)
                for item in documents
            )

            st.markdown(
                dark_stats_panel([
                    ("Total Documents", total_documents, "folder", False),
                    ("Total Text Chunks", total_chunks, "layers", True),
                ], "compact"),
                unsafe_allow_html=True
            )

        else:

            st.error(
                "Cannot retrieve documents from the backend API."
            )

            st.caption(get_error_message(library_error))

    # DOCUMENT LIST

    st.write("")

    st.markdown(
        '<div class="section-title">Your Documents</div>',
        unsafe_allow_html=True
    )

    if data is not None:

        if documents:

            with st.container(key="doc_list"):

                st.markdown(
                    '<div class="doc-head">'
                    '<div class="t-h">Document</div>'
                    '<div class="t-h r">Text Chunks</div>'
                    '<div class="t-h r">Action</div>'
                    '</div>',
                    unsafe_allow_html=True
                )

                for index, document in enumerate(documents):

                    filename = document["filename"]

                    with st.container(key=f"doc_row_{index}"):

                        col1, col2, col3 = st.columns(
                            DOC_COLS,
                            vertical_alignment="center"
                        )

                        with col1:

                            st.markdown(f"""
                            <div class="doc-cell">
                                <div class="doc-icon">{icon("file", 15)}</div>
                                <div class="document-name">{escape(readable_name(filename))}</div>
                            </div>
                            """, unsafe_allow_html=True)

                        with col2:

                            st.markdown(
                                f'<div class="chunk-cell">{document["total_chunks"]} '
                                f'<span>text chunks</span></div>',
                                unsafe_allow_html=True
                            )

                        with col3:

                            if st.button(
                                "Delete",
                                key=f"delete_{filename}",
                                use_container_width=True
                            ):

                                try:

                                    delete_document(filename)

                                    st.success(
                                        "Document deleted successfully."
                                    )

                                    st.rerun()

                                except requests.exceptions.RequestException as error:

                                    st.error(
                                        f"Delete failed: {get_error_message(error)}"
                                    )

        else:

            st.markdown(f"""
            <div class="empty-state">
                <div class="doc-icon">{icon("inbox", 18)}</div>
                No documents available.
                Upload your first PDF document above.
            </div>
            """, unsafe_allow_html=True)


# =====================================================
# 10. AI CHAT
# =====================================================

elif menu == "AI Chat":

    USER_AVATAR = ":material/person:"
    AI_AVATAR = ":material/smart_toy:"

    def render_answer(text):
        """Keep single line breaks (one line per item) when rendering Markdown."""
        st.markdown(re.sub(r"(?<!\n)\n(?!\n)", "  \n", text))

    def readable_name(stored_name):
        """Drop the random prefix added at upload time."""
        return re.sub(r"^[0-9a-f]{32}_", "", stored_name)

    def show_sources(sources):

        with st.expander(
            f":material/menu_book: View Sources ({len(sources)})"
        ):

            for source in sources:

                st.markdown(
                    f":material/description: "
                    f"**{readable_name(source['document'])}** "
                    f"— Page {source['page']}"
                )

    def show_evidence(evidence, verified=True, unverified=None):

        if not verified:

            st.warning(
                "Some values in this answer could not be verified "
                "in the document: " + ", ".join(unverified or [])
            )

        if evidence:

            with st.expander(
                f":material/format_quote: Evidence ({len(evidence)})"
            ):

                for item in evidence:

                    st.markdown(
                        f"**{readable_name(item['source'])}**, "
                        f"page {item['page']}"
                    )

                    st.caption(item["quote"])

    render_topbar()

    head_col, tool_col = st.columns([3, 2], vertical_alignment="bottom")

    with head_col:

        render_page_header(
            "AI Document Assistant",
            "Ask questions and discover insights from your PDF documents.",
            "chat"
        )

    with tool_col:

        pill_col, btn_col = st.columns([2, 1], vertical_alignment="center")

        pill_col.markdown(
            f'<div style="text-align:right;margin-bottom:24px;">'
            f'<span class="pill">{icon("chat", 13)} '
            f'{len(st.session_state.chat_history)} messages in this session'
            f'</span></div>',
            unsafe_allow_html=True
        )

        with btn_col:

            if st.button(
                "Clear Chat",
                key="clear_chat",
                use_container_width=True
            ):

                st.session_state.chat_history = []

                st.rerun()

    # ASK ABOUT (search scope)

    try:
        library = get_documents().get("documents", [])
        library_error = False

    except requests.exceptions.RequestException:
        library = []
        library_error = True

    stored_names = [item["filename"] for item in library]
    base_labels = {name: readable_name(name) for name in stored_names}

    label_counts = {}

    for label in base_labels.values():
        label_counts[label] = label_counts.get(label, 0) + 1

    # None means "all documents". Same file uploaded twice gets a short suffix.
    scope_labels = {None: "All documents"}

    for name, label in base_labels.items():
        scope_labels[name] = label if label_counts[label] == 1 else f"{label} ({name[:4]})"

    scope_options = [None] + stored_names
    saved_document = st.session_state.ask_document
    scope_reset = False

    if saved_document not in scope_options:

        scope_reset = saved_document is not None and not library_error
        saved_document = None

        if scope_reset:
            st.session_state.ask_document = None

    # New widget key whenever the document list changes, so a stale selection never lingers.
    scope_widget_key = f"ask_scope_{abs(hash(tuple(stored_names)))}"

    def save_scope(widget_key):
        st.session_state.ask_document = st.session_state[widget_key]

    scope_col, _ = st.columns([2, 3])

    scope_col.selectbox(
        "Ask about",
        scope_options,
        index=scope_options.index(saved_document),
        format_func=lambda name: scope_labels.get(name, "All documents"),
        key=scope_widget_key,
        on_change=save_scope,
        args=(scope_widget_key,),
        help="Search every document in your library, or only one of them."
    )

    if scope_reset:
        scope_col.caption(
            "The document you selected earlier is no longer in the library. "
            "Searching all documents."
        )

    if library_error:
        scope_col.caption("Could not load the document list.")

    selected_document = st.session_state.ask_document
    scope_label = scope_labels.get(selected_document, "All documents")



    # =====================================================
    # EMPTY CHAT
    # =====================================================

    if not st.session_state.chat_history:

        st.markdown(f"""
        <div class="empty-chat">
            <div class="hero-illus" style="display:inline-block;">
                {chat_logo_html()}
            </div>
            <div class="empty-chat-title">
                Chat with your documents
            </div>
        </div>
        """, unsafe_allow_html=True)


    # =====================================================
    # DISPLAY CHAT HISTORY
    # =====================================================

    for chat in st.session_state.chat_history:

        with st.chat_message("user", avatar=USER_AVATAR):

            st.markdown('<span class="user-msg"></span>', unsafe_allow_html=True)

            st.write(chat["question"])

        with st.chat_message("assistant", avatar=AI_AVATAR):

            render_answer(chat["answer"])

            show_evidence(
                chat.get("evidence", []),
                chat.get("verified", True),
                chat.get("unverified_values", [])
            )

            if chat.get("sources"):

                show_sources(chat["sources"])

            if chat.get("scope"):

                st.caption(f"Searched in: {chat['scope']}")


    # =====================================================
    # CHAT INPUT
    # =====================================================

    question = st.chat_input(
        "Ask something about your documents..."
    )

    if question:

        # DISPLAY USER QUESTION

        with st.chat_message("user", avatar=USER_AVATAR):

            st.markdown('<span class="user-msg"></span>', unsafe_allow_html=True)

            st.write(question)

        # GENERATE AI ANSWER

        with st.chat_message("assistant", avatar=AI_AVATAR):

            with st.spinner(
                "Searching documents and generating answer..."
            ):

                try:

                    result = ask_ai(question, selected_document)

                    answer = result["answer"]

                    sources = result.get("sources", [])

                    render_answer(answer)

                    show_evidence(
                        result.get("evidence", []),
                        result.get("verified", True),
                        result.get("unverified_values", [])
                    )

                    if sources:

                        show_sources(sources)

                    else:

                        st.caption(
                            "No document sources were returned."
                        )

                    st.caption(f"Searched in: {scope_label}")

                    # SAVE CHAT HISTORY

                    st.session_state.chat_history.append({
                        "question": question,
                        "answer": answer,
                        "sources": sources,
                        "evidence": result.get("evidence", []),
                        "verified": result.get("verified", True),
                        "unverified_values": result.get("unverified_values", []),
                        "scope": scope_label
                    })

                    st.rerun()

                except requests.exceptions.RequestException as error:

                    st.error(
                        f"AI request failed: {get_error_message(error)}"
                    )



# =====================================================
# 11. FOOTER
# =====================================================

check = icon("check", 13, 2.2)

st.markdown(f"""
<div class="app-footer">
    <div>DocuMind AI · AI-Powered Document Assistant · Version 2.0</div>
    <div class="footer-built">
        Built with
        <span>{check} Streamlit</span>
        <span>{check} FastAPI</span>
        <span>{check} Gemini</span>
        <span>{check} RAG</span>
    </div>
</div>
""", unsafe_allow_html=True)