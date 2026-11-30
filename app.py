"""LeafLens - tomato leaf image classifier (Streamlit front end).

Run:  streamlit run app.py
Theme: .streamlit/config.toml gives native widgets (tables, uploader, tabs) the matching light base.
"""
import hashlib
import html as _html
import math
from datetime import datetime
from io import BytesIO

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from PIL import Image

from src import config
from src.models import available_models
from src.predict import LeafLensPredictor

st.set_page_config(
    page_title="LeafLens | Tomato leaf scanner",
    page_icon="🌿",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# =========================================================
# DESIGN TOKENS + CSS  (professional theme)
#   Soft neutral-green page, deep forest-green hero and footer, white cards with fine borders.
#   Status colours carry meaning: green = healthy/confident, amber = blight, red = unsure/error.
#   Plus Jakarta Sans (headings) + Inter (text)
# =========================================================

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,500;0,600;0,700;1,500;1,600&family=DM+Sans:wght@400;500;600;700&family=Fraunces:ital,opsz,wght@0,9..144,500;0,9..144,600;0,9..144,700;1,9..144,400;1,9..144,500&family=Plus+Jakarta+Sans:wght@500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');

:root{
  --bg:#f5f5ed; --card:#fffefa; --ink:#203d2b; --muted:#596b5d; --dim:#879286;
  --line:#dfe7df; --line2:#c9d6cb;
  --green:#16a34a; --green-d:#0f6b35; --green-l:#e1f7e7; --mint:#a7f3c0; --lime:#d9f99d;
  --teal:#0d9488; --amber:#d97706; --red:#dc2626; --slate:#475569;
  --shadow:0 1px 2px rgba(15,36,24,.05), 0 10px 30px rgba(15,36,24,.06);
  --shadow-lg:0 2px 4px rgba(15,36,24,.06), 0 18px 44px rgba(15,36,24,.12);
  --head:'Plus Jakarta Sans','Inter',system-ui,sans-serif; --serif:'Fraunces',Georgia,serif; --sans:'Inter',system-ui,-apple-system,sans-serif;
}
html{ scroll-behavior:smooth; scroll-padding-top:20px; }
.stApp{
  background:
    radial-gradient(900px 460px at 88% -4%, rgba(34,197,94,.20), transparent 62%),
    radial-gradient(700px 460px at -6% 42%, rgba(16,185,129,.14), transparent 62%),
    radial-gradient(800px 520px at 60% 104%, rgba(132,204,22,.14), transparent 62%),
    var(--bg);
  color:var(--ink); font-family:var(--sans);
}
.block-container{ max-width:1240px; padding-top:1rem; padding-bottom:3rem; }
h1,h2,h3,h4,h5{ font-family:var(--head); color:var(--ink) !important; letter-spacing:-.01em; }
p,li,label,span,[data-testid="stMarkdownContainer"]{ color:inherit; }
a{ color:var(--green); }
#MainMenu, footer{ visibility:hidden; }
header[data-testid="stHeader"]{ background:transparent; }
[data-testid="stToolbar"], .stAppDeployButton, [data-testid="stDecoration"]{ display:none !important; }
::selection{ background:var(--green); color:#fff; }

@keyframes rise{ from{ opacity:0; transform:translateY(22px); } to{ opacity:1; transform:none; } }
@keyframes dropin{ from{ opacity:0; transform:translateY(-14px); } to{ opacity:1; transform:none; } }
@keyframes fadein{ from{ opacity:0; } to{ opacity:1; } }

/* ---------- top bar ---------- */
.nav{ position:relative; z-index:10; display:flex; align-items:center; justify-content:space-between; gap:18px; padding:12px 14px 12px 22px; margin-bottom:8px;
  background:rgba(255,255,255,.9); backdrop-filter:blur(8px); border:1px solid var(--line); border-radius:18px; box-shadow:var(--shadow); animation:dropin .7s cubic-bezier(.2,.8,.2,1) both; }
.brand{ display:flex; align-items:center; gap:11px; font-family:var(--head); font-weight:800; font-size:21px; letter-spacing:-.02em; color:var(--ink); }
.brand-mark{ width:32px; height:32px; position:relative; }
.brand-mark::before{ content:""; position:absolute; inset:3px; border-radius:2px 100% 2px 100%; background:linear-gradient(140deg,#4ade80,var(--green-d)); transform:rotate(-8deg); box-shadow:0 4px 12px rgba(22,163,74,.4); }
.brand-mark::after{ content:""; position:absolute; left:8px; bottom:8px; width:18px; height:2px; background:#fff; border-radius:2px; transform:rotate(-45deg); transform-origin:left; opacity:.75; }
.nav-links{ display:flex; gap:2px; flex-wrap:wrap; align-items:center; }
.nav-links a{ position:relative; color:var(--muted); text-decoration:none; font-size:14px; font-weight:600; padding:9px 15px; border-radius:10px; transition:background .2s,color .2s; }
.nav-links a:hover{ color:var(--green-d); background:var(--green-l); }
.nav-links a.cta{ background:linear-gradient(135deg,#22c55e,#15803d); color:#fff; margin-left:8px; box-shadow:0 6px 16px rgba(22,163,74,.38); }
.nav-links a.cta:hover{ background:linear-gradient(135deg,#16a34a,#0f6b35); color:#fff; transform:translateY(-1px); }

/* ---------- hero (deep green panel) ---------- */
div[data-testid="stHorizontalBlock"]:has(.hero){
  position:relative; overflow:hidden; z-index:1; margin-top:6px; padding:46px 46px 40px; border-radius:32px; box-shadow:0 30px 64px rgba(10,80,44,.32);
  background:
    url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200"><path d="M14 188C14 84 88 14 188 14c0 98-64 174-174 174z" fill="white" fill-opacity="0.07"/><path d="M14 188L150 52" stroke="white" stroke-opacity="0.14" stroke-width="3" fill="none"/></svg>') -70px calc(100% + 70px) / 380px no-repeat,
    url('data:image/svg+xml;utf8,<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 200"><path d="M186 12C186 116 112 186 12 186c0-98 64-174 174-174z" fill="white" fill-opacity="0.06"/><path d="M186 12L50 148" stroke="white" stroke-opacity="0.12" stroke-width="3" fill="none"/></svg>') 46% -90px / 300px no-repeat,
    radial-gradient(560px 340px at 6% -10%, rgba(190,242,100,.28), transparent 65%),
    radial-gradient(520px 380px at 100% 105%, rgba(16,185,129,.55), transparent 65%),
    linear-gradient(135deg,#0a4d2c 0%,#0f7a3e 48%,#16a34a 100%);
  animation:fadein .8s ease both;
}
div[data-testid="stHorizontalBlock"]:has(.hero)::before{ content:""; position:absolute; width:420px; height:420px; right:-120px; top:-160px; border-radius:50%; background:radial-gradient(circle,rgba(155,230,176,.20),transparent 68%); animation:drift 14s ease-in-out infinite alternate; pointer-events:none; }
div[data-testid="stHorizontalBlock"]:has(.hero) > div:nth-child(2){ padding-top:30px; }
@keyframes drift{ from{ transform:translate(0,0) scale(1); } to{ transform:translate(-50px,40px) scale(1.15); } }
.hero{ padding:4px 6px 4px 0; position:relative; }
.hero .eyebrow{ display:inline-flex; align-items:center; gap:10px; padding:7px 16px; border-radius:999px; background:rgba(255,255,255,.13); border:1px solid rgba(255,255,255,.26); color:#e4fbe9; font-family:var(--head); font-size:11.5px; font-weight:700; letter-spacing:.16em; text-transform:uppercase; margin-bottom:26px; animation:rise .7s .05s cubic-bezier(.2,.8,.2,1) both; }
.hero .eyebrow::before{ content:""; width:7px; height:7px; border-radius:50%; background:var(--lime); animation:beat 2s ease-out infinite; }
.hero .hero-t{ font-family:var(--serif); font-weight:600; font-size:clamp(32px,3.5vw,50px); line-height:1.1; letter-spacing:-.022em; margin:0 0 30px; color:#fff; font-optical-sizing:auto; text-shadow:0 2px 24px rgba(0,0,0,.16); animation:rise .8s .15s cubic-bezier(.2,.8,.2,1) both; }
.hero .hero-t span{ display:block; margin-top:6px; font-weight:400; font-style:italic; letter-spacing:-.012em;
  background:linear-gradient(95deg,#eaffc2 0%,#bef264 45%,#86efac 100%); -webkit-background-clip:text; background-clip:text; color:transparent; -webkit-text-fill-color:transparent; }
.hero .hero-t::after{ content:""; display:block; width:64px; height:3px; margin-top:24px; border-radius:3px; background:linear-gradient(90deg,#bef264,rgba(190,242,100,0)); }
.hero p{ max-width:480px; font-family:var(--sans); font-size:16.5px; font-weight:400; line-height:1.82; letter-spacing:.005em; color:#ffffff !important; -webkit-text-fill-color:#ffffff !important; text-shadow:0 1px 10px rgba(0,0,0,.22); margin:0 0 32px; animation:rise .8s .3s cubic-bezier(.2,.8,.2,1) both; }
.hero .btns{ animation:rise .8s .45s cubic-bezier(.2,.8,.2,1) both; }
.btn{ position:relative; overflow:hidden; display:inline-flex; align-items:center; gap:8px; padding:13px 24px; border-radius:12px; font-weight:700; font-size:15px; text-decoration:none !important; margin:0 12px 12px 0; transition:transform .25s, box-shadow .25s, background .25s, border-color .25s; }
.btn.primary{ background:#fff; color:var(--green-d) !important; box-shadow:0 10px 28px rgba(0,0,0,.22); }
.btn.primary::after{ content:""; position:absolute; top:0; left:-70%; width:50%; height:100%; background:linear-gradient(100deg,transparent,rgba(22,163,74,.18),transparent); transform:skewX(-20deg); transition:left .6s; }
.btn.primary:hover{ transform:translateY(-3px); box-shadow:0 14px 30px rgba(0,0,0,.28); }
.btn.primary:hover::after{ left:130%; }
.btn.ghost{ border:1.5px solid rgba(255,255,255,.4); color:#fff !important; background:transparent; }
.btn.ghost:hover{ background:rgba(255,255,255,.12); border-color:#fff; transform:translateY(-3px); }
.pills{ display:flex; flex-wrap:wrap; gap:8px; margin:6px 0 16px; animation:rise .8s .55s cubic-bezier(.2,.8,.2,1) both; }
.pills span{ padding:6px 12px; border-radius:999px; font-size:12.5px; font-weight:600; color:#e6f8ec; background:rgba(255,255,255,.10); border:1px solid rgba(255,255,255,.18); }
.hero-fine{ font-size:13px; color:rgba(255,255,255,.7); display:flex; align-items:center; gap:8px; animation:rise .8s .65s cubic-bezier(.2,.8,.2,1) both; }
.dot{ width:7px; height:7px; border-radius:50%; background:var(--mint); display:inline-block; animation:beat 2s ease-out infinite; }
@keyframes beat{ 0%{ box-shadow:0 0 0 0 rgba(155,230,176,.7); } 100%{ box-shadow:0 0 0 9px rgba(155,230,176,0); } }

/* ---------- ledger (stat cards) ---------- */
.ledger{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:18px; margin:28px 0 0; }
.ledger > div{ position:relative; padding:22px 24px 20px; border:1px solid var(--line); border-top:4px solid var(--green); border-radius:18px; background:var(--card); box-shadow:var(--shadow); transition:transform .25s, box-shadow .25s; }
.ledger > div:nth-child(2){ border-top-color:var(--teal); }
.ledger > div:nth-child(3){ border-top-color:var(--amber); }
.ledger > div:nth-child(4){ border-top-color:var(--slate); }
.ledger > div:hover{ transform:translateY(-5px); box-shadow:var(--shadow-lg); }
.ledger b{ display:block; font-family:var(--head); font-weight:800; font-size:38px; line-height:1; color:var(--ink); letter-spacing:-.03em; animation:rise .7s cubic-bezier(.2,.8,.2,1) both; }
.ledger span{ display:block; margin-top:12px; font-weight:700; font-size:14px; color:var(--ink); }
.ledger small{ display:block; margin-top:3px; font-size:13px; color:var(--muted); }

/* ---------- section heads ---------- */
.gap{ height:68px; }
.sec .sec-t{ font-family:var(--head); font-weight:800; font-size:clamp(24px,2.5vw,32px); line-height:1.15; letter-spacing:-.02em; margin:0 0 10px; color:var(--ink); border-left:5px solid var(--green); padding-left:14px; }
.sec p{ max-width:620px; color:var(--muted); font-size:15.5px; line-height:1.7; margin:0 0 6px 19px; }

/* ---------- panels ---------- */
div[data-testid="stVerticalBlockBorderWrapper"]{ border:1px solid var(--line) !important; border-radius:22px !important; background:var(--card); box-shadow:var(--shadow); padding:16px 14px 18px; transition:box-shadow .3s; }
div[data-testid="stVerticalBlockBorderWrapper"]:hover{ box-shadow:var(--shadow-lg); }
[data-testid="stFileUploaderDropzone"]{ background:var(--green-l) !important; border:1.5px dashed rgba(22,163,74,.5) !important; border-radius:16px !important; padding:26px !important; transition:background .25s,border-color .25s; }
[data-testid="stFileUploaderDropzone"]:hover{ background:#dcefe3 !important; border-color:var(--green) !important; }
[data-testid="stFileUploaderDropzone"] button{ background:var(--green) !important; color:#fff !important; border:0 !important; border-radius:10px !important; font-weight:700 !important; transition:background .2s, transform .2s; }
[data-testid="stFileUploaderDropzone"] button:hover{ background:var(--green-d) !important; transform:translateY(-1px); }
[data-testid="stFileUploaderDropzone"] small, [data-testid="stFileUploaderDropzone"] span{ color:var(--muted) !important; }
[data-testid="stFileUploaderDropzone"] button, [data-testid="stFileUploaderDropzone"] button *{ color:#fff !important; }
div.stButton > button{ background:#fff; color:var(--ink); border:1px solid var(--line2); border-radius:10px; padding:9px 20px; font-weight:600; transition:background .2s,border-color .2s,transform .2s; }
div.stButton > button:hover{ background:#fef2f2; border-color:var(--red); color:var(--red); transform:translateY(-1px); }
[data-testid="stSidebar"]{ background:#fff; border-right:1px solid var(--line); }
[data-testid="stSidebar"] *{ color:var(--ink); }
[data-testid="stAlert"]{ border-radius:14px; border:1px solid var(--line); }
details[data-testid="stExpander"]{ border:1px solid var(--line) !important; border-radius:14px !important; background:#fff; }
[data-testid="stTabs"]{ background:#fff; border:1px solid var(--line); border-radius:22px; box-shadow:var(--shadow); padding:8px 26px 24px; margin-top:8px; }
button[data-baseweb="tab"]{ font-family:var(--head); font-weight:600; font-size:15px; color:var(--muted); transition:color .2s; }
button[data-baseweb="tab"]:hover{ color:var(--green); }
button[data-baseweb="tab"][aria-selected="true"]{ color:var(--green-d); }
[data-baseweb="tab-highlight"]{ background-color:var(--green) !important; height:3px !important; border-radius:3px; }
[data-testid="stDataFrame"]{ border:1px solid var(--line); border-radius:16px; overflow:hidden; box-shadow:var(--shadow); }
[data-testid="stImage"] img{ border-radius:14px; border:1px solid var(--line); }
[data-testid="stSegmentedControl"] button, [data-testid="stSegmentedControl"] label{ font-weight:600; }

/* ---------- scan frame ---------- */
.scan{ position:relative; border-radius:18px; overflow:hidden; background:#f7faf7; border:1px solid var(--line2); box-shadow:var(--shadow); animation:fadein .6s ease both; }
.scan img{ display:block; width:100%; height:auto; max-height:520px; object-fit:contain; background:#f7faf7; }
.scan i{ position:absolute; width:26px; height:26px; border:3px solid var(--green); }
.scan i.tl{ top:12px; left:12px; border-right:0; border-bottom:0; border-radius:8px 0 0 0; }
.scan i.tr{ top:12px; right:12px; border-left:0; border-bottom:0; border-radius:0 8px 0 0; }
.scan i.bl{ bottom:12px; left:12px; border-right:0; border-top:0; border-radius:0 0 0 8px; }
.scan i.br{ bottom:12px; right:12px; border-left:0; border-top:0; border-radius:0 0 8px 0; }
.scan .sweep{ position:absolute; left:0; right:0; top:0; height:90px; background:linear-gradient(to bottom,transparent,rgba(22,163,74,.30)); border-bottom:2px solid var(--green); box-shadow:0 8px 26px rgba(22,163,74,.4); animation:sweep 1.5s ease-in-out 1 both; pointer-events:none; }
@keyframes sweep{ 0%{ transform:translateY(-100%); opacity:1; } 90%{ opacity:1; } 100%{ transform:translateY(calc(100% + 520px)); opacity:0; } }
.scan-meta{ margin-top:10px; font-size:13px; color:var(--muted); }

/* ---------- result card ---------- */
.result{ border:1px solid var(--line); border-left:5px solid var(--green); border-radius:20px; padding:24px; background:#fff; box-shadow:var(--shadow); animation:rise .7s cubic-bezier(.2,.8,.2,1) both; }
.result.warn{ border-left-color:var(--red); background:linear-gradient(165deg,#fff5f5,#fff); }
.result-top{ display:flex; gap:22px; align-items:center; }
@property --p{ syntax:'<number>'; inherits:false; initial-value:0; }
.ring{ --p:0; --c:var(--green); flex:none; width:118px; height:118px; border-radius:50%; display:grid; place-items:center;
  background:conic-gradient(var(--c) calc(var(--p) * 1%), #e6ede7 0);
  -webkit-mask:radial-gradient(farthest-side,transparent calc(100% - 12px),#000 calc(100% - 11px)); mask:radial-gradient(farthest-side,transparent calc(100% - 12px),#000 calc(100% - 11px));
  animation:fill 1.2s cubic-bezier(.2,.8,.2,1) .25s both; }
@keyframes fill{ from{ --p:0; } }
.ring-wrap{ position:relative; flex:none; width:118px; height:118px; }
.ring-wrap .ring{ position:absolute; inset:0; }
.ring-wrap b{ position:absolute; inset:0; display:flex; align-items:center; justify-content:center; font-family:var(--head); font-size:32px; font-weight:800; color:var(--ink); letter-spacing:-.02em; }
.ring-wrap b small{ font-size:15px; margin-left:2px; color:var(--muted); font-weight:700; }
.badge{ display:inline-block; padding:5px 12px; border-radius:999px; font-size:12px; font-weight:700; letter-spacing:.05em; text-transform:uppercase; background:var(--green-l); color:var(--green-d); border:1px solid rgba(22,163,74,.25); }
.result.warn .badge{ background:#fee2e2; color:#b91c1c; border-color:rgba(220,38,38,.3); }
.result-name{ font-family:var(--head); font-size:clamp(23px,2.3vw,30px); font-weight:800; letter-spacing:-.02em; line-height:1.15; margin:10px 0 6px; color:var(--ink); }
.result-sub{ margin:0; font-size:15px; line-height:1.6; color:var(--muted); }
.chips{ display:flex; flex-wrap:wrap; gap:8px; margin:20px 0 4px; }
.chip{ display:inline-flex; align-items:center; gap:7px; padding:6px 12px; border-radius:999px; font-size:12.5px; font-weight:600; border:1px solid var(--line); color:var(--muted); background:#fafcfa; }
.chip::before{ content:""; width:8px; height:8px; border-radius:50%; background:var(--green); }
.chip.bad{ color:#b91c1c; border-color:rgba(220,38,38,.35); background:#fff5f5; }
.chip.bad::before{ background:var(--red); }
.sub-h{ margin:24px 0 10px; font-size:14px; font-weight:700; color:var(--ink); }
.bar{ display:grid; grid-template-columns:150px 1fr 54px; gap:12px; align-items:center; margin:10px 0; font-size:14px; }
.bar .n{ color:var(--ink); font-weight:600; white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
.bar .t{ position:relative; height:10px; border-radius:999px; background:#e9efea; }
.bar .f{ position:absolute; inset:0 auto 0 0; border-radius:999px; background:var(--bc,var(--green)); animation:grow .9s cubic-bezier(.2,.8,.2,1) .3s both; }
.bar .k{ position:absolute; top:-4px; bottom:-4px; width:2px; background:var(--ink); opacity:.55; border-radius:2px; }
.bar .v{ text-align:right; color:var(--muted); font-weight:600; font-variant-numeric:tabular-nums; }
@keyframes grow{ from{ width:0; } }
.legend{ font-size:12.5px; color:var(--dim); margin-top:6px; }
.guide{ margin-top:18px; padding:16px 18px; border-radius:14px; background:var(--green-l); border:1px solid rgba(22,163,74,.2); font-size:14.5px; line-height:1.65; color:var(--ink); }
.guide b{ color:var(--green-d); }
.result.warn .guide{ background:#fef2f2; border-color:rgba(220,38,38,.25); }
.result.warn .guide b{ color:#b91c1c; }
.note{ margin-top:14px; font-size:13.5px; line-height:1.6; color:var(--muted); }
.note.w{ color:#b91c1c; }

/* ---------- empty state ---------- */
.empty{ border:1.5px dashed var(--line2); border-radius:18px; padding:26px; height:100%; background:#fafcfa; transition:border-color .3s, transform .3s, box-shadow .3s; }
.empty:hover{ border-color:var(--green); transform:translateY(-3px); box-shadow:var(--shadow); }
.empty .empty-t{ margin:0 0 8px; font-size:19px; color:var(--ink); font-family:var(--head); font-weight:700; }
.empty p{ margin:0 0 16px; color:var(--muted); font-size:15px; line-height:1.6; }
.tips{ list-style:none; margin:0; padding:0; }
.tips li{ position:relative; padding:11px 0 11px 38px; border-top:1px solid var(--line); font-size:15px; color:var(--ink); transition:padding-left .25s, color .25s; }
.tips li:hover{ padding-left:44px; color:var(--green-d); }
.tips li::before{ content:""; position:absolute; left:6px; top:13px; width:15px; height:8px; border-left:3px solid var(--green); border-bottom:3px solid var(--green); transform:rotate(-45deg) scale(.9); }

/* ---------- leaf library ---------- */
.swatch{ position:relative; width:min(100%,330px); aspect-ratio:1/1; margin:6px auto; border-radius:4% 96% 4% 96%/4% 96% 4% 96%; overflow:hidden; transform:rotate(-6deg); animation:float 7s ease-in-out infinite;
  background:radial-gradient(circle at 35% 30%,#58a24f,#2a6a3b 60%,#1d4d2c); box-shadow:0 26px 50px rgba(20,83,45,.30), inset 0 0 0 2px rgba(255,255,255,.10); }
@keyframes float{ 0%,100%{ transform:rotate(-6deg) translateY(0); } 50%{ transform:rotate(-4deg) translateY(-9px); } }
.swatch::before{ content:""; position:absolute; inset:0;
  background:
    linear-gradient(45deg,transparent 49.3%,rgba(235,255,215,.38) 49.7% 50.3%,transparent 50.7%),
    repeating-linear-gradient(-45deg,transparent 0 26px,rgba(235,255,215,.10) 27px 28px); }
.swatch.yellowish{ background:radial-gradient(circle at 35% 30%,#8bb84e,#4f8a3c 60%,#2a5f2f); }
.sp{ position:absolute; border-radius:50%; transform:translate(-50%,-50%); }
.sp.rings{ animation:none; mask:none; -webkit-mask:none; background:radial-gradient(circle,#3a2412 0 15%,#b98a3b 16% 25%,#4a2d16 26% 37%,#b98a3b 38% 47%,#3a2412 48% 56%,transparent 58%); box-shadow:0 0 0 9px rgba(232,200,70,.28); }
.sp.dot{ background:radial-gradient(circle,#ddd7c0 0 30%,#3d2c1d 37% 68%,transparent 72%); }
.fact{ margin:0 0 14px; padding:14px 18px; border:1px solid var(--line); border-left:4px solid var(--green); border-radius:14px; background:#fff; max-width:600px; transition:transform .25s, box-shadow .25s; }
.fact:nth-of-type(2){ border-left-color:var(--amber); } .fact:nth-of-type(3){ border-left-color:var(--teal); }
.fact:hover{ transform:translateX(5px); box-shadow:var(--shadow); }
.fact .fact-t{ margin:0 0 4px; font-size:12.5px; font-weight:700; letter-spacing:.07em; text-transform:uppercase; color:var(--green-d); }
.fact p{ margin:0; font-size:15px; line-height:1.65; color:var(--ink); }
.lib-title{ font-family:var(--head); font-size:clamp(24px,2.4vw,30px); font-weight:800; letter-spacing:-.02em; margin:6px 0 16px; color:var(--ink); }

/* ---------- model comparison ---------- */
.cmp{ display:grid; grid-template-columns:repeat(auto-fit,minmax(280px,1fr)); gap:20px; }
.cmp > div{ border:1px solid var(--line); border-top:4px solid var(--amber); border-radius:18px; padding:20px 24px; background:#fff; box-shadow:var(--shadow); transition:transform .25s, box-shadow .25s; }
.cmp > div:nth-child(2){ border-top-color:var(--green); }
.cmp > div:hover{ transform:translateY(-4px); box-shadow:var(--shadow-lg); }
.cmp .cmp-t{ margin:0 0 14px; font-family:var(--head); font-size:16px; font-weight:700; color:var(--ink); }
.cmp .bar{ grid-template-columns:110px 1fr 60px; }
.verdict{ margin:22px 0 22px; font-size:15px; color:var(--muted); line-height:1.65; max-width:680px; }
.verdict b{ color:var(--green-d); }

/* ---------- footer ---------- */
.foot{ position:relative; overflow:hidden; margin-top:70px; padding:34px 38px; border-radius:26px; background:radial-gradient(420px 260px at 100% 0, rgba(155,230,176,.22), transparent 65%), linear-gradient(130deg,#0a4d2c,#0f7a3e 55%,#16a34a); box-shadow:0 22px 50px rgba(10,80,44,.28);
  display:flex; justify-content:space-between; gap:20px; flex-wrap:wrap; align-items:flex-end; }
.foot .brand{ font-size:26px; color:#fff; }
.foot .brand-mark::before{ background:linear-gradient(140deg,#c8f5d4,#5ed38a); box-shadow:none; }
.foot p{ margin:10px 0 0; color:rgba(255,255,255,.8); font-size:15px; line-height:1.6; max-width:430px; }
.foot small{ color:rgba(255,255,255,.7); font-size:13px; }

/* ---------- scroll reveal (Chrome / Edge) ---------- */
@supports (animation-timeline: view()){
  .sec, .ledger > div, .cmp > div, .foot, .empty, .verdict, .fact,
  div[data-testid="stVerticalBlockBorderWrapper"], [data-testid="stDataFrame"], [data-testid="stTabs"]{
    animation:rise linear both; animation-timeline:view(); animation-range:entry 0% entry 35%;
  }
}

@media (max-width:850px){
  .nav{ flex-direction:column; align-items:flex-start; }
  div[data-testid="stHorizontalBlock"]:has(.hero){ padding:28px 22px; }
  .result-top{ flex-direction:column; align-items:flex-start; }
  .bar{ grid-template-columns:110px 1fr 48px; }
  .foot{ padding:26px; }
}
@media (prefers-reduced-motion:reduce){
  *{ animation:none !important; transition:none !important; }
  .scan .sweep{ display:none; } html{ scroll-behavior:auto; }
}

/* ---------- accessibility: enforce readable contrast ---------- */
.stApp, .stApp p, .stApp li, .stApp label, .stApp small,
[data-testid="stMarkdownContainer"] p, [data-testid="stMarkdownContainer"] li,
[data-testid="stCaptionContainer"], [data-testid="stWidgetLabel"] p,
[data-testid="stFileUploaderDropzone"] div, [data-testid="stFileUploaderDropzone"] small {
  color:#20372a !important;
}
.sec .sec-t, .lib-title, .fact .fact-t, .fact p, .empty .empty-t, .empty p,
.verdict, .cmp .cmp-t, .bar .n, .bar .v { color:#20372a !important; }
button[data-baseweb="tab"] { color:#42594a !important; opacity:1 !important; }
button[data-baseweb="tab"][aria-selected="true"] { color:#176238 !important; }
[data-testid="stTabs"] [data-testid="stMarkdownContainer"] p,
[data-testid="stTabs"] [data-testid="stMarkdownContainer"] li { color:#20372a !important; }
.stCaption, [data-testid="stCaptionContainer"] p { color:#52685a !important; }

/* ---------- about: editorial project story ---------- */
.about-intro{position:relative;overflow:hidden;padding:34px 38px;margin:8px 0 18px;border:1px solid #d7e4d8;border-radius:22px;background:linear-gradient(120deg,#ffffff 0%,#f4faf3 72%,#eaf4e9 100%);box-shadow:var(--shadow)}
.about-intro:after{content:"";position:absolute;right:-55px;top:-95px;width:260px;height:260px;border:1px solid rgba(37,105,59,.13);border-radius:50%;box-shadow:0 0 0 24px rgba(37,105,59,.035),0 0 0 50px rgba(37,105,59,.025)}
.about-kicker{font-size:10px;font-weight:800;letter-spacing:.2em;color:#477454;margin-bottom:12px}
.about-head{position:relative;z-index:1;max-width:720px;font-family:var(--serif);font-size:clamp(28px,3.3vw,43px);line-height:1.12;color:#173d27;letter-spacing:-.025em}
.about-intro p{position:relative;z-index:1;max-width:760px;margin:14px 0 0;color:#4c6253!important;font-size:15px;line-height:1.8}
.about-grid{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:15px;margin:16px 0}
.about-card{position:relative;min-height:205px;padding:23px 22px;border:1px solid #dce7dd;border-radius:17px;background:#fff;box-shadow:0 8px 25px rgba(22,59,34,.045);transition:transform .25s,box-shadow .25s}
.about-card:hover{transform:translateY(-4px);box-shadow:var(--shadow)}
.about-num{display:inline-flex;align-items:center;justify-content:center;width:31px;height:31px;border-radius:50%;background:#e7f1e5;color:#2e6940;font-size:11px;font-weight:800;letter-spacing:.06em}
.about-card-title{margin:17px 0 7px;font-family:var(--head);font-size:18px;font-weight:800;color:#1b3b28}
.about-card p{margin:0;color:#53685a!important;font-size:13.5px;line-height:1.75}
.about-bottom{display:grid;grid-template-columns:1fr 1fr;gap:15px;margin:16px 0}
.about-tech,.about-scope{padding:22px 24px;border:1px solid #dce7dd;border-radius:17px;background:#f8fbf7}
.tech-tags{display:flex;flex-wrap:wrap;gap:8px;margin-top:10px}
.tech-tags span{padding:7px 11px;border:1px solid #d7e4d8;border-radius:4px;background:#fff;color:#31583b;font-size:12px;font-weight:700}
.about-scope p{margin:0;color:#4c6253!important;font-size:13.5px;line-height:1.75}
.about-note{display:flex;align-items:flex-start;gap:14px;padding:17px 21px;margin-top:16px;border-left:3px solid #71966e;border-radius:5px;background:#edf4eb}
.about-note p{margin:0;color:#405847!important;font-size:13px;line-height:1.7}
.about-note b{color:#214d30}
.about-leaf{color:#64885e;font-size:20px;line-height:1}
@media(max-width:850px){.about-grid{grid-template-columns:1fr}.about-bottom{grid-template-columns:1fr}.about-intro{padding:25px 23px}}

/* ---------- airy botanical editorial hero ---------- */
.hero-wrap{
  position:relative; isolation:isolate; overflow:visible; margin:0 !important;
  padding:0 8px 20px !important; border:0; border-radius:0; box-shadow:none;
  background:transparent;
}
.hero-wrap:before,.hero-wrap:after{display:none}
.hero-center{max-width:790px;margin:0 auto;text-align:center;position:relative;z-index:2;padding:0 !important}
.hero-center .eyebrow{
  justify-content:center;margin-bottom:22px;padding:8px 15px;border-radius:999px;
  background:#e7eee3;border:1px solid #d6e2d1;color:#52704e;
  font-family:var(--sans);font-size:10px;font-weight:700;letter-spacing:.19em;
}
.hero-center .eyebrow:before{background:#7f9c70;box-shadow:0 0 0 4px rgba(127,156,112,.14)}
.hero-center .hero-t{
  font-family:'Cormorant Garamond',Georgia,serif!important;
  font-size:clamp(54px,6.3vw,82px);font-weight:600;line-height:.99;
  letter-spacing:-.035em;margin:0 auto 18px;max-width:850px;color:#203d2b!important;
  text-shadow:none;animation:rise .8s .15s both;
}
.hero-center .hero-t span{
  display:block;margin-top:8px;font-family:'Cormorant Garamond',Georgia,serif;
  font-weight:500;font-style:italic;letter-spacing:-.015em;
  color:#7b956d!important;-webkit-text-fill-color:#7b956d!important;
  background:none;
}
.hero-center .hero-t:after{
  content:"";display:block;width:54px;height:1px;margin:22px auto 0;
  border-radius:0;background:#a9b99a;
}
.hero-center p{
  max-width:610px;margin:0 auto 26px;font-family:var(--sans);
  font-size:15px;font-weight:400;line-height:1.9;letter-spacing:.005em;
  color:#536457!important;-webkit-text-fill-color:#536457!important;text-shadow:none;
}
.hero-center .btns{display:flex;justify-content:center;gap:11px;flex-wrap:wrap}
.hero-center .btn{font-family:var(--sans);font-size:13px;font-weight:700;padding:14px 25px;border-radius:4px;margin:0 0 8px}
.hero-center .btn.primary{background:#31583c;color:#fff!important;box-shadow:0 8px 20px rgba(49,88,60,.16)}
.hero-center .btn.primary:hover{background:#24482f;box-shadow:0 12px 24px rgba(49,88,60,.2)}
.hero-center .btn.ghost{background:rgba(255,255,255,.38);border:1px solid #b9c8b4;color:#385740!important}
.hero-center .btn.ghost:hover{background:#e9f0e5;border-color:#819a78}
.hero-center .pills{justify-content:center;margin-top:20px;gap:8px}
.hero-center .pills span{background:rgba(255,255,255,.48);border:1px solid #e0e7dc;color:#60715f;border-radius:3px;font-size:10px;font-weight:600;letter-spacing:.035em;padding:7px 11px}
.hero-center .hero-fine{justify-content:center;margin-top:10px;color:#7c8b7d;font-size:11px}
.hero-center .dot{background:#8ba47c;animation:none}
.hero-side-art{position:relative;z-index:1;display:flex;align-items:center;justify-content:center;min-height:340px}
.hero-side-art iframe{display:block!important;border:0!important;max-width:100%}
.hero-side-art.left{transform:rotate(-5deg) scale(1.08);transform-origin:center}
.hero-side-art.right{transform:rotate(5deg) scale(1.08);transform-origin:center}
@media(max-width:900px){
 .hero-side-art{min-height:145px;height:145px}
 .hero-side-art.left{order:2;transform:rotate(-3deg) scale(.78)}
 .hero-center{order:1}
 .hero-side-art.right{order:3;transform:rotate(3deg) scale(.78)}
 .hero-side-art iframe{max-height:145px}
 .hero-wrap{padding:22px 10px 18px}
 .hero-center .hero-t{font-size:clamp(48px,8vw,68px)}
}
@media(max-width:520px){
 .hero-side-art{min-height:95px;height:95px}
 .hero-side-art.left,.hero-side-art.right{transform:scale(.62)}
 .hero-center .hero-t{font-size:48px}
 .hero-center p{font-size:14px;padding:0 8px}
 .hero-center .btn{margin:0 0 8px}
}


/* ---------- precise navigation-to-hero spacing ---------- */
.block-container{padding-top:.35rem !important}
.nav{margin-bottom:0 !important}
div[data-testid="stHorizontalBlock"]:has(.hero-side-art),
div[data-testid="stHorizontalBlock"]:has(.hero-center){
  margin-top:0 !important;
  padding-top:0 !important;
}
.hero-wrap{margin-top:0 !important;padding-top:0 !important}
.hero-center{padding-top:0 !important}

"""
st.markdown(CSS, unsafe_allow_html=True)


# =========================================================
# CONTENT
# =========================================================

DISEASES = {
    "tomato_healthy": {
        "name": "Healthy tomato leaf",
        "short": "Healthy",
        "color": "#3aa655",
        "swatch": "healthy",
        "description": "The photo matches the healthy tomato leaf category.",
        "symptoms": "Even green tissue with clear veins and no repeating spots, rings or yellow patches.",
        "guidance": "Keep checking the plant regularly and keep growing conditions steady.",
    },
    "tomato_early_blight": {
        "name": "Early blight",
        "short": "Early blight",
        "color": "#d99a1f",
        "swatch": "early_blight",
        "description": "Early blight is commonly linked to Alternaria fungi and tends to start on older leaves.",
        "symptoms": "Brown spots with ring-like bands, often ringed by yellow tissue.",
        "guidance": "Watch the affected leaves, avoid wetting foliage when you can, and ask a local agriculture officer.",
    },
    "tomato_septoria_leaf_spot": {
        "name": "Septoria leaf spot",
        "short": "Septoria",
        "color": "#e5533d",
        "swatch": "septoria",
        "description": "Septoria leaf spot is linked to the fungus Septoria lycopersici.",
        "symptoms": "Many small round spots with pale grey centres and darker edges.",
        "guidance": "Watch for spreading spots, water at the base instead of overhead, and ask a local agriculture expert.",
    },
}

FALLBACK_COLORS = ["#3aa655", "#e8b04a", "#ef5b43", "#6fc3d9", "#c79bf2"]


def disease_info(label):
    if label in DISEASES:
        return DISEASES[label]
    nice = str(label).replace("_", " ").replace("tomato ", "").strip().capitalize()
    return {
        "name": nice, "short": nice, "color": "#3aa655", "swatch": "healthy",
        "description": "A category the model was trained on.",
        "symptoms": "See the dataset description for this category.",
        "guidance": "Ask a local agriculture expert before acting on any result.",
    }


# =========================================================
# HELPERS
# =========================================================

def H(markup: str):
    """Render HTML through st.markdown. Blank lines and indentation would turn parts of the
    markup into Markdown code blocks, so strip them first."""
    clean = "\n".join(line.strip() for line in markup.splitlines() if line.strip())
    st.markdown(clean, unsafe_allow_html=True)


def esc(x):
    return _html.escape(str(x))


def pct_text(value):
    try:
        return f"{float(value):.1%}"
    except (TypeError, ValueError):
        return "n/a"


def show_df(df):
    try:
        st.dataframe(df, width="stretch", hide_index=True)
    except TypeError:  # older Streamlit
        st.dataframe(df, use_container_width=True, hide_index=True)


def section(title, copy, anchor=None, gap=True):
    if gap:
        H(f'<div class="gap"></div>')
    if anchor:
        H(f'<div id="{anchor}"></div>')
    H(f'<div class="sec"><div class="sec-t">{title}</div><p>{copy}</p></div>')


def data_uri(img, max_side=1000):
    im = img.copy()
    im.thumbnail((max_side, max_side))
    buf = BytesIO()
    im.save(buf, "JPEG", quality=88)
    import base64
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def read_csv_row(path, **where):
    if path.exists():
        df = pd.read_csv(path)
        for k, v in where.items():
            if k not in df.columns:
                return None
            df = df[df[k] == v]
        return None if df.empty else df.iloc[0]
    return None


def test_count():
    row = read_csv_row(config.RESULTS_DIR / "baseline_results.csv", partition="test", subset="all")
    return int(row["n"]) if row is not None and "n" in row else 0


def dataset_count():
    return len(pd.read_csv(config.MANIFEST_CSV)) if config.MANIFEST_CSV.exists() else 0


# =========================================================
# ART: hero specimen scanner (inline SVG inside an isolated frame)
# =========================================================

def _leaflet(L=210, W=66, n=56, lobes=7, amp=0.08):
    top, bot = [], []
    for i in range(n + 1):
        u = i / n
        w = W * math.sin(math.pi * u ** 0.72) * (1 + amp * math.sin(u * math.pi * 2 * lobes))
        top.append((u * L, -w))
        bot.append((u * L, w))
    outline = "M" + " L".join(f"{x:.1f} {y:.1f}" for x, y in top + bot[::-1]) + "Z"
    veins = [f"M0 0 L{L * 0.97:.1f} 0"]
    for k in range(1, 7):
        u = k / 7.2
        w = W * math.sin(math.pi * u ** 0.72) * 0.78
        for s in (-1, 1):
            veins.append(f"M{u * L:.1f} 0 Q{u * L + 22:.1f} {s * w * 0.35:.1f} {u * L + 52:.1f} {s * w:.1f}")
    return outline, " ".join(veins)


def _abs(base, angle, s, lx, ly):
    a = math.radians(angle)
    x, y = lx * s, ly * s
    return base[0] + x * math.cos(a) - y * math.sin(a), base[1] + x * math.sin(a) + y * math.cos(a)


def hero_leaf_art(side="left"):
    """Decorative botanical tomato-leaf illustration for the centered landing hero."""
    flip = "translate(320 0) scale(-1 1)" if side == "right" else ""
    return f"""<!doctype html><html><head><meta charset='utf-8'><style>
html,body{{margin:0;background:transparent;overflow:hidden}}svg{{width:100%;height:auto;display:block;max-width:260px;margin:auto}}
.leaf{{transform-box:fill-box;transform-origin:50% 90%;animation:sway 7s ease-in-out infinite}}
.leaf.two{{animation-delay:-2.8s;animation-duration:8.5s}}.leaf.three{{animation-delay:-4s;animation-duration:9s}}
@keyframes sway{{0%,100%{{transform:rotate(-2deg)}}50%{{transform:rotate(2deg)}}}}
@media(prefers-reduced-motion:reduce){{*{{animation:none!important}}}}
</style></head><body><svg viewBox='0 0 320 330' xmlns='http://www.w3.org/2000/svg' role='img' aria-label='Decorative tomato leaves'>
<defs>
 <linearGradient id='g' x1='0' y1='0' x2='1' y2='1'><stop stop-color='#b9d99a'/><stop offset='.48' stop-color='#5d9c60'/><stop offset='1' stop-color='#23613c'/></linearGradient>
 <linearGradient id='g2' x1='0' y1='0' x2='1' y2='1'><stop stop-color='#d0e4ae'/><stop offset='1' stop-color='#548b58'/></linearGradient>
 <filter id='sh' x='-40%' y='-40%' width='180%' height='180%'><feGaussianBlur stdDeviation='7'/></filter>
</defs>
<g opacity='.16' filter='url(#sh)'><ellipse cx='160' cy='286' rx='95' ry='16' fill='#001d10'/></g>
<g transform='{flip}'>
 <path d='M159 292 Q160 184 164 47' stroke='#b5d39a' stroke-width='5' fill='none' stroke-linecap='round'/>
 <g class='leaf'>
  <path d='M163 208 C126 201 109 179 118 151 C89 146 84 119 106 100 C95 72 117 52 141 67 C156 40 181 53 179 82 C204 65 224 84 209 108 C236 119 231 146 206 158 C213 185 188 207 163 208Z' fill='url(#g)' stroke='#d5e8bd' stroke-opacity='.48' stroke-width='1.5'/>
  <path d='M163 205 Q160 137 164 49 M163 178 Q134 142 108 107 M164 160 Q192 126 216 111 M162 142 Q143 108 140 69 M164 124 Q184 98 204 88' stroke='#e2efc9' stroke-opacity='.62' stroke-width='2' fill='none'/>
  <path d='M163 178 Q137 158 126 154 M164 160 Q190 145 202 142 M163 139 Q148 119 130 108' stroke='#e2efc9' stroke-opacity='.42' stroke-width='1.2' fill='none'/>
 </g>
 <g class='leaf two'>
  <path d='M159 255 C119 253 92 231 101 203 C74 190 80 164 104 151 C103 123 130 115 149 135 C171 116 195 131 185 156 C211 170 203 195 180 207 C182 234 166 252 159 255Z' fill='url(#g2)' stroke='#d5e8bd' stroke-opacity='.42' stroke-width='1.4'/>
  <path d='M160 253 Q149 194 149 136 M157 224 Q126 195 105 161 M155 207 Q181 181 195 165' stroke='#eaf2d5' stroke-opacity='.58' stroke-width='1.8' fill='none'/>
 </g>
 <g class='leaf three'>
  <path d='M164 110 C135 99 131 78 148 62 C145 39 166 28 181 43 C202 30 220 46 209 66 C224 85 207 104 187 99Z' fill='url(#g2)' stroke='#d5e8bd' stroke-opacity='.4' stroke-width='1.3'/>
  <path d='M164 109 Q171 70 181 43 M169 91 Q151 73 148 62 M174 81 Q198 65 209 66' stroke='#eaf2d5' stroke-opacity='.6' stroke-width='1.6' fill='none'/>
 </g>
 <path d='M160 291 Q145 306 132 311 M160 291 Q177 307 192 310' stroke='#a6c58a' stroke-width='2.2' fill='none' stroke-linecap='round'/>
</g>
<circle cx='258' cy='75' r='3' fill='#d8edb8' opacity='.8'/><circle cx='58' cy='205' r='2' fill='#d8edb8' opacity='.7'/>
</svg></body></html>"""


def hero_art():
    outline, veins = _leaflet()
    parts = [((260, 232), -90, 1.0), ((260, 312), -150, 0.88), ((260, 312), -30, 0.88),
             ((260, 386), -160, 0.68), ((260, 386), -20, 0.68), ((260, 440), -168, 0.46), ((260, 440), -12, 0.46)]
    uses = "".join(f'<use href="#leaflet" transform="translate({b[0]} {b[1]}) rotate({a}) scale({s})"/>' for b, a, s in parts)
    # three "findings" the scan line reveals: (leaflet index, local x, local y, label, side)
    marks = [(0, 128, 16, "Spot check", 1), (2, 120, -18, "Vein pattern", 1), (1, 104, 20, "Leaf edge", -1)]
    mk_html, mk_css = "", ""
    for i, (pi, lx, ly, label, side) in enumerate(marks):
        b, a, s = parts[pi]
        x, y = _abs(b, a, s, lx, ly)
        lx2 = x + side * 62
        anchor = "start" if side > 0 else "end"
        frac = max(0.05, min(0.82, (y - 40) / 470 * 0.86))
        mk_css += f"@keyframes m{i}{{0%,{frac * 100:.0f}%{{opacity:0}}{frac * 100 + 4:.0f}%,88%{{opacity:1}}100%{{opacity:0}}}}.m{i}{{animation:m{i} 7s linear infinite}}"
        mk_html += (f'<g class="mk m{i}"><circle cx="{x:.0f}" cy="{y:.0f}" r="13" class="ping"/>'
                    f'<circle cx="{x:.0f}" cy="{y:.0f}" r="5" fill="#16a34a" stroke="#fff" stroke-width="2"/>'
                    f'<path d="M{x:.0f} {y:.0f} L{lx2:.0f} {y - 22:.0f}" stroke="#16a34a" stroke-width="1.6" fill="none"/>'
                    f'<text x="{lx2 + side * 6:.0f}" y="{y - 18:.0f}" text-anchor="{anchor}">{label}</text></g>')
    return f"""<!doctype html><html><head><meta charset="utf-8"><style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@700&display=swap');
html,body{{margin:0;background:transparent;overflow:hidden}}
svg{{width:100%;height:auto;display:block;max-width:500px;margin:0 auto}}
text{{font:700 13px 'Plus Jakarta Sans',system-ui,sans-serif;fill:#0f2418;paint-order:stroke;stroke:#fff;stroke-width:5px;stroke-linejoin:round}}
.sweep{{animation:sweep 7s linear infinite}}
@keyframes sweep{{0%{{transform:translateY(0);opacity:0}}4%{{opacity:1}}88%{{transform:translateY(440px);opacity:1}}100%{{transform:translateY(440px);opacity:0}}}}
.ping{{fill:none;stroke:#16a34a;stroke-width:2;transform-box:fill-box;transform-origin:center;animation:ping 1.6s ease-out infinite}}
@keyframes ping{{from{{transform:scale(.5);opacity:1}}to{{transform:scale(1.7);opacity:0}}}}
.plant{{animation:sway 9s ease-in-out infinite;transform-origin:260px 500px}}
@keyframes sway{{0%,100%{{transform:rotate(-.8deg)}}50%{{transform:rotate(.8deg)}}}}
{mk_css}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}.mk{{opacity:1}}.sweep{{display:none}}}}
</style></head><body>
<svg viewBox="0 0 520 540" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="A tomato leaf being scanned">
<defs>
 <radialGradient id="lf" cx="30%" cy="25%" r="90%"><stop offset="0" stop-color="#86e06a"/><stop offset=".55" stop-color="#2f9a4e"/><stop offset="1" stop-color="#14612f"/></radialGradient>
 <linearGradient id="band" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#8bd45a" stop-opacity="0"/><stop offset="1" stop-color="#16a34a" stop-opacity=".30"/></linearGradient>
 <pattern id="dots" width="22" height="22" patternUnits="userSpaceOnUse"><circle cx="2" cy="2" r="1.2" fill="#16a34a" opacity=".2"/></pattern>
 <filter id="glow" x="-20%" y="-20%" width="140%" height="140%"><feGaussianBlur stdDeviation="9" result="b"/><feMerge><feMergeNode in="b"/><feMergeNode in="SourceGraphic"/></feMerge></filter>
 <g id="leaflet"><path d="{outline}" fill="url(#lf)" stroke="rgba(20,83,45,.5)" stroke-width="1.6"/><path d="{veins}" fill="none" stroke="rgba(235,255,215,.34)" stroke-width="1.5" stroke-linecap="round"/></g>
</defs>
<rect x="14" y="14" width="492" height="512" rx="28" fill="#ffffff" stroke="#dfe7df" stroke-width="1.5"/>
<rect x="14" y="14" width="492" height="512" rx="28" fill="url(#dots)"/>
<g stroke="#16a34a" stroke-width="4" fill="none" stroke-linecap="round" filter="url(#glow)">
 <path d="M34 78V44a10 10 0 0 1 10-10h34"/><path d="M486 78V44a10 10 0 0 0-10-10h-34"/>
 <path d="M34 462v34a10 10 0 0 0 10 10h34"/><path d="M486 462v34a10 10 0 0 1-10 10h-34"/>
</g>
<g class="plant"><path d="M260 505 L260 235" stroke="#2f7d44" stroke-width="7" stroke-linecap="round"/>{uses}</g>
<g class="sweep"><rect x="22" y="22" width="476" height="80" fill="url(#band)"/><rect x="22" y="100" width="476" height="3" rx="1.5" fill="#16a34a" filter="url(#glow)"/></g>
{mk_html}
</svg></body></html>"""


def swatch(kind):
    spots = ""
    if kind == "early_blight":
        for x, y, s in [(34, 62, 62), (62, 40, 46), (50, 30, 34), (70, 68, 54), (28, 38, 38)]:
            spots += f'<div class="sp rings" style="left:{x}%;top:{y}%;width:{s}px;height:{s}px"></div>'
    elif kind == "septoria":
        import random
        rnd = random.Random(7)
        for _ in range(34):
            s = rnd.randint(9, 17)
            spots += f'<div class="sp dot" style="left:{rnd.randint(14, 86)}%;top:{rnd.randint(14, 86)}%;width:{s}px;height:{s}px"></div>'
    cls = "swatch yellowish" if kind == "early_blight" else "swatch"
    return f'<div class="{cls}">{spots}</div>'


# =========================================================
# HTML BUILDERS (results)
# =========================================================

def quality_chips(result):
    q = result.get("quality") or {}
    flags = set(q.get("flags", []))
    items = [
        ("Focus", "blurry" in flags, "Blurry", "Sharp"),
        ("Light", bool(flags & {"too_dark", "too_bright"}), "Too dark" if "too_dark" in flags else "Over-exposed", "Even"),
        ("Contrast", "low_contrast" in flags, "Washed out", "Good"),
    ]
    if "small_image" in flags:
        items.append(("Size", True, "Low resolution", ""))
    return '<div class="chips">' + "".join(
        f'<span class="chip{" bad" if bad else ""}">{lab}: {bad_t if bad else ok_t}</span>' for lab, bad, bad_t, ok_t in items
    ) + "</div>"


def prob_bars(probs, threshold):
    rows = ""
    for key, p in sorted(probs.items(), key=lambda kv: -kv[1]):
        info = disease_info(key)
        rows += (f'<div class="bar"><span class="n">{esc(info["short"])}</span>'
                 f'<span class="t"><span class="f" style="width:{p * 100:.1f}%;--bc:{info["color"]}"></span>'
                 f'<span class="k" style="left:{threshold * 100:.0f}%"></span></span>'
                 f'<span class="v">{p:.0%}</span></div>')
    return (f'<div class="sub-h">How the model split its vote</div>{rows}'
            f'<div class="legend">The vertical tick marks the confidence needed to answer ({threshold:.0%}).</div>')


def result_card(result, threshold):
    status = result.get("status")
    if status == "error":
        msg = (result.get("warnings") or ["This image could not be processed."])[0]
        return (f'<div class="result warn"><span class="badge">Could not read</span>'
                f'<div class="result-name">That file did not open as an image</div>'
                f'<p class="result-sub">{esc(msg)} Try a JPG or PNG photo.</p></div>')
    conf = float(result.get("confidence", 0))
    abstained = status == "abstained"
    key = result.get("best_guess") if abstained else result.get("label")
    info = disease_info(key)
    color = "#e5533d" if abstained else info["color"]
    if abstained:
        why = "; ".join(map(str, result.get("abstain_reasons", []))) or "low confidence"
        title, badge = "LeafLens is not sure", "Not sure"
        sub = f"It will not guess. Reason: {esc(why)}. Closest category: {esc(info['name'])} at {conf:.0%}."
        guide = ("<b>Try again</b> with one leaf filling the frame, daylight, and a plain background. "
                 "A clear photo gives the model something to work with.")
    else:
        title, badge = esc(info["name"]), "Prediction"
        sub = esc(info["description"])
        guide = f"<b>What to do</b> {esc(info['guidance'])}"
    warns = "".join(f'<div class="note w">{esc(w)}</div>' for w in result.get("warnings", []))
    return f"""<div class="result{' warn' if abstained else ''}">
<div class="result-top">
<div class="ring-wrap"><div class="ring" style="--p:{conf * 100:.1f};--c:{color}"></div><b>{conf * 100:.0f}<small>%</small></b></div>
<div><span class="badge">{badge}</span><div class="result-name">{title}</div><p class="result-sub">{sub}</p></div>
</div>
{quality_chips(result)}{warns}
{prob_bars(result.get("probabilities", {}), threshold) if result.get("probabilities") else ""}
<div class="guide">{guide}</div>
<div class="note">Visual classification only. This is not a confirmed diagnosis.</div>
</div>"""


def compare_html(metrics):
    colors = {"Random Forest": "#d99a1f", "MobileNetV2": "#3aa655"}
    blocks = ""
    for col, title in [("accuracy", "Accuracy"), ("macro_f1", "Macro-F1 (average over classes)")]:
        if col not in metrics.columns:
            continue
        rows = "".join(
            f'<div class="bar"><span class="n">{esc(r["model"])}</span><span class="t"><span class="f" style="width:{float(r[col]) * 100:.1f}%;--bc:{colors.get(r["model"], "#3aa655")}"></span></span>'
            f'<span class="v">{float(r[col]):.1%}</span></div>' for _, r in metrics.iterrows())
        blocks += f'<div><div class="cmp-t">{title}</div>{rows}</div>'
    return f'<div class="cmp">{blocks}</div>'


# =========================================================
# MODEL SETUP + SIDEBAR
# =========================================================

MODEL_NAMES = {"baseline": "Random Forest", "transfer": "MobileNetV2"}

models = available_models()
if not models:
    st.error("No trained model found in the models folder. Train one first (see README).")
    st.stop()


@st.cache_resource
def get_predictor(name):
    return LeafLensPredictor(name)


st.session_state.setdefault("history", [])
st.session_state.setdefault("processed_uploads", set())
default_model = "transfer" if "transfer" in models else models[0]
model_choice = st.session_state.get("model_choice") or default_model
if model_choice not in models:
    model_choice = default_model
predictor = get_predictor(model_choice)

with st.sidebar:
    H('<div class="brand"><div class="brand-mark"></div>LeafLens</div>')
    st.caption("Model details")
    st.write(f"**{MODEL_NAMES.get(model_choice, model_choice)}**")
    st.caption(f"Version {predictor.version}")
    st.caption(f"Answers only above {predictor.threshold:.0%} confidence")
    if not predictor.calibrated:
        st.warning("No calibration file found. Run the evaluate step first.")
    st.divider()
    st.caption("Educational project. Not an agricultural diagnosis.")


# =========================================================
# NAV + HERO
# =========================================================

H("""
<div class="nav">
  <div class="brand"><div class="brand-mark"></div>LeafLens</div>
  <div class="nav-links">
    <a href="#home">Home</a><a href="#library">Leaf library</a><a href="#insights">Model results</a>
    <a href="#history">History</a><a href="#about">About</a><a href="#analysis" class="cta">Scan a leaf</a>
  </div>
</div>
<div id="home"></div>
""")

hero_left, hero_mid, hero_right = st.columns([1.05, 3.7, 1.05], gap="small", vertical_alignment="top")
with hero_left:
    H('<div class="hero-side-art left">')
    components.html(hero_leaf_art("left"), height=330, scrolling=False)
    H('</div>')
with hero_mid:
    H("""
    <div class="hero-wrap"><div class="hero-center">
      <div class="eyebrow">Tomato leaf disease classifier</div>
      <div class="hero-t">Every leaf has a story.<span>Let’s read it together.</span></div>
      <p>Upload a tomato leaf photo. LeafLens checks the photo quality, identifies the closest of three leaf categories, shows its confidence, and tells you when it is unsure.</p>
      <div class="btns"><a class="btn primary" href="#analysis">Scan a leaf&nbsp; ↗</a>
      <a class="btn ghost" href="#library">Explore leaf library</a></div>
      <div class="pills"><span>Photo quality check</span><span>Confidence score</span><span>Honest predictions</span></div>
      <div class="hero-fine"><span class="dot"></span>Your photo is processed in memory and never saved.</div>
    </div></div>
    """)
with hero_right:
    H('<div class="hero-side-art right">')
    components.html(hero_leaf_art("right"), height=330, scrolling=False)
    H('</div>')

n_test, n_data = test_count(), dataset_count()
ledger = [
    (f"{len(DISEASES):02d}", "Leaf categories", "Healthy, early blight, Septoria"),
    (f"{len(models):02d}", "Trained models", " and ".join(MODEL_NAMES.get(m, m) for m in models)),
    (f"{n_test:,}", "Test photos", "Held back during training"),
]
if n_data:
    ledger.append((f"{n_data:,}", "Photos in the dataset", "Listed in the manifest"))
H('<div class="ledger">' + "".join(f"<div><b>{a}</b><span>{b}</span><small>{c}</small></div>" for a, b, c in ledger) + "</div>")


# =========================================================
# SCAN A LEAF
# =========================================================

section("Scan a leaf", "Use one leaf, daylight, and a plain background. The model answers only when it is confident enough.",
        anchor="analysis")

with st.container(border=True):
    if hasattr(st, "segmented_control"):
        st.segmented_control("Model", models, default=default_model, key="model_choice",
                             format_func=lambda m: MODEL_NAMES.get(m, m), label_visibility="collapsed")
    else:
        st.radio("Model", models, index=models.index(default_model), key="model_choice", horizontal=True,
                 format_func=lambda m: MODEL_NAMES.get(m, m), label_visibility="collapsed")

    uploaded = st.file_uploader("Drop a tomato leaf photo here", type=["jpg", "jpeg", "png"], key="leaf_upload",
                                help="JPG or PNG. The file is read in memory and not stored.")
    col_a, col_b = st.columns([1, 1.15], gap="large")

    if uploaded is None:
        with col_a:
            H("""<div class="empty"><div class="empty-t">What makes a good photo</div>
            <p>Clear photos give clear answers.</p>
            <ul class="tips"><li>One leaf fills most of the frame</li><li>Natural daylight, no flash</li>
            <li>Plain background behind the leaf</li><li>Hold still until the leaf is sharp</li></ul></div>""")
        with col_b:
            H("""<div class="empty"><div class="empty-t">Your result will appear here</div>
            <p>You will see the predicted category, a confidence ring, photo quality checks, and how the
            model split its vote between the three categories.</p></div>""")
    else:
        try:
            raw = uploaded.getvalue()
            digest = hashlib.sha256(raw).hexdigest()
            img = Image.open(BytesIO(raw)).convert("RGB")
            img.load()
            result = predictor.predict(img)
            with col_a:
                H(f'<div class="scan"><img src="{data_uri(img)}" alt="Uploaded leaf"/>'
                  f'<i class="tl"></i><i class="tr"></i><i class="bl"></i><i class="br"></i><div class="sweep"></div></div>'
                  f'<div class="scan-meta">{esc(uploaded.name)} &nbsp;|&nbsp; {img.width} x {img.height} px</div>')
            with col_b:
                H(result_card(result, predictor.threshold))
            if digest not in st.session_state.processed_uploads:
                st.session_state.history.append({
                    "Time": datetime.now().strftime("%d-%m-%Y %H:%M:%S"),
                    "Photo": uploaded.name,
                    "Model": MODEL_NAMES.get(model_choice, model_choice),
                    "Result": disease_info(result.get("label") or result.get("best_guess"))["name"] if result.get("status") != "error" else "Unreadable",
                    "Confidence": pct_text(result.get("confidence", 0)) if result.get("status") != "error" else "n/a",
                    "Answered": "Yes" if result.get("status") == "predicted" else "No",
                })
                st.session_state.processed_uploads.add(digest)
        except Exception as exc:
            st.error(f"This file could not be read as an image ({type(exc).__name__}). Try a JPG or PNG photo.")


# =========================================================
# LEAF LIBRARY
# =========================================================

section("Leaf library", "What each category usually looks like, in plain words. Real leaves vary, so use this as a guide only.",
        anchor="library")

tabs = st.tabs([d["name"] for d in DISEASES.values()])
for tab, (key, d) in zip(tabs, DISEASES.items()):
    with tab:
        t_l, t_r = st.columns([0.8, 1.2], gap="large", vertical_alignment="center")
        with t_l:
            H(swatch(d["swatch"]))
        with t_r:
            H(f"""<div class="lib-title">{d['name']}</div>
            <div class="fact"><div class="fact-t">About</div><p>{d['description']}</p></div>
            <div class="fact"><div class="fact-t">What to look for</div><p>{d['symptoms']}</p></div>
            <div class="fact"><div class="fact-t">What to do</div><p>{d['guidance']}</p></div>""")
st.caption("Visual symptoms overlap between categories. A model prediction alone cannot confirm a disease.")


# =========================================================
# MODEL RESULTS
# =========================================================

section("How well do the models work?", "A quick comparison of the two trained models on the project test set.", anchor="insights")

rows = []
for name in ("baseline", "transfer"):
    r = read_csv_row(config.RESULTS_DIR / f"{name}_results.csv", partition="test", subset="all")
    if r is not None:
        d = r.to_dict()
        d["model"] = MODEL_NAMES[name]
        rows.append(d)

if rows:
    metrics = pd.DataFrame(rows)
    H(compare_html(metrics))
    if {"Random Forest", "MobileNetV2"} <= set(metrics["model"]):
        rf = metrics[metrics["model"] == "Random Forest"].iloc[0]["accuracy"]
        mn = metrics[metrics["model"] == "MobileNetV2"].iloc[0]["accuracy"]
        lead = "Random Forest" if rf > mn else "MobileNetV2" if mn > rf else None
        H(f'<p class="verdict"><b>{lead + " leads" if lead else "Both models tie"}</b> on test accuracy '
          f'({max(rf, mn):.1%}{"" if not lead else " vs " + f"{min(rf, mn):.1%}"}). '
          f'A small gap on one test set does not prove one model is better in the field.</p>')
    cols = {"model": "Model", "n": "Test photos", "accuracy": "Accuracy", "macro_f1": "Macro-F1",
            "ece_calibrated": "Calibration error", "abstain_rate": "Skipped (not sure)"}
    table = metrics[[c for c in cols if c in metrics.columns]].rename(columns=cols)
    for c in ("Accuracy", "Macro-F1", "Calibration error", "Skipped (not sure)"):
        if c in table.columns:
            table[c] = table[c].map(pct_text)
    st.write("")
    show_df(table)
else:
    st.info("No evaluation files found yet. Run the evaluate step to fill this section.")

# Detailed diagnostic plots and per-class recall tables are intentionally
# kept out of the public-facing website to keep the experience focused.


# =========================================================
# HISTORY
# =========================================================

section("Your scans this session", "A list of the photos you scanned since you opened this page. Photos are not saved.",
        anchor="history")
if st.session_state.history:
    show_df(pd.DataFrame(st.session_state.history))
    c1, c2 = st.columns([1, 4], vertical_alignment="center")
    with c1:
        if st.button("Clear history"):
            st.session_state.history = []
            st.session_state.processed_uploads = set()
            st.rerun()
    with c2:
        st.caption(f"{len(st.session_state.history)} scan(s) this session")
else:
    H('<div class="empty"><div class="empty-t">No scans yet</div><p>Upload a leaf photo above and it will show up here.</p></div>')


# =========================================================
# ABOUT + FOOTER
# =========================================================

section("About LeafLens", "A closer look at the idea, the technology, and the way each prediction is made.", anchor="about")

H(f"""
<div class="about-intro">
  <div class="about-kicker">THE PROJECT</div>
  <div class="about-head">Turning a leaf photograph into a clearer starting point.</div>
  <p>LeafLens is an educational plant-health project that explores how computer vision can help people
  recognise common tomato leaf conditions. Add a photo to receive a predicted category, a confidence
  score, and simple guidance about what to check next.</p>
</div>
<div class="about-grid">
  <article class="about-card"><span class="about-num">01</span><div class="about-card-title">Capture</div>
    <p>Upload a JPG or PNG image of a tomato leaf. A photo-quality check looks for issues such as blur,
    poor lighting, and low contrast before the result is shown.</p></article>
  <article class="about-card"><span class="about-num">02</span><div class="about-card-title">Analyse</div>
    <p>LeafLens can use two approaches: Random Forest, a traditional machine-learning model, and
    MobileNetV2, a convolutional neural network adapted for image classification.</p></article>
  <article class="about-card"><span class="about-num">03</span><div class="about-card-title">Understand</div>
    <p>The result includes the closest category, the model's confidence, and a probability breakdown.
    If confidence is below the configured threshold, the app can say it is not sure.</p></article>
</div>
<div class="about-bottom">
  <div class="about-tech"><div class="about-kicker">BUILT WITH</div>
    <div class="tech-tags"><span>Python</span><span>Streamlit</span><span>scikit-learn</span><span>PyTorch</span><span>MobileNetV2</span><span>pandas</span></div>
  </div>
  <div class="about-scope"><div class="about-kicker">PROJECT SCOPE</div>
    <p>{esc(config.SCOPE_NOTICE)}</p>
  </div>
</div>
<div class="about-note"><span class="about-leaf">✳</span><p><b>Designed to inform, not diagnose.</b> LeafLens is a learning and demonstration tool. Its output should not replace advice from an agricultural specialist, and visible leaf symptoms can overlap across conditions.</p></div>
""")

H("""
<div class="foot">
  <div><div class="brand"><div class="brand-mark"></div>LeafLens</div>
  <p>A tomato leaf scanner built for learning. Every answer comes with a confidence level and a reminder of its limits.</p></div>
  <small>Educational use only. Not an agricultural diagnosis.</small>
</div>
""")
