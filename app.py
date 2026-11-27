"""Ten Thousand Tomorrows: Monte Carlo VaR, funding optimiser and regime monitor in one app."""
import hmac
import os
from pathlib import Path
from string import Template

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine as E
import app_physical as AP

st.set_page_config(page_title="Ten Thousand Tomorrows", layout="wide", initial_sidebar_state="expanded")

# ════════════════════════════════════════════════════════════════════ constants
DATA = Path(__file__).resolve().parent / "data" / "softs.parquet"
MKTS = ["KC", "RC", "CC", "LCC", "SB", "CT", "LSU"]
NAMES = {"KC": "Arabica", "RC": "Robusta", "CC": "NY Cocoa", "LCC": "London Cocoa",
         "SB": "Sugar No.11", "CT": "Cotton", "LSU": "White Sugar"}
LOT = {"KC": 375, "RC": 10, "CC": 10, "LCC": 10, "SB": 1120, "CT": 500, "LSU": 50}
MCOL = {"KC": "#1f4d3a", "RC": "#b5543c", "CC": "#b8893b", "LCC": "#7fa58f",
        "SB": "#4f7a8a", "CT": "#8a6f9e", "LSU": "#d4a86a"}
WINDOWS = {"20D": 20, "60D": 60, "120D": 120}
DEFAULT_BOOK = {"KC": 50, "RC": 20, "CC": 20, "LCC": 0, "SB": 20, "CT": 21, "LSU": 0}

STATES = ["Calm", "Trending", "Stressed"]
SCOL = ["#7fa58f", "#b8893b", "#b5543c"]
SRGB = ["127,165,143", "184,137,59", "181,84,60"]

ICE = dict(bg="#f6f8fc", card="#ffffff", ink="#0a2463", text="#1a1f36", dim="#7a86a8", tick="#4a5578",
           line="rgba(10,36,99,.10)", grid="rgba(10,36,99,0.06)", acc="#1e3a6e", acc2="#2b4a8a",
           acc_rgb="43,74,138", hi="#7b1e3a", hi_rgb="123,30,58", wash="rgba(43,74,138,.07)",
           sb1="rgba(246,248,253,.95)", sb2="rgba(233,238,248,.92)", ring="rgba(123,30,58,.16)")
GROVE = dict(bg="#f5f2ea", card="#fffdf8", ink="#1f3d2f", text="#23291f", dim="#8a8676", tick="#5d6455",
             line="rgba(31,61,47,.12)", grid="rgba(31,61,47,0.07)", acc="#1f4d3a", acc2="#2f6b52",
             acc_rgb="47,107,82", hi="#b8893b", hi_rgb="184,137,59", wash="rgba(31,77,58,.07)",
             sb1="rgba(239,234,222,.97)", sb2="rgba(230,224,208,.95)", ring="rgba(184,137,59,.22)")
FONT = "'Plus Jakarta Sans', system-ui, sans-serif"
GROVE.update(mute="#e3ddcf", mid="#e3ebe2", negs="#efd9cf", poss="#a9c4b1", pos="#1f4d3a", neg="#b5543c",
             divc=["#d9d3c4", "#bfb8a6", "#a29b88", "#857e6c", "#5d6455"])
DARK = dict(bg="#0e1013", card="#161a1f", ink="#eef2f6", text="#cdd5de", dim="#7b8592", tick="#9ba6b3",
            line="rgba(205,220,235,.10)", grid="rgba(205,220,235,.06)", acc="#8fa5ba", acc2="#c3d1de",
            acc_rgb="159,180,199", hi="#d8b97c", hi_rgb="216,185,124", wash="rgba(159,180,199,.08)",
            sb1="rgba(22,25,30,.98)", sb2="rgba(13,15,18,.98)", ring="rgba(216,185,124,.25)",
            mute="#2a3038", mid="#2b3a46", negs="#4a2c27", poss="#3d5566", pos="#c3d1de", neg="#d9826c",
            divc=["#2f363f", "#46505b", "#5f6b78", "#7f8c99", "#a9b6c3"])
DARK_MCOL = {"KC": "#c9d4df", "RC": "#d9826c", "CC": "#d8b97c", "LCC": "#7f93a8", "SB": "#8fb3a6", "CT": "#a99bc4", "LSU": "#e3c890"}
DARK_LCAT = ["#d8b97c", "#c3d1de", "#7f93a8", "#d9826c"]
DARK_CSS = Template("""<style>
[data-testid="stAppViewContainer"] p,[data-testid="stAppViewContainer"] li,[data-testid="stSidebar"] p{color:$text}
[data-testid="stHeader"] *{color:$dim}
.kpi{background:linear-gradient(180deg,#1d2127 0%,#14171c 100%)!important;
     box-shadow:inset 0 1px 0 rgba(255,255,255,.05),0 6px 18px rgba(0,0,0,.35)!important}
.kpi:hover{box-shadow:inset 0 1px 0 rgba(255,255,255,.07),0 12px 28px rgba(0,0,0,.5),0 0 0 1px rgba($acc_rgb,.18)!important}
.kpi::before{background:linear-gradient(180deg,rgba(255,255,255,.06),rgba(255,255,255,0))!important}
.kpi::after{background:linear-gradient(90deg,rgba(255,255,255,0),rgba(220,235,250,.12),rgba(255,255,255,0))!important}
.kpi.hi{background:linear-gradient(160deg,#dfe7ee 0%,#b3c3d2 50%,#8fa5ba 100%)!important;border:1px solid rgba(195,209,222,.6)!important}
.kpi.hi::after{background:linear-gradient(90deg,rgba(255,255,255,0),rgba(255,255,255,.4),rgba(255,255,255,0))!important}
.kpi.hi .v{color:#0e1013!important}.kpi.hi .k,.kpi.hi .s{color:rgba(14,16,19,.62)!important}
.tb .z{color:#4b535d}
.chip.on{color:#0e1013}
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"],[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] *,
[data-testid="stButtonGroup"] button[kind="pillsActive"],[data-testid="stButtonGroup"] button[kind="pillsActive"] *{color:#0e1013!important}
[data-testid="stMain"] .stTabs [aria-selected="true"] p{color:#0e1013!important}
[data-testid="stFormSubmitButton"]>button{border-radius:999px!important;font-weight:700!important;background:$card;color:$text;border:1px solid $line}
[data-testid="stFormSubmitButton"]>button[kind="primaryFormSubmit"]{background:linear-gradient(180deg,$acc2,$acc)!important;border:none!important}
[data-testid="stFormSubmitButton"]>button[kind="primaryFormSubmit"] *,.stButton>button[kind="primary"] *{color:#0e1013!important}
.stButton>button *{color:inherit}
[data-testid="stSlider"] [role="slider"]{box-shadow:0 0 0 3px $bg,0 2px 6px rgba($acc_rgb,.35)!important}
[data-baseweb="select"]>div,[data-baseweb="select"] *{color:$text!important}
[data-baseweb="popover"] li{background:$card;color:$text}
div[role="dialog"]{background:$card!important;color:$text}
.katex{color:$ink}
[data-testid="stAlert"]{background:$card!important;color:$text}
[data-testid="stDataFrame"],[data-testid="stDataEditor"]{filter:invert(.91) hue-rotate(180deg) contrast(.92) brightness(1.02);border-color:rgba(205,220,235,.25)!important}
div[role="dialog"] h2,div[role="dialog"] h2 *{color:$ink!important}
</style>""")

# ════════════════════════════════════════════════════════════════════ theme
CSS = Template("""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');
[data-testid="stElementContainer"]:has(> [data-testid="stMarkdown"] style:only-child){display:none}
html,body,[class*="css"],[data-testid="stAppViewContainer"],.stMarkdown,button,input,textarea,select{
  font-family:'Plus Jakarta Sans',system-ui,sans-serif!important;-webkit-font-smoothing:antialiased}
[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:$bg!important;color:$text}
[data-testid="stHeader"]{background:transparent!important}
.block-container{padding-top:2.2rem!important;padding-bottom:2rem;max-width:1480px}
[data-testid="stSidebar"]{background:linear-gradient(165deg,$sb1,$sb2)!important;border-right:1px solid $line!important}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p{font-size:10px!important;font-weight:700!important;letter-spacing:.16em;
  text-transform:uppercase;color:$dim!important}
hr{border:none!important;border-top:1px solid $line!important;margin:.8rem 0!important}

.brand{font-size:26px;font-weight:800;color:$ink;letter-spacing:-.02em;line-height:1.05}
.brand-s{font-size:10px;font-weight:700;letter-spacing:.32em;text-transform:uppercase;color:$dim;margin-top:6px}
.sbh{font-size:10px;font-weight:800;letter-spacing:.22em;text-transform:uppercase;color:$ink;margin:18px 0 6px}
.sbr{display:flex;justify-content:space-between;font-size:12.5px;color:$dim;padding:5px 0;border-bottom:1px solid $line}
.sbr span:last-child{color:$text;font-weight:700;font-variant-numeric:tabular-nums}

/* segmented controls */
[data-testid="stButtonGroup"] div:has(> button){display:inline-flex!important;width:fit-content;max-width:100%;padding:3px!important;gap:2px!important;
  border-radius:999px!important;flex-wrap:wrap;background:$card!important;border:1px solid $line!important;
  box-shadow:0 4px 16px rgba(0,0,0,.04)!important}
[data-testid="stButtonGroup"] button{background:transparent!important;border:none!important;color:$dim!important;border-radius:999px!important;
  padding:.2rem .8rem!important;min-height:1.7rem!important;transition:background .15s!important}
[data-testid="stButtonGroup"] button *{font-weight:700!important;font-size:12px!important;color:inherit!important}
[data-testid="stButtonGroup"] button:hover{background:$wash!important;color:$ink!important}
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"],[data-testid="stButtonGroup"] button[kind="pillsActive"]{
  background:linear-gradient(180deg,$acc2,$acc)!important;color:#fff!important;box-shadow:0 2px 8px rgba($acc_rgb,.30)!important}
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] *,[data-testid="stButtonGroup"] button[kind="pillsActive"] *{color:#fff!important}
.st-key-navbox [data-testid="stButtonGroup"]{justify-content:flex-end}
.st-key-navbox [data-testid="stButtonGroup"] button{padding:.5rem 1.4rem!important;min-height:2.4rem!important}
.st-key-navbox [data-testid="stButtonGroup"] button *{font-size:13.5px!important;letter-spacing:.02em}
/* sub-tabs: underline style, clearly below the tool nav */
.st-key-mc_view,.st-key-ph_tab{margin:2px 0 6px}
.st-key-mc_view [data-testid="stButtonGroup"] div:has(> button),.st-key-ph_tab [data-testid="stButtonGroup"] div:has(> button){
  background:transparent!important;border:none!important;box-shadow:none!important;border-radius:0!important;padding:0!important;
  gap:26px!important;width:100%!important;border-bottom:1px solid $line!important}
.st-key-mc_view [data-testid="stButtonGroup"] button,.st-key-ph_tab [data-testid="stButtonGroup"] button{background:transparent!important;
  border:none!important;border-radius:0!important;box-shadow:none!important;padding:.45rem .05rem!important;min-height:2rem!important;
  border-bottom:2px solid transparent!important;margin-bottom:-1px!important;color:$dim!important}
.st-key-mc_view [data-testid="stButtonGroup"] button:hover,.st-key-ph_tab [data-testid="stButtonGroup"] button:hover{color:$ink!important;background:transparent!important}
.st-key-mc_view [data-testid="stButtonGroup"] button[kind="segmented_controlActive"],.st-key-ph_tab [data-testid="stButtonGroup"] button[kind="segmented_controlActive"]{
  background:transparent!important;border-bottom:2px solid $hi!important;box-shadow:none!important}
.st-key-mc_view [data-testid="stButtonGroup"] button *,.st-key-ph_tab [data-testid="stButtonGroup"] button *{font-size:12.5px!important;letter-spacing:.04em;color:inherit!important}
.st-key-mc_view [data-testid="stButtonGroup"] button[kind="segmented_controlActive"] *,.st-key-ph_tab [data-testid="stButtonGroup"] button[kind="segmented_controlActive"] *{color:$ink!important}

/* inputs */
[data-baseweb="select"]>div{background:$card!important;border:1px solid $line!important;border-radius:999px!important}
[data-baseweb="select"]>div:focus-within{box-shadow:0 0 0 3px $ring!important}
[data-baseweb="select"] svg{fill:$hi!important}
[data-testid="stSlider"] [role="slider"]{background:$acc!important;box-shadow:0 0 0 3px #fff,0 2px 6px rgba($acc_rgb,.35)!important}
[data-testid="stSliderThumbValue"]{color:$acc!important;font-weight:700!important}
[data-testid="stSlider"] [data-baseweb="slider"] div[role="progressbar"]>div>div{background:$acc!important}
[data-testid="stToggle"] [data-checked="true"]{background:$acc!important}
.stButton>button{border-radius:999px!important;border:1px solid $line!important;background:$card!important;color:$ink!important;
  font-weight:700!important;min-height:2.5rem;transition:transform .15s,box-shadow .15s}
.stButton>button:hover{transform:translateY(-1px);box-shadow:0 8px 20px rgba($acc_rgb,.16)!important;border-color:$acc!important}
.stButton>button[kind="primary"]{background:linear-gradient(180deg,$acc2,$acc)!important;color:#fff!important;border:none!important}
.stButton>button[kind="primary"] *{color:#fff!important}

/* tabs */
[data-testid="stMain"] .stTabs [data-baseweb="tab-list"]{gap:3px;padding:4px;border-radius:999px;width:fit-content;background:$card;
  border:1px solid $line;box-shadow:0 4px 16px rgba(0,0,0,.04)}
[data-testid="stMain"] .stTabs [data-baseweb="tab"]{height:auto;padding:7px 18px;border-radius:999px}
[data-testid="stMain"] .stTabs [data-baseweb="tab"] p{font-size:12.5px;font-weight:700;color:$dim}
[data-testid="stMain"] .stTabs [aria-selected="true"]{background:linear-gradient(180deg,$acc2,$acc)!important}
[data-testid="stMain"] .stTabs [aria-selected="true"] p{color:#fff!important}
[data-testid="stMain"] .stTabs [data-baseweb="tab-highlight"],[data-testid="stMain"] .stTabs [data-baseweb="tab-border"]{display:none}

/* cards */
[data-testid="stMain"] [data-testid="stPlotlyChart"]{background:$card;border:1px solid $line;border-radius:18px;padding:8px 10px;overflow:hidden;
  box-shadow:0 1px 2px rgba(0,0,0,.03),0 8px 24px rgba(0,0,0,.035)}
[data-testid="stDataFrame"],[data-testid="stDataEditor"]{border:1px solid $line;border-radius:14px;overflow:hidden}
.kpis{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 14px}
.kpi{flex:1 1 150px;position:relative;overflow:hidden;border-radius:12px;padding:7px 13px 7px;
  background:linear-gradient(180deg,#fffefb 0%,#f6f1e6 100%);border:1px solid $line;
  box-shadow:inset 0 1px 0 #fff,0 1px 2px rgba(31,61,47,.04),0 4px 12px rgba(31,61,47,.05);transition:transform .2s,box-shadow .2s}
.kpi::before{content:"";position:absolute;left:0;right:0;top:0;height:50%;pointer-events:none;
  background:linear-gradient(180deg,rgba(255,255,255,.75),rgba(255,255,255,0))}
.kpi::after{content:"";position:absolute;top:0;bottom:0;left:-60%;width:40%;pointer-events:none;transform:skewX(-20deg);
  background:linear-gradient(90deg,rgba(255,255,255,0),rgba(255,255,255,.55),rgba(255,255,255,0));transition:left .7s ease}
.kpi:hover{transform:translateY(-1px);box-shadow:inset 0 1px 0 #fff,0 6px 18px rgba(31,61,47,.10)}
.kpi:hover::after{left:120%}
.kpi .k{position:relative;font-size:8.5px;font-weight:800;letter-spacing:.2em;text-transform:uppercase;color:$dim}
.kpi .r{position:relative;display:flex;align-items:baseline;gap:7px;margin-top:1px;white-space:nowrap}
.kpi .v{font-size:16.5px;font-weight:800;color:$ink;letter-spacing:-.01em;font-variant-numeric:tabular-nums}
.kpi .s{font-size:10.5px;color:$dim;font-variant-numeric:tabular-nums;overflow:hidden;text-overflow:ellipsis}
.kpi.hi{background:linear-gradient(160deg,#3a7a5c 0%,$acc2 45%,$acc 100%);border:1px solid rgba(31,77,58,.6);
  box-shadow:inset 0 1px 0 rgba(255,255,255,.25),0 4px 14px rgba(31,77,58,.28)}
.kpi.hi::before{background:linear-gradient(180deg,rgba(255,255,255,.18),rgba(255,255,255,0))}
.kpi.hi::after{background:linear-gradient(90deg,rgba(255,255,255,0),rgba(255,255,255,.22),rgba(255,255,255,0))}
.kpi.hi .k,.kpi.hi .s{color:rgba(255,255,255,.72)}.kpi.hi .v{color:#fff}
.sh{display:flex;align-items:center;gap:10px;font-size:10.5px;font-weight:800;letter-spacing:.2em;text-transform:uppercase;color:$ink;margin:20px 0 10px}
.sh::after{content:"";flex:1;height:1px;background:$line}
.title{font-size:30px;font-weight:300;color:$text;letter-spacing:-.02em;line-height:1.2;margin:4px 0 14px}
.title b{font-weight:800;color:$ink}

/* tables */
.tb{width:100%;border-collapse:separate;border-spacing:0;background:$card;border:1px solid $line;border-radius:16px;overflow:hidden;
  font-variant-numeric:tabular-nums;box-shadow:0 1px 2px rgba(0,0,0,.03),0 8px 24px rgba(0,0,0,.035)}
.tb th{font-size:9.5px;font-weight:800;letter-spacing:.14em;text-transform:uppercase;color:$dim;padding:9px 16px;text-align:right;
  border-bottom:1px solid $line;background:$wash}
.tb td{padding:8px 16px;font-size:12.5px;color:$text;text-align:right;border-bottom:1px solid $line;white-space:nowrap}
.tb th:first-child,.tb td:first-child{text-align:left}
.tb td:first-child b{color:$ink;margin-right:6px}.tb td:first-child span{color:$dim}
.tb tr:last-child td{border-bottom:none}
.tb tr.tot td{font-weight:800;color:$ink;background:$wash}
.tb .bar{display:inline-block;vertical-align:middle;height:6px;border-radius:3px;margin-right:8px}
.tb .z{color:#c9c2b0}
.dot{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:8px;vertical-align:middle}

/* chips */
.chips{display:flex;flex-wrap:wrap;gap:6px;margin:4px 0}
.chip{display:inline-block;border:1px solid $line;border-radius:999px;padding:4px 12px;font-size:11.5px;font-weight:700;color:$dim;background:$card}
.chip.on{background:$acc;border-color:$acc;color:#fff}

/* regime cards */
.rg{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px;margin:4px 0 6px}
.rc{background:$card;border:1px solid $line;border-radius:16px;padding:12px 14px;position:relative;
  box-shadow:0 1px 2px rgba(0,0,0,.03),0 8px 24px rgba(0,0,0,.035)}
.rc.sel{border-color:$acc;box-shadow:0 0 0 3px rgba($acc_rgb,.10)}
.rc .c{font-size:15px;font-weight:800;color:$ink}.rc .n{font-size:11px;color:$dim;margin-left:6px}
.rc .p{display:inline-block;margin:8px 0 6px;padding:3px 11px;border-radius:999px;font-size:11px;font-weight:800;letter-spacing:.06em;color:#fff}
.rc .m{display:flex;justify-content:space-between;font-size:11px;color:$dim;padding:2px 0;font-variant-numeric:tabular-nums}
.rc .m b{color:$text;font-weight:700}
.rc .al{position:absolute;top:11px;right:12px;font-size:9px;font-weight:800;letter-spacing:.14em;color:$hi}
div[role="dialog"]{border-radius:20px!important}
div[role="dialog"] h2{font-weight:800!important;color:$ink!important;letter-spacing:-.01em}
</style>""")


def theme(P):
    st.markdown(CSS.substitute(P), unsafe_allow_html=True)


def html(s):
    st.markdown(s, unsafe_allow_html=True)


def sh(t):
    html(f"<div class='sh'>{t}</div>")


def kpis(items):
    html("<div class='kpis'>" + "".join(
        f"<div class='kpi{' hi' if hi else ''}'><div class='k'>{k}</div><div class='r'><span class='v'>{v}</span><span class='s'>{s}</span></div></div>"
        for k, v, s, hi in items) + "</div>")


def seg(label, opts, default, key, **kw):
    v = st.segmented_control(label, opts, default=default, key=key, **kw)
    return default if v is None else v


def show(fig, P, height=360, legend=False, key=None, **lay):
    leg = dict(orientation="h", y=1.08, x=0, font=dict(size=10.5, color=P["tick"]), bgcolor="rgba(0,0,0,0)")
    leg.update({k[7:]: lay.pop(k) for k in list(lay) if k.startswith("legend_")})
    base = dict(height=height, template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family=FONT, color=P["text"], size=11), showlegend=legend,
                margin=dict(t=18, b=40, l=12, r=24), legend=leg,
                hoverlabel=dict(bgcolor=P["card"], bordercolor=P["line"],
                                font=dict(family=FONT, size=11.5, color=P["ink"])))
    base.update(lay)
    fig.update_layout(**base)
    fig.update_xaxes(tickfont=dict(size=10.5, color=P["tick"]), title_font=dict(size=11, color=P["dim"]),
                     gridcolor=P["grid"], linecolor=P["grid"], zerolinecolor=P["grid"])
    fig.update_yaxes(tickfont=dict(size=10.5, color=P["tick"]), title_font=dict(size=11, color=P["dim"]),
                     gridcolor=P["grid"], linecolor=P["grid"], zerolinecolor=P["grid"])
    st.plotly_chart(fig, width="stretch", key=key, config={"displayModeBar": False})


usd = lambda v: f"${v:,.0f}".replace("$-", "−$")
usdk = lambda v: f"${v / 1e3:,.0f}k" if abs(v) < 1e6 else f"${v / 1e6:,.2f}m"


@st.cache_resource(ttl=3600)
def load():
    d = pd.read_parquet(DATA)
    rets = pd.concat([np.log(d[f"{m}_px"].dropna()).diff().rename(m) for m in MKTS], axis=1)
    last = {m: d[[f"{m}_usd", f"{m}_ct"]].dropna().iloc[-1] for m in MKTS}
    return d, rets, {m: float(last[m].iloc[0]) for m in MKTS}, {m: str(last[m].iloc[1]) for m in MKTS}


d, RETS, PRICE, CONTRACT = load()
ASOF = RETS.index.max()

# ════════════════════════════════════════════════════════════════════ header + nav
nav = st.session_state.get("nav") or "Monte Carlo"
with st.sidebar:
    html("<div class='sbh' style='margin-top:4px'>Theme</div>")
    THEME = seg("Theme", ["Light", "Dark"], "Light", "theme", label_visibility="collapsed")
P = DARK if THEME == "Dark" else GROVE
if THEME == "Dark":
    MCOL.update(DARK_MCOL)

theme(P)
if THEME == "Dark":
    st.markdown(DARK_CSS.substitute(P), unsafe_allow_html=True)
# ════════════════════════════════════════════════════════════════════ password gate
GATE_CSS = """<style>
[data-testid="stSidebar"],[data-testid="stSidebarCollapsedControl"],[data-testid="stHeader"],[data-testid="InputInstructions"]{display:none!important}
[data-testid="stAppViewContainer"],[data-testid="stMain"]{background:
  radial-gradient(1100px 560px at 50% -12%,rgba(159,180,199,.20),rgba(0,0,0,0) 62%),
  radial-gradient(700px 380px at 85% 112%,rgba(216,185,124,.12),rgba(0,0,0,0) 60%),
  radial-gradient(600px 400px at 8% 100%,rgba(127,147,168,.10),rgba(0,0,0,0) 60%),#0a0c0f!important}
[data-testid="stAppViewContainer"]::before{content:"";position:fixed;inset:0;pointer-events:none;opacity:.35;
  background-image:linear-gradient(rgba(205,220,235,.05) 1px,transparent 1px),linear-gradient(90deg,rgba(205,220,235,.05) 1px,transparent 1px);
  background-size:56px 56px;-webkit-mask-image:radial-gradient(ellipse at 50% 35%,#000 0%,transparent 70%);mask-image:radial-gradient(ellipse at 50% 35%,#000 0%,transparent 70%)}
.block-container{max-width:1100px!important}
.gate{text-align:center;margin:13vh auto 30px;animation:gIn .9s cubic-bezier(.2,.7,.2,1) both}
.g-k{font-size:10.5px;font-weight:800;letter-spacing:.42em;color:#d8b97c;text-transform:uppercase}
.g-t{font-family:'Plus Jakarta Sans',sans-serif;font-size:50px;font-weight:800;letter-spacing:-.035em;line-height:1.05;margin:16px 0 10px;
  background:linear-gradient(100deg,#8fa5ba 0%,#eef2f6 30%,#ffffff 45%,#c3d1de 60%,#8fa5ba 100%);background-size:220% 100%;
  -webkit-background-clip:text;background-clip:text;color:transparent;animation:gShine 6s ease-in-out infinite}
.g-s{font-size:12px;font-weight:600;letter-spacing:.3em;text-transform:uppercase;color:#7b8592}
.g-l{width:64px;height:1px;margin:22px auto 0;background:linear-gradient(90deg,rgba(216,185,124,0),#d8b97c,rgba(216,185,124,0))}
[data-testid="stForm"]{position:relative;overflow:hidden;background:linear-gradient(160deg,rgba(28,32,39,.72),rgba(14,16,20,.72))!important;
  backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);border:1px solid rgba(205,220,235,.12)!important;border-radius:22px!important;
  padding:26px 26px 22px!important;box-shadow:0 1px 0 rgba(255,255,255,.06) inset,0 40px 90px rgba(0,0,0,.65),0 0 0 6px rgba(159,180,199,.03);
  animation:gIn 1.1s .15s cubic-bezier(.2,.7,.2,1) both}
[data-testid="stForm"]::before{content:"";position:absolute;left:0;right:0;top:0;height:1px;
  background:linear-gradient(90deg,rgba(216,185,124,0),rgba(216,185,124,.8),rgba(216,185,124,0))}
.g-f{font-size:9.5px;font-weight:800;letter-spacing:.28em;text-transform:uppercase;color:#7b8592;text-align:center;margin:0 0 12px}
[data-testid="stTextInput"] [data-baseweb="input"],[data-testid="stTextInput"] [data-baseweb="base-input"]{background:#0c0f13!important;
  border:1px solid rgba(205,220,235,.16)!important;border-radius:14px!important;transition:border-color .25s,box-shadow .25s}
[data-testid="stTextInput"] [data-baseweb="input"]:focus-within{border-color:rgba(216,185,124,.7)!important;box-shadow:0 0 0 4px rgba(216,185,124,.12)!important}
[data-testid="stTextInput"] input{background:transparent!important;color:#eef2f6!important;caret-color:#d8b97c;height:48px;
  text-align:center;letter-spacing:.32em;font-weight:700;font-size:15px}
[data-testid="stTextInput"] input::placeholder{color:#525b66;letter-spacing:.3em;font-weight:600}
[data-testid="stTextInput"] button svg{fill:#7b8592!important;color:#7b8592!important}
[data-testid="stFormSubmitButton"]>button{position:relative;overflow:hidden;width:100%;height:46px;margin-top:6px;border:none!important;border-radius:14px!important;
  background:linear-gradient(180deg,#eef2f6 0%,#b3c3d2 55%,#8fa5ba 100%)!important;box-shadow:0 10px 26px rgba(143,165,186,.25),inset 0 1px 0 rgba(255,255,255,.7);
  transition:transform .2s,box-shadow .2s}
[data-testid="stFormSubmitButton"]>button *{color:#0a0c0f!important;font-weight:800!important;letter-spacing:.22em;text-transform:uppercase;font-size:12px!important}
[data-testid="stFormSubmitButton"]>button::after{content:"";position:absolute;top:0;bottom:0;left:-60%;width:40%;transform:skewX(-20deg);
  background:linear-gradient(90deg,rgba(255,255,255,0),rgba(255,255,255,.75),rgba(255,255,255,0));transition:left .8s ease}
[data-testid="stFormSubmitButton"]>button:hover{transform:translateY(-1px);box-shadow:0 16px 34px rgba(143,165,186,.35),inset 0 1px 0 rgba(255,255,255,.7)}
[data-testid="stFormSubmitButton"]>button:hover::after{left:130%}
.g-e{text-align:center;color:#e8917b;font-size:12.5px;font-weight:600;margin-top:12px;animation:gShake .45s}
.g-n{text-align:center;color:#4b535d;font-size:10.5px;letter-spacing:.2em;text-transform:uppercase;margin-top:26px}
@keyframes gIn{from{opacity:0;transform:translateY(14px)}to{opacity:1;transform:none}}
@keyframes gShine{0%,100%{background-position:100% 0}50%{background-position:0 0}}
@keyframes gShake{0%,100%{transform:none}20%,60%{transform:translateX(-6px)}40%,80%{transform:translateX(6px)}}
</style>"""


def password_gate():
    """Stop the app until the right password is entered once in this browser session."""
    if st.session_state.get("auth_ok"):
        return
    try:
        secret = str(st.secrets["app_password"])
    except Exception:
        secret = os.environ.get("ADS_APP_PASSWORD", "")
    st.markdown(GATE_CSS, unsafe_allow_html=True)
    html("<div class='gate'><div class='g-k'>Private · Risk Desk</div><div class='g-t'>Ten Thousand Tomorrows</div>"
         "<div class='g-s'>Monte Carlo · Optimiser · Regimes</div><div class='g-l'></div></div>")
    _, mid, _ = st.columns([1, 1.05, 1])
    with mid:
        with st.form("gate", border=False):
            html("<div class='g-f'>Enter password</div>")
            pw = st.text_input("Password", type="password", placeholder="••••••••", label_visibility="collapsed")
            go_in = st.form_submit_button("Unlock", type="primary", width="stretch")
        if go_in:
            if secret and hmac.compare_digest(pw.encode(), secret.encode()):
                st.session_state.auth_ok = True
                st.rerun()
            html("<div class='g-e'>That password is not right.</div>" if secret else
                 "<div class='g-e'>No password is configured on this server.</div>")
        html("<div class='g-n'>Authorised users only</div>")
    st.stop()


password_gate()
h1, h2 = st.columns([1, 1.25], vertical_alignment="center")
with h1:
    html(f"<div class='brand'>Ten Thousand Tomorrows</div><div class='brand-s'>{ASOF:%d %b %Y}</div>")
with h2:
    with st.container(key="navbox"):
        nav = seg("Tool", ["Monte Carlo", "Physical", "Optimiser", "Regimes"], "Monte Carlo", "nav", label_visibility="collapsed")
html("<hr>")


# ════════════════════════════════════════════════════════════════════ MONTE CARLO
@st.cache_resource(max_entries=4)
def shocks(n, t_df):
    return E.draw(n, len(MKTS), t_df)


@st.cache_data(max_entries=24, show_spinner="Simulating")
def mc_run(book, win, n, t_df, stress, asof):
    """Every number and chart series for one run. Cached, so revisiting a run is instant."""
    pos = np.array([book[m] for m in MKTS], float)
    exp = pos * np.array([LOT[m] * PRICE[m] for m in MKTS])
    ret = RETS[MKTS].dropna()
    cov = E.stressed_cov(ret.tail(WINDOWS[win]), stress)
    Z, W = shocks(n, t_df)
    S = E.book_stats(E.simulate(Z, W, E.chol(cov)), exp, cov)
    pnl = S.pop("pnl")
    lo, hi = np.percentile(pnl, [0.05, 99.95])
    edges = np.linspace(lo, hi, 181)
    y = np.convolve(np.histogram(pnl, edges)[0] / len(pnl) * 100, np.array([1, 4, 6, 4, 1]) / 16, mode="same")
    k = min(n, 200_000)
    wrows = []
    for wn, w in WINDOWS.items():
        pw = E.simulate(Z[:k], W[:k] if W is not None else None,
                        E.chol(E.stressed_cov(ret.tail(w), stress))) @ exp.astype(np.float32)
        cut = np.percentile(pw, 1)
        wrows.append((wn, float(-cut), float(-pw[pw <= cut].mean())))
    cm = (1 - stress) * ret.tail(WINDOWS[win]).corr().values + stress
    vols = pd.DataFrame({w: ret.tail(v).std() * np.sqrt(252) * 100 for w, v in WINDOWS.items()})
    return dict(S=S, pos=pos, exp=exp, mid=(edges[:-1] + edges[1:]) / 2, y=y, wrows=wrows, cm=cm, vols=vols)


MC_DEFAULT = dict(win="60D", n=100_000, t_df=5, stress=0.0)


def monte_carlo():
    ss = st.session_state
    ss.setdefault("book", dict(DEFAULT_BOOK))
    ss.setdefault("mc_cfg", dict(MC_DEFAULT))
    with st.sidebar:
        with st.form("mc_form", border=False):
            html("<div class='sbh'>Simulation</div>")
            f_win = seg("Window", list(WINDOWS), "60D", "mc_win")
            f_n = st.selectbox("Paths", [10_000, 100_000, 1_000_000], index=1, key="mc_n", format_func=lambda v: f"{v:,}")
            f_fat = st.toggle("Fat tails", value=True, key="mc_fat")
            f_df = st.slider("Degrees of freedom", 3, 30, 5, key="mc_df")
            f_st = st.slider("Correlation stress", 0, 100, 0, 10, format="%d%%", key="mc_stress")
            if st.form_submit_button("Run simulation", type="primary", width="stretch"):
                ss.mc_cfg = dict(win=f_win, n=f_n, t_df=f_df if f_fat else None, stress=f_st / 100)
        html("<div class='sbh'>Book</div>")

        @st.dialog("Book", width="large")
        def book_dialog():
            rows = pd.DataFrame({"Market": [f"{m} · {NAMES[m]}" for m in MKTS], "Contract": [CONTRACT[m] for m in MKTS],
                                 "Price": [PRICE[m] for m in MKTS], "$ / Lot": [PRICE[m] * LOT[m] for m in MKTS],
                                 "Lots": [ss.book[m] for m in MKTS]})
            ed = st.data_editor(rows, hide_index=True, width="stretch", key="book_ed", column_config={
                "Market": st.column_config.TextColumn(disabled=True), "Contract": st.column_config.TextColumn(disabled=True),
                "Price": st.column_config.NumberColumn(disabled=True, format="%.2f"),
                "$ / Lot": st.column_config.NumberColumn(disabled=True, format="$%,.0f"),
                "Lots": st.column_config.NumberColumn(step=1, min_value=-100_000, max_value=100_000)})
            a, b = st.columns(2)
            if a.button("Apply and run", type="primary", width="stretch"):
                ss.book = {m: int(v or 0) for m, v in zip(MKTS, ed["Lots"])}
                st.rerun()
            if b.button("Reset", width="stretch"):
                ss.book = dict(DEFAULT_BOOK)
                ss.pop("book_ed", None)
                st.rerun()

        if st.button("Edit book", width="stretch"):
            book_dialog()
        html("".join(f"<div class='sbr'><span>{m}</span><span>{ss.book[m]:+,}</span></div>" for m in MKTS if ss.book[m]))

    if not any(ss.book.values()):
        st.info("The book is empty.")
        return
    cfg = ss.mc_cfg
    win, n, stress = cfg["win"], cfg["n"], cfg["stress"]
    R = mc_run(dict(ss.book), win, n, cfg["t_df"], stress, ASOF)
    S, pos, exp = R["S"], R["pos"], R["exp"]
    live = pos != 0

    kpis([("Portfolio VaR · 99%", usd(S["var"]), f"1 day · {win}", True),
          ("CVaR · 99%", usd(S["cvar"]), f"{S['cvar'] / S['var']:.2f}× VaR", False),
          ("Diversification", usd(S["div"]), f"{S['div'] / S['sum']:.0%} off stand-alone" if S["sum"] else "", False),
          ("Independent bets", f"{S['eff']:.1f}", f"{S['n']} positions", False),
          ("Gross exposure", usdk(S["gross"]), f"VaR {S['var'] / S['gross']:.2%} of gross", False)])

    view = seg("View", ["Distribution", "Tail", "Correlation", "Diversification", "Book"], "Distribution", "mc_view",
               label_visibility="collapsed")

    if view == "Distribution":
        mid, y = R["mid"], R["y"]
        c = S["cut"]
        yc = float(np.interp(c, mid, y))
        body, tail = mid > c, mid < c
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=np.r_[c, mid[body]], y=np.r_[yc, y[body]], mode="lines", fill="tozeroy", name="Paths",
                                 line=dict(color=P["acc2"], width=2.4, shape="spline"), fillcolor=f"rgba({P['acc_rgb']},.12)",
                                 hovertemplate="%{y:.2f}% of paths<extra></extra>"))
        fig.add_trace(go.Scatter(x=np.r_[mid[tail], c], y=np.r_[y[tail], yc], mode="lines", fill="tozeroy", name="Worst 1%",
                                 line=dict(color=P["hi"], width=2.4, shape="spline"), fillcolor=f"rgba({P['hi_rgb']},.38)",
                                 hovertemplate="%{y:.2f}% of paths<extra></extra>"))
        for x, lab, dash, yy in [(c, "VaR", "solid", 0.98), (-S["cvar"], "CVaR", "dot", 0.88)]:
            fig.add_vline(x=x, line=dict(color=P["hi"], width=1.4, dash=dash))
            fig.add_annotation(x=x, y=yy, yref="paper", xanchor="right", xshift=-6, showarrow=False,
                               text=f"<b>{lab}</b>  {usd(abs(x))}", font=dict(size=11.5, color=P["hi"]),
                               bgcolor=P["card"], bordercolor=f"rgba({P['hi_rgb']},.35)", borderwidth=1, borderpad=5)
        fig.add_vline(x=0, line=dict(color=P["grid"], width=1))
        sh(f"Simulated one-day P&L · {n:,} paths")
        show(fig, P, 560, hovermode="x unified",
             xaxis=dict(title="P&L (USD)", tickformat="$,.0f", showgrid=False, hoverformat="$,.0f"),
             yaxis=dict(ticksuffix="%", showgrid=True, griddash="dot", range=[0, y.max() * 1.15], zeroline=False))

    elif view == "Tail":
        a, b = st.columns([1, 1.5], gap="medium")
        adds = [(m, v) for m, v, l in zip(MKTS, S["comp"], live) if l and v > 0]
        with a:
            sh("Share of tail")
            fig = go.Figure(go.Pie(labels=[NAMES[m] for m, _ in adds], values=[v for _, v in adds], hole=.68, sort=True,
                                   marker=dict(colors=[MCOL[m] for m, _ in adds], line=dict(color=P["card"], width=3)),
                                   textinfo="percent", textfont=dict(size=11, color="#fff"),
                                   hovertemplate="<b>%{label}</b><br>%{value:$,.0f} · %{percent}<extra></extra>"))
            fig.add_annotation(text=f"<span style='font-size:10px;color:{P['dim']}'>CVaR</span><br><b>{usd(S['cvar'])}</b>",
                               showarrow=False, font=dict(size=18, color=P["ink"]))
            show(fig, P, 380, legend=True, legend_y=-0.05, legend_x=0.5, legend_xanchor="center")
        with b:
            sh("Component CVaR")
            fig = go.Figure(go.Bar(x=[f"{m}" for m in MKTS], y=S["comp"],
                                   marker=dict(color=[MCOL[m] if l else P["mute"] for m, l in zip(MKTS, live)], cornerradius=6),
                                   text=[usdk(v) if l else "" for v, l in zip(S["comp"], live)], textposition="outside",
                                   cliponaxis=False, textfont=dict(size=10.5, color=P["ink"]),
                                   customdata=[NAMES[m] for m in MKTS],
                                   hovertemplate="<b>%{customdata}</b><br>%{y:$,.0f}<extra></extra>"))
            fig.add_hline(y=0, line=dict(color=P["grid"], width=1))
            show(fig, P, 380, bargap=.4, xaxis=dict(showgrid=False), yaxis=dict(tickformat="$,.0f", griddash="dot"))
        sh("VaR and CVaR by window")
        wrows = R["wrows"]
        fig = go.Figure()
        for j, (lab, col) in enumerate([("VaR", P["acc2"]), ("CVaR", P["hi"])]):
            fig.add_trace(go.Bar(x=[r[0] for r in wrows], y=[r[j + 1] for r in wrows], name=lab,
                                 marker=dict(color=col, cornerradius=6), text=[usdk(r[j + 1]) for r in wrows],
                                 textposition="outside", cliponaxis=False, textfont=dict(size=10.5, color=P["ink"]),
                                 hovertemplate=f"{lab} %{{y:$,.0f}}<extra></extra>"))
        show(fig, P, 320, legend=True, barmode="group", bargap=.45, bargroupgap=.08,
             xaxis=dict(showgrid=False), yaxis=dict(tickformat="$,.0f", griddash="dot"))

    elif view == "Correlation":
        a, b = st.columns([1.1, 1], gap="medium")
        cm = R["cm"]
        k = len(MKTS)
        z = [[cm[i][j] if j < i else None for j in range(k - 1)] for i in range(1, k)]
        with a:
            sh(f"Correlation · {win}")
            fig = go.Figure(go.Heatmap(z=z, x=MKTS[:-1], y=MKTS[1:], zmin=-1, zmax=1, xgap=3, ygap=3, hoverongaps=False,
                                       text=[[f"{v:.2f}" if v is not None else "" for v in r] for r in z],
                                       texttemplate="<b>%{text}</b>", textfont=dict(size=11, color=P["ink"]),
                                       colorscale=[[0, P["neg"]], [.35, P["negs"]], [.5, P["card"]], [.65, P["mid"]],
                                                   [.82, P["poss"]], [1, P["pos"]]],
                                       colorbar=dict(thickness=8, len=.9, outlinewidth=0, tickfont=dict(size=10)),
                                       hovertemplate="%{y} × %{x} · %{z:.2f}<extra></extra>"))
            show(fig, P, 430, xaxis=dict(showgrid=False, constrain="domain"),
                 yaxis=dict(showgrid=False, autorange="reversed", scaleanchor="x", constrain="domain"))
        with b:
            sh("Annualised volatility")
            vols = R["vols"]
            fig = go.Figure()
            for wn, op in zip(WINDOWS, [1, .6, .3]):
                fig.add_trace(go.Bar(x=MKTS, y=vols[wn], name=wn, marker=dict(color=f"rgba({P['acc_rgb']},{op})", cornerradius=5),
                                     hovertemplate=f"{wn} %{{y:.1f}}%<extra></extra>"))
            show(fig, P, 430, legend=True, barmode="group", bargap=.3, xaxis=dict(showgrid=False),
                 yaxis=dict(ticksuffix="%", griddash="dot"))

    elif view == "Diversification":
        sh("Diversification curve")
        nx = np.linspace(1, 20, 191)
        fig = go.Figure()
        for r_, col in zip([.6, .4, .2, .1, 0], P["divc"]):
            yv = np.sqrt((1 + (nx - 1) * r_) / nx) * 100
            fig.add_trace(go.Scatter(x=nx, y=yv, mode="lines", line=dict(color=col, width=1.8, shape="spline"),
                                     hovertemplate=f"ρ {r_:.0%} · %{{x:.0f}} bets → %{{y:.0f}}%<extra></extra>"))
            fig.add_annotation(x=20, y=yv[-1], xanchor="left", xshift=8, showarrow=False, text=f"<b>ρ {r_:.0%}</b>",
                               font=dict(size=11, color=col))
        if S["rho"] is not None:
            fig.add_trace(go.Scatter(x=nx, y=np.sqrt(np.clip(1 + (nx - 1) * S["rho"], 0, None) / nx) * 100, mode="lines",
                                     line=dict(color=P["hi"], width=2, dash="dot", shape="spline"),
                                     hovertemplate=f"book ρ {S['rho']:.0%} · %{{x:.0f}} bets → %{{y:.0f}}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=[S["n"]], y=[S["r"] * 100], mode="markers", hoverinfo="skip",
                                 marker=dict(size=34, color=f"rgba({P['hi_rgb']},.15)")))
        fig.add_trace(go.Scatter(x=[S["n"]], y=[S["r"] * 100], mode="markers+text", text=["<b>Book</b>"],
                                 textposition="middle right", textfont=dict(size=12, color=P["hi"]),
                                 marker=dict(size=14, color=P["hi"], line=dict(color="#fff", width=2.5)),
                                 hovertemplate=f"{S['eff']:.1f} independent bets · %{{y:.0f}}% of undiversified risk<extra></extra>"))
        show(fig, P, 560, xaxis=dict(title="Positions", tickvals=list(range(1, 21)), range=[.6, 22.5], showgrid=False),
             yaxis=dict(title="Risk vs undiversified", ticksuffix="%", range=[0, 105], griddash="dot"))

    else:
        sh("Position breakdown")
        body = ""
        for i, m in enumerate(MKTS):
            if not live[i]:
                continue
            share = S["comp"][i] / S["cvar"] * 100 if S["cvar"] else 0
            bar = f"<span class='bar' style='width:{min(abs(share), 100) * .7:.0f}px;background:{MCOL[m]}'></span>"
            body += (f"<tr><td><b>{m}</b><span>{NAMES[m]}</span></td><td>{CONTRACT[m]}</td><td>{int(pos[i]):+,}</td>"
                     f"<td>{usd(exp[i])}</td><td>{usd(S['indiv'][i])}</td><td>{usd(S['comp'][i])}</td><td>{bar}{share:.1f}%</td></tr>")
        html("<table class='tb'><tr><th>Market</th><th>Contract</th><th>Lots</th><th>Exposure</th><th>Stand-alone VaR</th>"
             f"<th>Component CVaR</th><th>Share of tail</th></tr>{body}<tr class='tot'><td>Total</td><td></td>"
             f"<td>{int(np.abs(pos).sum()):,}</td><td>{usd(S['gross'])}</td><td>{usd(S['sum'])}</td><td>{usd(S['cvar'])}</td>"
             "<td>100%</td></tr></table>")


# ════════════════════════════════════════════════════════════════════ OPTIMISER (LP)
LP_DEFAULT = pd.DataFrame({
    "Source": ["Buyer prepayment", "Bank loan", "Revolving credit", "Own cash"],
    "Rate %": [7.5, 6.0, 7.0, 15.0],
    "Cap €m": [5.0, None, 4.0, None],
    "Type": E.TYPES,
})
LCAT = ["#b8893b", "#1f4d3a", "#7fa58f", "#b5543c"]
if THEME == "Dark":
    LCAT = DARK_LCAT


@st.cache_data(max_entries=32, show_spinner=False)
def lp_all(df, need, mult, ltv):
    base = E.lp_solve(df, need, mult, ltv)
    if base is None:
        return None, None, None
    lev = E.lp_levers(df, need, mult, ltv, base)
    grid = np.round(np.linspace(max(need * .25, .5), need * 2, 48), 3)
    recs = [[g, *r["x"], r["cost"] / g * 100, r["marginal"] * 100] for g in grid if (r := E.lp_solve(df, g, mult, ltv))]
    return base, lev, recs


def optimiser():
    ss = st.session_state
    ss.setdefault("lp", {"need": 12.0, "mult": 2.0, "ltv": 60, "src": LP_DEFAULT.copy()})
    ss.setdefault("lp_v", 0)
    i = ss.lp

    @st.dialog("Financing inputs", width="large")
    def lp_dialog():
        v = ss.lp_v
        c1, c2 = st.columns([1.5, 1], gap="large")
        with c1:
            src = st.data_editor(i["src"], key=f"lp_ed{v}", hide_index=True, width="stretch",
                                 column_order=["Source", "Rate %", "Cap €m"], column_config={
                                     "Source": st.column_config.TextColumn(disabled=True),
                                     "Rate %": st.column_config.NumberColumn(format="%.2f", min_value=0.0, max_value=100.0, step=.25),
                                     "Cap €m": st.column_config.NumberColumn(format="%.1f", min_value=0.0)})
            need = st.number_input("Cargo to finance (€m)", 1.0, 500.0, i["need"], .5, key=f"lp_need{v}")
        with c2:
            mult = st.slider("Bank rule · debt ≤ × own cash", .5, 6.0, i["mult"], .25, format="%.2fx", key=f"lp_mult{v}")
            ltv = st.slider("Bank lends % of cargo not prepaid", 0, 100, i["ltv"], 5, format="%d%%", key=f"lp_ltv{v}")
            if st.button("Solve", type="primary", width="stretch"):
                ss.lp = {"need": need, "mult": mult, "ltv": ltv, "src": src.copy()}
                ss.lp_v += 1
                st.rerun()
            if st.button("Reset", width="stretch"):
                ss.lp = {"need": 12.0, "mult": 2.0, "ltv": 60, "src": LP_DEFAULT.copy()}
                ss.lp_v += 1
                st.rerun()

    with st.sidebar:
        html("<div class='sbh'>Cocoa cargo · funding</div>")
        if st.button("Inputs", width="stretch"):
            lp_dialog()
        html(f"<div class='sbh'>Rules</div>"
             f"<div class='sbr'><span>To finance</span><span>€{i['need']:g}m</span></div>"
             f"<div class='sbr'><span>Leverage</span><span>{i['mult']:g}× own cash</span></div>"
             f"<div class='sbr'><span>Loan to value</span><span>{i['ltv']}%</span></div>"
             "<div class='sbh'>Sources</div>"
             + "".join(f"<div class='sbr'><span>{s}</span><span>{r:g}%{'' if pd.isna(c) else f' · ≤ €{c:g}m'}</span></div>"
                       for s, r, c in zip(i["src"]["Source"], i["src"]["Rate %"], i["src"]["Cap €m"])))

    need, mult, ltv = i["need"], i["mult"], i["ltv"] / 100
    df = i["src"].dropna(subset=["Rate %"]).copy().reset_index(drop=True)
    df["Cap €m"] = pd.to_numeric(df["Cap €m"], errors="coerce")
    base, lev, recs = lp_all(df, need, mult, ltv)
    if base is None:
        st.error("No feasible mix under these caps and rules.")
        return
    df["Amount"] = base["x"]
    df["Cost €k"] = df["Amount"] * df["Rate %"] * 10
    df["Real %"] = E.lp_real_cost(df, mult, ltv, base["lev_binding"], base["ltv_binding"])
    df["Col"] = LCAT[:len(df)]
    blended, marg = base["cost"] / need, base["marginal"]
    top = lev.iloc[-1] if len(lev) else None
    binding = (["Leverage"] if base["lev_binding"] else []) + (["Loan to value"] if base["ltv_binding"] else []) \
        + [f"{s} cap" for s in base["caps_binding"]]

    html(f"<div class='title'>Financing <b>€{need:g}m</b> cocoa cargo costs <b>€{base['cost']:.2f}m</b> a year</div>")
    kpis([("Blended rate", f"{blended:.2%}", f"€{base['cost'] * 1000:,.0f}k a year", True),
          ("Next €1m", f"{marg:.2%}", "hurdle for new trades", False),
          ("Rules binding", f"{len(binding)}", " · ".join(binding) or "none", False),
          ("Best lever", f"€{top['Saving €k']:,.1f}k" if top is not None else "—",
           top["Lever"] if top is not None else "", False)])

    a, b = st.columns([1.5, 1], gap="medium")
    with a:
        sh("Optimal mix")
        r = df.iloc[::-1]
        fig = go.Figure(go.Bar(x=r["Amount"], y=[f"{s}  ·  {v:g}%" for s, v in zip(r["Source"], r["Rate %"])], orientation="h",
                               marker=dict(color=r["Col"], cornerradius=6), text=[f"€{v:.2f}m" for v in r["Amount"]],
                               textposition="outside", cliponaxis=False, textfont=dict(color=P["ink"], size=11.5),
                               customdata=np.c_[r["Cost €k"], r["Real %"]],
                               hovertemplate="<b>%{y}</b><br>€%{x:.2f}m · €%{customdata[0]:,.0f}k a year"
                                             "<br>real %{customdata[1]:.2f}%<extra></extra>"))
        show(fig, P, 340, xaxis=dict(title="€m", range=[0, df["Amount"].max() * 1.25], griddash="dot"),
             yaxis=dict(showgrid=False), bargap=.35)
    with b:
        sh("Where the cost goes")
        p = df[df["Cost €k"] > .05]
        fig = go.Figure(go.Pie(labels=p["Source"], values=p["Cost €k"], hole=.68, sort=False,
                               marker=dict(colors=p["Col"], line=dict(color=P["card"], width=3)),
                               textinfo="percent", textfont=dict(color="#fff", size=11),
                               hovertemplate="<b>%{label}</b><br>€%{value:,.0f}k · %{percent}<extra></extra>"))
        fig.add_annotation(text=f"<b>€{base['cost']:.2f}m</b><br><span style='font-size:10px;color:{P['dim']}'>per year</span>",
                           showarrow=False, font=dict(size=20, color=P["ink"]))
        show(fig, P, 340, legend=True, legend_y=-0.05, legend_x=.5, legend_xanchor="center")

    a, b = st.columns(2, gap="medium")
    with a:
        sh("Headline vs real rate")
        r = df.sort_values("Real %", ascending=False)
        fig = go.Figure()
        for _, row in r.iterrows():
            fig.add_trace(go.Scatter(x=[row["Rate %"], row["Real %"]], y=[row["Source"]] * 2, mode="lines",
                                     line=dict(color=P["mute"], width=5), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=r["Rate %"], y=r["Source"], mode="markers", name="Headline",
                                 marker=dict(size=15, color=P["card"], line=dict(color=P["acc"], width=2)),
                                 hovertemplate="headline %{x:.2f}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=r["Real %"], y=r["Source"], mode="markers+text", name="Real",
                                 marker=dict(size=15, color=list(r["Col"])), text=[f"   {v:.2f}%" for v in r["Real %"]],
                                 textposition="middle right", textfont=dict(color=P["ink"], size=11),
                                 hovertemplate="real %{x:.2f}%<extra></extra>"))
        show(fig, P, 320, legend=True, xaxis=dict(ticksuffix="%", griddash="dot"), yaxis=dict(showgrid=False))
    with b:
        sh("Value of loosening each rule")
        if lev.empty:
            st.info("No caps or rules to loosen.")
        else:
            mx = lev["Saving €k"].max()
            fig = go.Figure(go.Bar(x=lev["Saving €k"], y=lev["Lever"], orientation="h",
                                   marker=dict(color=[P["acc"] if v == mx and v > 0 else (P["hi"] if v > .5 else P["mute"])
                                                      for v in lev["Saving €k"]], cornerradius=6),
                                   text=[f"€{v:,.1f}k" for v in lev["Saving €k"]], textposition="outside", cliponaxis=False,
                                   textfont=dict(color=P["ink"], size=11.5),
                                   hovertemplate="<b>%{y}</b><br>saves €%{x:,.1f}k a year<extra></extra>"))
            show(fig, P, 320, xaxis=dict(title="€k saved a year", range=[0, max(mx * 1.3, 1)], griddash="dot"),
                 yaxis=dict(showgrid=False), bargap=.4)

    sh("As the cargo grows")
    if recs:
        sens = pd.DataFrame(recs, columns=["Need", *df["Source"], "Blended", "Marginal"])
        a, b = st.columns(2, gap="medium")
        with a:
            fig = go.Figure()
            for s, col in zip(df["Source"], df["Col"]):
                fig.add_trace(go.Scatter(x=sens["Need"], y=sens[s], name=s, stackgroup="one", mode="lines",
                                         line=dict(width=.6, color=col), fillcolor=col, hovertemplate="€%{y:.2f}m"))
            fig.add_vline(x=need, line=dict(color=P["dim"], dash="dot", width=1))
            show(fig, P, 340, legend=True, hovermode="x unified",
                 xaxis=dict(title="Cargo to finance (€m)", tickprefix="€", ticksuffix="m", showgrid=False),
                 yaxis=dict(title="€m by source", griddash="dot"))
        with b:
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=sens["Need"], y=sens["Blended"], name="Blended", line=dict(color=P["acc"], width=2.6),
                                     hovertemplate="%{y:.2f}%"))
            fig.add_trace(go.Scatter(x=sens["Need"], y=sens["Marginal"], name="Next €", line=dict(color=P["hi"], width=2.2, shape="hv"),
                                     hovertemplate="%{y:.2f}%"))
            fig.add_vline(x=need, line=dict(color=P["dim"], dash="dot", width=1))
            show(fig, P, 340, legend=True, hovermode="x unified",
                 xaxis=dict(title="Cargo to finance (€m)", tickprefix="€", ticksuffix="m", showgrid=False),
                 yaxis=dict(title="Rate", ticksuffix="%", griddash="dot"))

    sh("The programme")
    a, b = st.columns([1, 1], gap="large")
    with a:
        chips = [("Leverage", base["lev_binding"]), ("Loan to value", base["ltv_binding"])] + \
                [(f"{s} cap", s in base["caps_binding"]) for s, c in zip(df["Source"], df["Cap €m"]) if not pd.isna(c)]
        html("<div class='chips'>" + "".join(f"<span class='chip{' on' if on else ''}'>{t}</span>" for t, on in chips) + "</div>")
    with b:
        st.latex(r"\min \textstyle\sum_i r_i x_i \quad \text{s.t.}\quad \sum_i x_i = N,\; 0 \le x_i \le \bar{x}_i")
        st.latex(r"x_{\text{loan}} \le a\,(N - x_{\text{prepay}}),\qquad x_{\text{loan}} + x_{\text{rev}} \le k\,x_{\text{equity}}")


# ════════════════════════════════════════════════════════════════════ REGIMES (HMM)
@st.cache_resource(ttl=3600, show_spinner="Loading regimes")
def hmm_all(asof):
    """Out-of-sample regime probabilities from build_data.py (quarterly refit on the prior 5 years)."""
    import json
    rg = pd.read_parquet(DATA.parent / "regimes.parquet")
    mod = json.loads((DATA.parent / "regimes_model.json").read_text())
    out = {}
    for m in MKTS:
        g = rg[rg["market"] == m].set_index("Date").sort_index()
        r = np.log(d[f"{m}_px"].dropna()).diff()
        v20, v120 = r.rolling(20).std().iloc[-1], r.rolling(120).std().iloc[-1]
        out[m] = dict(M={k: np.array(v) for k, v in mod[m].items()}, X=g[["ret", "vol"]],
                      p=g[["p0", "p1", "p2"]].values, px=d[f"{m}_px"].reindex(g.index), ratio=float(v20 / v120))
    return out


@st.cache_data(max_entries=16, show_spinner=False)
def tracks(asof, thr, conf, dwell):
    H = hmm_all(asof)
    return {m: E.track(H[m]["p"], thr, conf, dwell) for m in MKTS}


def regimes():
    with st.sidebar:
        html("<div class='sbh'>Market</div>")
        mk = st.selectbox("Market", MKTS, key="hm_m", format_func=lambda m: f"{m} · {NAMES[m]}", label_visibility="collapsed")
        hist = seg("History", ["2Y", "5Y", "10Y", "All"], "5Y", "hm_hist")
        ss = st.session_state
        ss.setdefault("hm_rule", (.70, 2, 10))
        with st.form("hm_form", border=False):
            html("<div class='sbh'>Alert rule</div>")
            f_thr = st.slider("Probability", .50, .95, .70, .05, key="hm_thr", format="%.2f")
            f_conf = st.slider("Confirm days", 1, 5, 2, key="hm_conf")
            f_dw = st.slider("Minimum dwell", 1, 30, 10, key="hm_dwell")
            if st.form_submit_button("Apply rule", type="primary", width="stretch"):
                ss.hm_rule = (f_thr, f_conf, f_dw)
    thr, conf, dwell = ss.hm_rule
    H = dict(hmm_all(ASOF))
    TR = tracks(ASOF, thr, conf, dwell)
    cards = ""
    for m in MKTS:
        reg, al, start = TR[m]
        h = H[m] = {**H[m], "reg": reg, "alerts": al, "start": start}
        k = int(reg[-1])
        life = 1 / (1 - h["M"]["A"][k, k])
        days = len(reg) - start
        today = int(h["p"][-1].argmax())
        flag = "ALERT" if al and len(reg) - 1 - al[-1][0] < 3 else ("WATCH" if today != k else "")
        cards += (f"<div class='rc{' sel' if m == mk else ''}'>"
                  + (f"<span class='al'>{flag}</span>" if flag else "")
                  + f"<span class='c'>{m}</span><span class='n'>{NAMES[m]}</span><br>"
                  f"<span class='p' style='background:{SCOL[k]}'>{STATES[k].upper()}</span>"
                  f"<div class='m'><span>Probability</span><b>{h['p'][-1, k]:.0%}</b></div>"
                  f"<div class='m'><span>Days in</span><b>{days}</b></div>"
                  f"<div class='m'><span>Expected life</span><b>{life:.0f}d</b></div>"
                  f"<div class='m'><span>Vol 20/120</span><b>{h['ratio']:.2f}</b></div></div>")
    html(f"<div class='rg'>{cards}</div>")

    h = H[mk]
    yrs = {"2Y": 2, "5Y": 5, "10Y": 10, "All": None}[hist]
    idx = h["X"].index
    since = idx.max() - pd.DateOffset(years=yrs) if yrs else idx.min()
    msk = idx >= since
    ix, px, p, reg = idx[msk], h["px"][msk], h["p"][msk], h["reg"][msk]

    sh(f"{NAMES[mk]} · confirmed regime")
    fig = go.Figure()
    runs = np.flatnonzero(np.r_[True, reg[1:] != reg[:-1]])
    ends = np.r_[runs[1:], len(reg)]
    for s0, e0 in zip(runs, ends):
        fig.add_vrect(x0=ix[s0], x1=ix[min(e0, len(ix) - 1)], fillcolor=f"rgba({SRGB[reg[s0]]},.13)", line_width=0, layer="below")
    fig.add_trace(go.Scatter(x=ix, y=px, mode="lines", line=dict(color=P["ink"], width=1.5),
                             customdata=[STATES[k] for k in reg], hovertemplate="%{y:,.2f} · %{customdata}<extra></extra>"))
    for k in range(3):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=STATES[k],
                                 marker=dict(size=10, symbol="square", color=SCOL[k])))
    show(fig, P, 400, legend=True, hovermode="x unified", xaxis=dict(showgrid=False), yaxis=dict(griddash="dot"))

    sh("Filtered probability")
    fig = go.Figure()
    for k in range(3):
        fig.add_trace(go.Scatter(x=ix, y=p[:, k] * 100, name=STATES[k], stackgroup="p", mode="lines",
                                 line=dict(width=0, color=SCOL[k]), fillcolor=f"rgba({SRGB[k]},.75)",
                                 hovertemplate=f"{STATES[k]} %{{y:.0f}}%<extra></extra>"))
    fig.add_hline(y=thr * 100, line=dict(color="#fff", width=1, dash="dot"))
    show(fig, P, 230, hovermode="x unified", xaxis=dict(showgrid=False),
         yaxis=dict(range=[0, 100], ticksuffix="%", showgrid=False), margin=dict(t=8, b=30, l=12, r=24))

    M = h["M"]
    a, b, c = st.columns([1, 1.15, 1], gap="medium")
    with a:
        sh("Transition matrix")
        A = M["A"] * 100
        fig = go.Figure(go.Heatmap(z=A, x=STATES, y=STATES, zmin=0, zmax=100, xgap=3, ygap=3, showscale=False,
                                   colorscale=[[0, P["card"]], [.5, P["mid"]], [1, P["acc2"]]],
                                   text=[[f"{v:.1f}%" for v in r] for r in A], texttemplate="<b>%{text}</b>",
                                   textfont=dict(size=12),
                                   hovertemplate="%{y} → %{x} · %{z:.2f}%<extra></extra>"))
        show(fig, P, 330, xaxis=dict(showgrid=False, side="top", title="to"),
             yaxis=dict(showgrid=False, autorange="reversed", title="from"), margin=dict(t=40, b=12, l=12, r=12))
    with b:
        sh("State map")
        X = h["X"][msk]
        fig = go.Figure()
        st_now = p.argmax(1)
        for k in range(3):
            s = X[st_now == k]
            fig.add_trace(go.Scatter(x=s["vol"], y=s["ret"], mode="markers", name=STATES[k],
                                     marker=dict(size=4, color=SCOL[k], opacity=.45),
                                     hovertemplate=f"{STATES[k]} · vol %{{x:.1f}}% · ret %{{y:.2f}}%<extra></extra>"))
        fig.add_trace(go.Scatter(x=X["vol"].iloc[-1:], y=X["ret"].iloc[-1:], mode="markers", name="Today",
                                 marker=dict(size=13, color=P["hi"], line=dict(color="#fff", width=2))))
        show(fig, P, 330, legend=True, xaxis=dict(title="20D vol %", griddash="dot"),
             yaxis=dict(title="Daily return %", griddash="dot"))
    with c:
        sh("State profile")
        occ = np.bincount(h["reg"], minlength=3) / len(h["reg"])
        rows = "".join(
            f"<tr><td><span class='dot' style='background:{SCOL[k]}'></span>{STATES[k]}</td>"
            f"<td>{M['mu'][k, 1]:.1f}%</td><td>{M['mu'][k, 0] * 252:+.0f}%</td><td>{1 / (1 - M['A'][k, k]):.0f}d</td><td>{occ[k]:.0%}</td></tr>"
            for k in range(3))
        html(f"<table class='tb'><tr><th>State</th><th>Vol</th><th>Drift / yr</th><th>Life</th><th>Time</th></tr>{rows}</table>")

    sh("Alert log")
    al = [x for x in h["alerts"] if idx[x[0]] >= since][-12:][::-1]
    if not al:
        st.info("No alerts in this window.")
    else:
        v20 = h["X"]["vol"]
        rows = "".join(
            f"<tr><td><b>{idx[t]:%d %b %Y}</b></td>"
            f"<td><span class='dot' style='background:{SCOL[f]}'></span>{STATES[f]}</td>"
            f"<td><span class='dot' style='background:{SCOL[k]}'></span>{STATES[k]}</td>"
            f"<td>{pr:.0%}</td><td>{1 / (1 - M['A'][k, k]):.0f}d</td><td>{v20.iloc[t]:.1f}%</td></tr>"
            for t, f, k, pr in al)
        html(f"<table class='tb'><tr><th>Date</th><th>From</th><th>To</th><th>Probability</th><th>Expected life</th>"
             f"<th>20D vol</th></tr>{rows}</table>")


# ════════════════════════════════════════════════════════════════════ router
{"Monte Carlo": monte_carlo, "Physical": lambda: AP.main(embedded=True, dark=THEME == "Dark"),
 "Optimiser": optimiser, "Regimes": regimes}[nav]()
