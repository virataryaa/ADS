"""Physical Book Risk: Monte Carlo VaR for a physical coffee and cocoa merchant.
Futures returns are real (data/softs.parquet). The physical book, differentials and margins are DEMO assumptions."""
from pathlib import Path
from string import Template

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import engine as E

if __name__ == "__main__":
    st.set_page_config(page_title="Physical Book Risk", layout="wide", initial_sidebar_state="expanded")

# ════════════════════════════════════════════════════════════════════ constants
DATA = Path(__file__).resolve().parent / "data" / "softs.parquet"
MKTS = ["KC", "RC", "CC", "LCC"]
NAMES = {"KC": "Arabica", "RC": "Robusta", "CC": "NY Cocoa", "LCC": "London Cocoa"}
LOT = {"KC": 375, "RC": 10, "CC": 10, "LCC": 10}                    # price x LOT = USD per lot
TPL = {"KC": 17.0097, "RC": 10.0, "CC": 10.0, "LCC": 10.0}          # tonnes per lot
FMONTHS = {"KC": "HKNUZ", "RC": "FHKNUX", "CC": "HKNUZ", "LCC": "HKNUZ"}
MCODE = dict(F=1, G=2, H=3, J=4, K=5, M=6, N=7, Q=8, U=9, V=10, X=11, Z=12)
IM_DEMO = {"KC": 11_000, "RC": 2_500, "CC": 6_000, "LCC": 4_500}    # USD per lot, demo
MCOL = {"KC": "#1d3f9e", "RC": "#8a94ad", "CC": "#4f74e3", "LCC": "#a9bdf0"}
BCOL = {"Physical": "#1d3f9e", "Hedges": "#a9bdf0", "Basis": "#6b7ba3", "Prop": "#c4556b"}
WINDOWS = {"20D": 20, "60D": 60, "120D": 120}

PHYS_DEFAULT = pd.DataFrame([
    ["Brazil naturals", "Buy", "KC", 1500, "Fixed", "Mar-27", 4],
    ["Colombia washed", "Buy", "KC", 800, "PTBF", "May-27", 6],
    ["Antwerp stock (arabica)", "Stock", "KC", 300, "Fixed", "Dec-26", 3],
    ["EU roaster sale", "Sell", "KC", 1200, "Fixed", "May-27", 4],
    ["Vietnam G2", "Buy", "RC", 2000, "Fixed", "Jan-27", 3],
    ["Uganda screen 15", "Buy", "RC", 600, "PTBF", "Mar-27", 4],
    ["Asia roaster sale", "Sell", "RC", 800, "Fixed", "Mar-27", 3],
    ["Ivory Coast main crop", "Buy", "LCC", 3000, "Fixed", "Mar-27", 5],
    ["Ghana main crop", "Buy", "LCC", 1000, "Fixed", "May-27", 6],
    ["Amsterdam stock (cocoa)", "Stock", "LCC", 400, "Fixed", "Dec-26", 3],
    ["EU grinder sale", "Sell", "LCC", 2500, "Fixed", "May-27", 5],
    ["Ecuador fine flavour", "Buy", "CC", 500, "PTBF", "Mar-27", 8],
    ["US grinder sale", "Sell", "CC", 800, "Fixed", "Mar-27", 4],
], columns=["Contract", "Side", "Market", "Tonnes", "Pricing", "Shipment", "Diff vol $/t"])
HEDGE_DEFAULT = pd.DataFrame([["KC", "H27", -20], ["KC", "K27", -10], ["RC", "F27", -70], ["RC", "H27", -40],
                              ["LCC", "H27", -110], ["LCC", "K27", -60], ["CC", "H27", 70]],
                             columns=["Market", "Month", "Lots"])
PROP_DEFAULT = pd.DataFrame([["CC", 15], ["KC", -10], ["RC", 20]], columns=["Market", "Lots"])

# futures % move, differential $/t move (per market), optional origin overrides
SCENARIOS = {
    "Cocoa squeeze (2024-style)": (dict(KC=0, RC=0, CC=.30, LCC=.35), dict(KC=0, RC=0, CC=300, LCC=400), {}),
    "Brazil frost (2021-style)": (dict(KC=.25, RC=.12, CC=0, LCC=0), dict(KC=40, RC=20, CC=0, LCC=0), {"Brazil naturals": -120}),
    "Softs crash": (dict(KC=-.15, RC=-.15, CC=-.15, LCC=-.15), dict(KC=-60, RC=-40, CC=-120, LCC=-150), {}),
    "Origin diffs collapse": (dict(KC=0, RC=0, CC=0, LCC=0), dict(KC=-150, RC=-100, CC=-250, LCC=-300), {}),
    "Sharp rally, all softs": (dict(KC=.10, RC=.10, CC=.10, LCC=.10), dict(KC=0, RC=0, CC=0, LCC=0), {}),
}

P = dict(bg="#f2f5fb", card="#ffffff", ink="#0f2557", text="#1b2540", dim="#7d88a3", tick="#56617d",
             line="rgba(15,37,87,.10)", grid="rgba(15,37,87,0.06)", acc="#1d3f9e", acc2="#3b62d6",
             acc_rgb="41,82,204", hi="#6b7ba3", hi_rgb="107,123,163", wash="rgba(41,82,204,.06)",
             sb1="rgba(240,244,252,.97)", sb2="rgba(226,233,247,.96)", ring="rgba(41,82,204,.18)")
FONT = "'Plus Jakarta Sans', system-ui, sans-serif"
LIGHT = P
DARK = dict(bg="#0e1013", card="#161a1f", ink="#eef2f6", text="#cdd5de", dim="#7b8592", tick="#9ba6b3",
            line="rgba(205,220,235,.10)", grid="rgba(205,220,235,.06)", acc="#8fa5ba", acc2="#c3d1de",
            acc_rgb="159,180,199", hi="#d8b97c", hi_rgb="216,185,124", wash="rgba(159,180,199,.08)",
            sb1="rgba(22,25,30,.98)", sb2="rgba(13,15,18,.98)", ring="rgba(216,185,124,.25)")
LIGHT_MCOL, LIGHT_BCOL = dict(MCOL), dict(BCOL)
DARK_MCOL = {"KC": "#c9d4df", "RC": "#d9826c", "CC": "#d8b97c", "LCC": "#7f93a8"}
DARK_BCOL = {"Physical": "#c3d1de", "Hedges": "#66788a", "Basis": "#d8b97c", "Prop": "#d9826c"}
DARK_CSS = Template("""<style>
[data-testid="stAppViewContainer"] p,[data-testid="stAppViewContainer"] li,[data-testid="stSidebar"] p{color:$text}
[data-testid="stHeader"] *{color:$dim}
.kpi{background-image:linear-gradient(110deg,rgba(255,255,255,0) 38%,rgba(220,235,250,.10) 50%,rgba(255,255,255,0) 62%),
     linear-gradient(180deg,#1d2127 0%,#14171c 100%)!important;
     box-shadow:inset 0 1px 0 rgba(255,255,255,.05),0 6px 18px rgba(0,0,0,.35)!important}
.kpi:hover{box-shadow:inset 0 1px 0 rgba(255,255,255,.07),0 12px 28px rgba(0,0,0,.5),0 0 0 1px rgba($acc_rgb,.18)!important}
.kpi::before{background:linear-gradient(180deg,rgba(255,255,255,.06),rgba(255,255,255,0))!important}
.kpi.hi{background-image:linear-gradient(110deg,rgba(255,255,255,0) 38%,rgba(255,255,255,.35) 50%,rgba(255,255,255,0) 62%),
     linear-gradient(160deg,#dfe7ee 0%,#b3c3d2 50%,#8fa5ba 100%)!important;border:1px solid rgba(195,209,222,.6)!important}
.kpi.hi .v{color:#0e1013!important}.kpi.hi .k,.kpi.hi .s{color:rgba(14,16,19,.62)!important}
.kpi.warn .v{color:#e8917b}
.tip{background:linear-gradient(160deg,rgba(30,34,41,.97),rgba(17,20,24,.97))!important;
     box-shadow:0 1px 0 rgba(255,255,255,.05) inset,0 20px 44px rgba(0,0,0,.6),0 0 0 4px rgba($hi_rgb,.05)!important}
.tip::after{background:linear-gradient(90deg,rgba(255,255,255,0),rgba(220,235,250,.12),rgba(255,255,255,0))!important}
.tb .neg{color:#e8917b}.tb .pos{color:#9fd0b4}.tb .z{color:#4b535d}
.tag.f{background:rgba(159,180,199,.15);color:#c9d6e2}.tag.p{background:rgba(216,185,124,.16);color:#e6cc93}
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"],[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] *{color:#0e1013!important}
[data-testid="stFormSubmitButton"]>button[kind="primaryFormSubmit"],[data-testid="stFormSubmitButton"]>button[kind="primaryFormSubmit"] *,
.stButton>button[kind="primary"],.stButton>button[kind="primary"] *{color:#0e1013!important}
.stButton>button,[data-testid="stFormSubmitButton"]>button{background:$card;color:$text;border:1px solid $line}
[data-testid="stSlider"] [role="slider"]{box-shadow:0 0 0 3px $bg,0 2px 6px rgba($acc_rgb,.35)!important}
[data-baseweb="select"]>div,[data-baseweb="select"] *{color:$text!important}
[data-baseweb="popover"] li{background:$card;color:$text}
[data-testid="stExpander"] details summary,[data-testid="stExpander"] summary *{color:$ink!important}
[data-testid="stExpander"] details{background:$card!important}
[data-testid="stDataFrame"],[data-testid="stDataEditor"]{filter:invert(.91) hue-rotate(180deg) contrast(.92) brightness(1.02);border-color:rgba(205,220,235,.25)!important}
div[role="dialog"] h2,div[role="dialog"] h2 *{color:$ink!important}
</style>""")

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
.brand-s b{color:$hi}
.sbh{font-size:10px;font-weight:800;letter-spacing:.22em;text-transform:uppercase;color:$ink;margin:18px 0 6px}
.note{font-size:11.5px;color:$dim;line-height:1.5;margin-top:8px}
.cap{font-size:12px;color:$tick;line-height:1.45;margin:-4px 0 10px}
[data-testid="stExpander"] details{background:$card;border:1px solid $line!important;border-radius:16px!important;
  box-shadow:0 1px 2px rgba(0,0,0,.03),0 8px 24px rgba(0,0,0,.035)}
[data-testid="stExpander"] summary p{font-weight:800!important;font-size:12.5px!important;color:$ink!important;letter-spacing:.02em}
[data-testid="stExpander"] .katex{font-size:1.02em;color:$ink}
.mh{font-size:10px;font-weight:800;letter-spacing:.2em;text-transform:uppercase;color:$hi;margin:16px 0 2px}
.mt{font-size:12.5px;color:$tick;line-height:1.5;margin:0 0 2px}
.mt b{color:$ink}
.cap b{color:$ink}
[data-testid="stButtonGroup"] div:has(> button){display:inline-flex!important;width:fit-content;max-width:100%;padding:3px!important;gap:2px!important;
  border-radius:999px!important;flex-wrap:wrap;background:$card!important;border:1px solid $line!important;box-shadow:0 4px 16px rgba(0,0,0,.04)!important}
[data-testid="stButtonGroup"] button{background:transparent!important;border:none!important;color:$dim!important;border-radius:999px!important;
  padding:.2rem .8rem!important;min-height:1.7rem!important}
[data-testid="stButtonGroup"] button *{font-weight:700!important;font-size:12px!important;color:inherit!important}
[data-testid="stButtonGroup"] button:hover{background:$wash!important;color:$ink!important}
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"]{background:linear-gradient(180deg,$acc2,$acc)!important;color:#fff!important;
  box-shadow:0 2px 8px rgba($acc_rgb,.30)!important}
[data-testid="stButtonGroup"] button[kind="segmented_controlActive"] *{color:#fff!important}
.st-key-navbox [data-testid="stButtonGroup"] button{padding:.5rem 1.3rem!important;min-height:2.4rem!important}
.st-key-navbox [data-testid="stButtonGroup"] button *{font-size:13.5px!important}
[data-baseweb="select"]>div{background:$card!important;border:1px solid $line!important;border-radius:999px!important}
[data-testid="stSlider"] [role="slider"]{background:$acc!important;box-shadow:0 0 0 3px #fff,0 2px 6px rgba($acc_rgb,.35)!important}
[data-testid="stSliderThumbValue"]{color:$acc!important;font-weight:700!important}
[data-testid="stToggle"] [data-checked="true"]{background:$acc!important}
.stButton>button,[data-testid="stFormSubmitButton"]>button{border-radius:999px!important;font-weight:700!important;min-height:2.5rem}
[data-testid="stFormSubmitButton"]>button[kind="primaryFormSubmit"],.stButton>button[kind="primary"]{
  background:linear-gradient(180deg,$acc2,$acc)!important;color:#fff!important;border:none!important}
[data-testid="stMain"] [data-testid="stPlotlyChart"]{background:$card;border:1px solid $line;border-radius:18px;padding:8px 10px;overflow:hidden;
  box-shadow:0 1px 2px rgba(0,0,0,.03),0 8px 24px rgba(0,0,0,.035)}
[data-testid="stDataFrame"],[data-testid="stDataEditor"]{border:1px solid $line;border-radius:14px;overflow:hidden}
.kpis{display:flex;flex-wrap:wrap;gap:8px;margin:0 0 14px}
.kpi{flex:1 1 150px;position:relative;border-radius:12px;padding:7px 13px;cursor:default;
  background:linear-gradient(110deg,rgba(255,255,255,0) 38%,rgba(255,255,255,.55) 50%,rgba(255,255,255,0) 62%) no-repeat,
             linear-gradient(180deg,#ffffff 0%,#eef3fc 100%);
  background-size:260% 100%,100% 100%;background-position:160% 0,0 0;border:1px solid $line;
  box-shadow:inset 0 1px 0 #fff,0 1px 2px rgba(15,37,87,.04),0 4px 12px rgba(15,37,87,.05);
  transition:background-position .9s ease,transform .2s ease,box-shadow .2s ease}
.kpi:hover{background-position:-60% 0,0 0;transform:translateY(-1px);box-shadow:inset 0 1px 0 #fff,0 8px 22px rgba(15,37,87,.10);z-index:40}
.kpi{overflow:visible!important}.kpi::after{display:none!important}
.kpi::before{content:"";position:absolute;left:0;right:0;top:0;height:50%;pointer-events:none;border-radius:12px 12px 0 0;
  background:linear-gradient(180deg,rgba(255,255,255,.75),rgba(255,255,255,0))}
.kpi .k{position:relative;font-size:8.5px;font-weight:800;letter-spacing:.2em;text-transform:uppercase;color:$dim}
.kpi .r{position:relative;display:flex;align-items:baseline;gap:7px;margin-top:1px;white-space:nowrap}
.kpi .v{font-size:16.5px;font-weight:800;color:$ink;font-variant-numeric:tabular-nums}
.kpi .s{font-size:10.5px;color:$dim;overflow:hidden;text-overflow:ellipsis}
.kpi.hi{background:linear-gradient(110deg,rgba(255,255,255,0) 38%,rgba(255,255,255,.22) 50%,rgba(255,255,255,0) 62%) no-repeat,
             linear-gradient(160deg,#5a80ee 0%,$acc2 45%,$acc 100%);
  background-size:260% 100%,100% 100%;background-position:160% 0,0 0;border:1px solid rgba(29,63,158,.6)}
.kpi.hi:hover{background-position:-60% 0,0 0}
.kpi.hi::before{background:linear-gradient(180deg,rgba(255,255,255,.18),rgba(255,255,255,0))}
.kpi.hi .k,.kpi.hi .s{color:rgba(255,255,255,.72)}.kpi.hi .v{color:#fff}
.kpi.warn .v{color:#c4556b}
.sh{display:flex;align-items:center;gap:10px;font-size:10.5px;font-weight:800;letter-spacing:.2em;text-transform:uppercase;color:$ink;margin:20px 0 10px}
.sh::after{content:"";flex:1;height:1px;background:$line}
.sh{position:relative;cursor:default}
.sh .i{display:inline-flex;align-items:center;justify-content:center;width:15px;height:15px;border-radius:50%;font-size:9px;
  letter-spacing:0;font-weight:800;color:$hi;border:1px solid rgba($hi_rgb,.45);background:rgba($hi_rgb,.08);transition:all .2s}
.sh:hover .i{background:$hi;color:#fff;box-shadow:0 0 0 4px rgba($hi_rgb,.15)}
.tip{position:absolute;top:calc(100% + 10px);left:0;width:290px;z-index:60;pointer-events:none;opacity:0;transform:translateY(-6px) scale(.98);
  transition:opacity .22s ease,transform .22s ease;text-transform:none;letter-spacing:0;white-space:normal;text-align:left;
  background:linear-gradient(160deg,rgba(255,255,255,.97),rgba(238,243,252,.97));backdrop-filter:blur(10px);
  border:1px solid rgba($hi_rgb,.35);border-radius:14px;padding:11px 14px 12px;
  box-shadow:0 1px 0 #fff inset,0 18px 40px rgba(15,37,87,.18),0 0 0 4px rgba($hi_rgb,.06);overflow:hidden}
.tip::before{content:"";position:absolute;left:0;right:0;top:0;height:2px;background:linear-gradient(90deg,rgba($hi_rgb,0),$hi,rgba($hi_rgb,0))}
.tip::after{content:"";position:absolute;top:0;bottom:0;left:-70%;width:45%;transform:skewX(-20deg);
  background:linear-gradient(90deg,rgba(255,255,255,0),rgba(255,255,255,.7),rgba(255,255,255,0));transition:left 1.1s ease .1s}
.kpi:hover .tip,.sh:hover .tip{opacity:1;transform:translateY(0) scale(1)}
.kpi:hover .tip::after,.sh:hover .tip::after{left:130%}
.tip .t{display:block;font-size:9px;font-weight:800;letter-spacing:.18em;text-transform:uppercase;color:$hi;margin-bottom:5px}
.tip .w{display:block;font-size:12.5px;font-weight:600;color:$ink;line-height:1.45;margin-bottom:7px}
.tip .y{display:block;font-size:11.5px;font-weight:500;color:$tick;line-height:1.45;padding-top:7px;border-top:1px solid $line}
.tip .y b{color:$acc;font-weight:800}
.kpi:last-child .tip{left:auto;right:0}
.kpi.hi .tip .t{color:$hi}
[data-testid="stElementContainer"]:has(.kpis),[data-testid="stElementContainer"]:has(.sh){position:relative;z-index:30;overflow:visible!important}
[data-testid="stElementContainer"]:has(.kpis):hover,[data-testid="stElementContainer"]:has(.sh):hover{z-index:50}
[data-testid="stMarkdownContainer"]:has(.kpis),[data-testid="stMarkdownContainer"]:has(.sh){overflow:visible!important}
.title{font-size:26px;font-weight:300;color:$text;letter-spacing:-.02em;line-height:1.25;margin:2px 0 14px}
.title b{font-weight:800;color:$ink}
.tb{width:100%;border-collapse:separate;border-spacing:0;background:$card;border:1px solid $line;border-radius:16px;overflow:hidden;
  font-variant-numeric:tabular-nums;box-shadow:0 1px 2px rgba(0,0,0,.03),0 8px 24px rgba(0,0,0,.035)}
.tb th{font-size:9.5px;font-weight:800;letter-spacing:.14em;text-transform:uppercase;color:$dim;padding:9px 14px;text-align:right;border-bottom:1px solid $line;background:$wash}
.tb td{padding:8px 14px;font-size:12.5px;color:$text;text-align:right;border-bottom:1px solid $line;white-space:nowrap}
.tb th:first-child,.tb td:first-child{text-align:left}
.tb td:first-child b{color:$ink;margin-right:6px}.tb td:first-child span{color:$dim}
.tb tr:last-child td{border-bottom:none}
.tb tr.tot td{font-weight:800;color:$ink;background:$wash}
.tb .neg{color:#c4556b}.tb .pos{color:#1d3f9e}.tb .z{color:#c3cad8}
.tag{display:inline-block;padding:1px 8px;border-radius:999px;font-size:10px;font-weight:800;letter-spacing:.06em}
.tag.f{background:rgba(41,82,204,.10);color:#1d3f9e}.tag.p{background:rgba(107,123,163,.16);color:#4f5f86}
</style>""")


def html(s):
    st.markdown(s, unsafe_allow_html=True)


TIPS = {
    # Overview
    "Book VaR · 99%": ("Loss the whole book should stay under on 99 days out of 100.", "The headline number. Risk limits and capital are set on it."),
    "CVaR · 99%": ("Average loss on the worst 1% of days.", "VaR says where the bad days start. CVaR says how bad they get."),
    "Flat price VaR": ("Risk from futures price moves on physical and hedges together.", "Shows how well the hedges work. Small = well hedged."),
    "Basis VaR": ("Risk from origin differentials moving.", "Futures cannot hedge this. It is what a hedged merchant really carries."),
    "Prop VaR": ("Risk of the trading bets on their own.", "Keeps the business risk and the bets apart, with separate limits."),
    "Worst cash call": ("Cash the exchange could demand tomorrow, 1 day in 100.", "Physical gains do not pay margin. The credit line must cover this."),
    # Exposure
    "Physical delta": ("Fixed-price and stock tonnes, turned into futures lots.", "The price exposure the business creates before any hedge."),
    "Hedges": ("Futures held against the physical book.", "Should point the opposite way to physical delta."),
    "Net hedged": ("Physical lots plus hedge lots.", "What the market can still hit after hedging."),
    "Prop": ("Futures bets that are not hedges.", "Intentional risk. Judged on its own P&L and limits."),
    "Unfixed (PTBF)": ("Tonnes where only the differential is fixed.", "No price delta yet, but it becomes delta the day it is fixed."),
    # Basis
    "Basis VaR · 99%": ("Stand-alone 1-day risk from differentials.", "The part of risk hedging cannot remove."),
    "Share of book tail": ("Basis share of the average worst-1% loss.", "How much of a bad day comes from diffs rather than price."),
    "Tonnes exposed": ("All physical tonnes, fixed and PTBF.", "Every tonne carries an origin premium that can move."),
    "Net tonnes": ("Bought plus stock minus sold.", "Net long tonnes means net long the differential."),
    # Cash calls
    "Initial margin now": ("Deposit locked at the broker for open futures (demo rates).", "Cash you cannot use elsewhere. Exchanges raise it when volatility jumps."),
    "99% cash call · 1 day": ("Variation margin the exchange could take tomorrow, 1 day in 100.", "Same-day cash. Not paying it means positions get closed."),
    "99% · 5 days": ("Deepest cumulative cash outflow within 5 days, 1 path in 100.", "A rally rarely stops after one day. This is the weekly funding need."),
    "99% · 20 days": ("Deepest cumulative cash outflow within 20 days, 1 path in 100.", "Size of credit line needed to survive a month-long squeeze."),
    "Physical gain, same path": ("Average physical gain on exactly those worst-1% cash days.", "Real, but on paper. It arrives only when the goods are sold."),
}
SHTIPS = {
    "Simulated one-day P&L": ("Distribution of tomorrow's P&L for the whole book.", "Width = how much the book can swing. Red tail = the days that matter for limits."),
    "Who loses in the worst 1%": ("Each bucket's average P&L on the worst 1% of days.", "Shows what drives a bad day, and that hedges offset physical."),
    "Net delta by market": ("Lots per market: physical, hedges, net and prop.", "The first thing a risk head checks: are we open, and where?"),
    "delta by futures month": ("Net lots split by futures month.", "Flat in total but open by month = spread (calendar) risk."),
    "Differential risk by contract": ("Basis exposure contract by contract.", "Finds which origin or sale drives the diff risk."),
    "Tail contribution": ("Each contract's basis loss on the worst 1% of days.", "Negative bars are natural offsets from sales."),
    "Tomorrow's futures cash": ("Distribution of tomorrow's variation margin on futures.", "Funding view of risk. Hedged is not funded."),
    "Initial margin by market": ("Locked deposit per market.", "Where the broker holds your cash. Watch for exchange margin hikes."),
    "Cumulative cash over the next 20": ("5,000 simulated 20-day cash paths with bands.", "Sizes the credit line for a multi-day move, not just tomorrow."),
    "Physical contracts": ("Every buy, sale and stock line in the demo book.", "Change these and every tab recalculates."),
    "Futures hedges": ("Exchange futures against the physical, by month.", "Edit to test better or worse hedging."),
    "Prop positions": ("Trading bets, separate from hedges.", "Edit to see how bets change VaR and cash."),
    "How each contract maps to futures": ("Shipment month to futures month to lots.", "The bridge from tonnes to every risk number."),
}


def tip(key, table):
    if key in table:
        table = {key: table[key]}
    for k, (w, y) in table.items():
        if key.startswith(k) or k in key:
            return f"<span class='tip'><span class='t'>{key.split(' · ')[0]}</span><span class='w'>{w}</span><span class='y'><b>Why it matters:</b> {y}</span></span>"
    return ""


def sh(t, cap=None):
    tp = tip(t, SHTIPS)
    html(f"<div class='sh'>{t}{'<span class=\'i\'>i</span>' if tp else ''}{tp}</div>" + (f"<div class='cap'>{cap}</div>" if cap else ""))


def kpis(items):
    html("<div class='kpis'>" + "".join(
        f"<div class='kpi {cls}'><div class='k'>{k}</div><div class='r'><span class='v'>{v}</span><span class='s'>{s}</span></div>{tip(k, TIPS)}</div>"
        for k, v, s, cls in items) + "</div>")


def seg(label, opts, default, key, **kw):
    v = st.segmented_control(label, opts, default=default, key=key, **kw)
    return default if v is None else v


def show(fig, height=360, legend=False, **lay):
    base = dict(height=height, template="plotly_white", paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                font=dict(family=FONT, color=P["text"], size=11), showlegend=legend, margin=dict(t=18, b=40, l=12, r=24),
                legend=dict(orientation="h", y=1.08, x=0, font=dict(size=10.5, color=P["tick"]), bgcolor="rgba(0,0,0,0)"),
                hoverlabel=dict(bgcolor=P["card"], bordercolor=P["line"], font=dict(family=FONT, size=11.5, color=P["ink"])))
    base.update(lay)
    fig.update_layout(**base)
    for ax in (fig.update_xaxes, fig.update_yaxes):
        ax(tickfont=dict(size=10.5, color=P["tick"]), title_font=dict(size=11, color=P["dim"]),
           gridcolor=P["grid"], linecolor=P["grid"], zerolinecolor=P["grid"])
    st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})


usd = lambda v: f"${v:,.0f}".replace("$-", "−$")
usdk = lambda v: (f"${v / 1e6:,.2f}m" if abs(v) >= 1e6 else f"${v / 1e3:,.0f}k").replace("$-", "−$")
cls = lambda v: "neg" if v < 0 else ("pos" if v > 0 else "z")


@st.cache_resource(ttl=3600)
def load():
    d = pd.read_parquet(DATA)
    rets = pd.concat([np.log(d[f"{m}_px"].dropna()).diff().rename(m) for m in MKTS], axis=1).dropna()
    price = {m: float(d[f"{m}_usd"].dropna().iloc[-1]) for m in MKTS}
    return rets, price


RETS, PRICE = load()
LOTUSD = {m: PRICE[m] * LOT[m] for m in MKTS}
ASOF = RETS.index.max()


def fut_month(mkt, ship):
    """Shipment 'Mar-27' -> first listed futures month on or after it, e.g. 'H27'."""
    try:
        dt = pd.to_datetime("01-" + str(ship), format="%d-%b-%y")
    except (ValueError, TypeError):
        return "?"
    for add in range(0, 13):
        m = (dt.month - 1 + add) % 12 + 1
        y = dt.year + (dt.month - 1 + add) // 12
        for c in FMONTHS[mkt]:
            if MCODE[c] == m:
                return f"{c}{y % 100:02d}"
    return "?"


def mlabel(code):
    """'H27' -> sortable key."""
    try:
        return int(code[1:]) * 100 + MCODE[code[0]]
    except (KeyError, ValueError, IndexError):
        return 9999


def phys_table(ph):
    ph = ph.dropna(subset=["Market", "Tonnes"]).copy()
    ph = ph[ph["Market"].isin(MKTS)]
    sign = ph["Side"].map({"Buy": 1, "Stock": 1, "Sell": -1}).fillna(0)
    ph["Signed t"] = sign * ph["Tonnes"].astype(float)
    ph["Lots"] = np.where(ph["Pricing"] == "Fixed", ph["Signed t"] / ph["Market"].map(TPL), 0.0)
    ph["Fut month"] = [fut_month(m, s) for m, s in zip(ph["Market"], ph["Shipment"])]
    return ph.reset_index(drop=True)


def book_frames():
    ss = st.session_state
    return phys_table(ss.phys), ss.hedge.dropna(subset=["Market", "Lots"]), ss.prop.dropna(subset=["Market", "Lots"])


def lots_by(df, col="Lots"):
    return np.array([float(df.loc[df["Market"] == m, col].sum()) for m in MKTS])


# ════════════════════════════════════════════════════════════════════ simulation
@st.cache_data(max_entries=16, show_spinner="Simulating")
def simulate(phys_key, hedge_key, prop_key, win, n, t_df, asof):
    ph = pd.DataFrame(phys_key[1], columns=phys_key[0])
    hd = pd.DataFrame(hedge_key[1], columns=hedge_key[0])
    pr = pd.DataFrame(prop_key[1], columns=prop_key[0])
    ret = RETS.tail(WINDOWS[win])
    cov = E.stressed_cov(ret, 0.0)
    sd = np.sqrt(np.diag(cov))
    Z, W = E.draw(n, len(MKTS), t_df)
    logr = (Z @ E.chol(cov).T.astype(np.float32)) * (W if W is not None else 1)
    r = np.expm1(logr)                                         # simple futures returns, (n, k)
    lu = np.array([LOTUSD[m] for m in MKTS], np.float32)
    pnl_phys = r @ (lots_by(ph) * lu).astype(np.float32)
    pnl_hedge = r @ (lots_by(hd) * lu).astype(np.float32)
    pnl_prop = r @ (lots_by(pr) * lu).astype(np.float32)
    # basis: each contract's differential moves with its own noise plus a link to its futures (rho = -0.3, demo)
    rng = np.random.default_rng(7)
    rho, common = -0.3, 0.6        # demo: link to futures, and share of diff moves common to the whole market
    pnl_basis = np.zeros(n, np.float32)
    zstd = logr / sd[None, :].astype(np.float32)
    fac = rng.standard_normal((n, len(MKTS))).astype(np.float32)
    comp_basis = []
    for _, c in ph.iterrows():
        j = MKTS.index(c["Market"])
        e = np.sqrt(common) * fac[:, j] + np.sqrt(1 - common) * rng.standard_normal(n).astype(np.float32)
        shock = (rho * zstd[:, j] + np.sqrt(1 - rho ** 2) * e * (W[:, 0] if W is not None else 1)) * float(c["Diff vol $/t"])
        p = shock * float(c["Signed t"])
        pnl_basis += p
        comp_basis.append(p)
    total = pnl_phys + pnl_hedge + pnl_prop + pnl_basis
    fut_cash = pnl_hedge + pnl_prop                            # what the exchange settles in cash (variation margin)
    cut = np.percentile(total, 1)
    tail = total <= cut

    def var(x):
        return float(max(-np.percentile(x, 1), 0.0))

    lo, hi = np.percentile(total, [0.05, 99.95])
    edges = np.linspace(lo, hi, 161)
    y = np.convolve(np.histogram(total, edges)[0] / n * 100, np.array([1, 4, 6, 4, 1]) / 16, mode="same")
    clo, chi = np.percentile(fut_cash, [0.05, 99.95])
    cedges = np.linspace(clo, chi, 161)
    cy = np.convolve(np.histogram(fut_cash, cedges)[0] / n * 100, np.array([1, 4, 6, 4, 1]) / 16, mode="same")
    comp = {"Physical": pnl_phys, "Hedges": pnl_hedge, "Basis": pnl_basis, "Prop": pnl_prop}
    by_mkt_flat = r * ((lots_by(ph) + lots_by(hd) + lots_by(pr)) * lu)[None, :]
    return dict(
        var=var(total), cvar=float(-total[tail].mean()), cut=float(cut),
        var_comp={k: var(v) for k, v in comp.items()}, var_flat=var(pnl_phys + pnl_hedge), var_basis=var(pnl_basis),
        tail_comp={k: float(-v[tail].mean()) for k, v in comp.items()},
        tail_mkt=[float(-by_mkt_flat[tail, j].mean()) for j in range(len(MKTS))],
        basis_contract=[(var(p), float(-p[tail].mean())) for p in comp_basis],
        cash1=var(fut_cash), cash_q=[float(-np.percentile(fut_cash * np.sqrt(h), 1)) for h in (1, 5, 10)],
        phys_paper=float((pnl_phys + pnl_basis)[fut_cash <= np.percentile(fut_cash, 1)].mean()),
        mid=(edges[:-1] + edges[1:]) / 2, y=y, cmid=(cedges[:-1] + cedges[1:]) / 2, cy=cy,
        vol=(sd * np.sqrt(252) * 100).tolist())


@st.cache_data(max_entries=16, show_spinner="Simulating cash paths")
def cash_paths(fut_lots, win, t_df, asof, h=20, n=5000):
    """Cumulative futures cash (variation margin) over h days. Futures-only, because only futures settle in cash."""
    ret = RETS.tail(WINDOWS[win])
    L = E.chol(E.stressed_cov(ret, 0.0))
    Z, W = E.draw(n * h, len(MKTS), t_df, seed=21)
    r = Z @ L.T.astype(np.float32)
    if W is not None:
        r = r * W
    cum = np.concatenate([np.zeros((n, 1, len(MKTS)), np.float32), np.cumsum(r.reshape(n, h, len(MKTS)), axis=1)], axis=1)
    cash = (np.expm1(cum) * (np.array(fut_lots) * np.array([LOTUSD[m] for m in MKTS])).astype(np.float32)).sum(-1)
    worst = np.minimum.accumulate(cash, axis=1)          # deepest cumulative outflow so far on each path
    return dict(b=np.percentile(cash, [1, 5, 50, 95, 99], axis=0), s=cash[:50],
                peak=[float(-np.percentile(worst[:, d], 1)) for d in (1, 5, 10, 20)])


def key(df):
    return (tuple(df.columns), tuple(map(tuple, df.astype(object).where(df.notna(), None).values.tolist())))


# ════════════════════════════════════════════════════════════════════ app
def main(embedded=False, dark=None):
    """Render the physical book. Embedded = a tab inside Ten Thousand Tomorrows."""
    global P
    ss = st.session_state
    ss.setdefault("phys", PHYS_DEFAULT.copy())
    ss.setdefault("hedge", HEDGE_DEFAULT.copy())
    ss.setdefault("prop", PROP_DEFAULT.copy())
    ss.setdefault("cfg", dict(win="60D", n=100_000, t_df=5))
    if dark is None:
        with st.sidebar:
            html("<div class='sbh' style='margin-top:4px'>Theme</div>")
            dark = seg("Theme", ["Light", "Dark"], "Light", "theme", label_visibility="collapsed") == "Dark"
    P = DARK if dark else LIGHT
    MCOL.clear(); MCOL.update(DARK_MCOL if dark else LIGHT_MCOL)
    BCOL.clear(); BCOL.update(DARK_BCOL if dark else LIGHT_BCOL)
    st.markdown(CSS.substitute(P) + (DARK_CSS.substitute(P) if dark else ""), unsafe_allow_html=True)

    TABS = ["Overview", "Exposure", "Basis", "Cash calls", "Book"]
    if embedded:
        tab = seg("Tab", TABS, "Overview", "ph_tab", label_visibility="collapsed")
        html(f"<div class='brand-s' style='margin:6px 0 14px'>Physical book · {ASOF:%d %b %Y} · <b>demo book</b></div>")
    else:
        h1, h2 = st.columns([1, 1.6], vertical_alignment="center")
        with h1:
            html(f"<div class='brand'>Physical Book Risk</div><div class='brand-s'>{ASOF:%d %b %Y} · Monte Carlo · <b>demo book</b></div>")
        with h2:
            with st.container(key="navbox"):
                tab = seg("Tab", TABS, "Overview", "tab", label_visibility="collapsed")
        html("<hr>")

    with st.sidebar:
        with st.form("sim", border=False):
            html("<div class='sbh'>Simulation</div>")
            f_win = seg("Window", list(WINDOWS), ss.cfg["win"], "f_win")
            f_n = st.selectbox("Paths", [10_000, 100_000, 500_000], index=[10_000, 100_000, 500_000].index(ss.cfg["n"]),
                               format_func=lambda v: f"{v:,}")
            f_fat = st.toggle("Fat tails", value=ss.cfg["t_df"] is not None)
            if st.form_submit_button("Run simulation", type="primary", width="stretch"):
                ss.cfg = dict(win=f_win, n=f_n, t_df=5 if f_fat else None)
        html("<div class='note'>Futures returns are real market data. The physical contracts, differentials and margins are "
             "demo assumptions. Edit them in the Book tab.</div>")

    ph, hd, pr = book_frames()
    cfg = ss.cfg
    R = simulate(key(ph[["Contract", "Side", "Market", "Tonnes", "Pricing", "Shipment", "Diff vol $/t", "Signed t", "Lots"]]),
                 key(hd), key(pr), cfg["win"], cfg["n"], cfg["t_df"], ASOF)
    L_ph, L_hd, L_pr = lots_by(ph), lots_by(hd), lots_by(pr)
    L_net = L_ph + L_hd
    im_now = float(sum((abs(L_hd[j]) + abs(L_pr[j])) * IM_DEMO[m] for j, m in enumerate(MKTS)))

    # ───────────────────────────────────────────── Overview
    if tab == "Overview":
        kpis([("Book VaR · 99%", usd(R["var"]), f"1 day · {cfg['win']}", "hi"),
              ("CVaR · 99%", usd(R["cvar"]), f"{R['cvar'] / R['var']:.2f}× VaR" if R["var"] else "", ""),
              ("Flat price VaR", usd(R["var_flat"]), "physical + hedges", ""),
              ("Basis VaR", usd(R["var_basis"]), "origin differentials", ""),
              ("Prop VaR", usd(R["var_comp"]["Prop"]), "trading book", ""),
              ("Worst cash call", usd(R["cash1"]), "99% · tomorrow", "warn")])
        a, b = st.columns([1.6, 1], gap="medium")
        with a:
            sh("Simulated one-day P&L · whole book", "100,000 possible tomorrows for the whole book. The <b>red tail</b> is the worst 1%; its edge is the VaR.")
            mid, y, c = R["mid"], R["y"], R["cut"]
            yc = float(np.interp(c, mid, y))
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=np.r_[c, mid[mid > c]], y=np.r_[yc, y[mid > c]], fill="tozeroy", mode="lines",
                                     line=dict(color=P["acc2"], width=2.4, shape="spline"), fillcolor=f"rgba({P['acc_rgb']},.12)",
                                     hovertemplate="%{y:.2f}% of paths<extra></extra>"))
            fig.add_trace(go.Scatter(x=np.r_[mid[mid < c], c], y=np.r_[y[mid < c], yc], fill="tozeroy", mode="lines",
                                     line=dict(color=P["hi"], width=2.4, shape="spline"), fillcolor=f"rgba({P['hi_rgb']},.38)",
                                     hovertemplate="%{y:.2f}% of paths<extra></extra>"))
            fig.add_vline(x=c, line=dict(color=P["hi"], width=1.4))
            fig.add_annotation(x=c, y=.97, yref="paper", xanchor="right", xshift=-6, showarrow=False, text=f"<b>VaR</b> {usd(-c)}",
                               font=dict(size=11.5, color=P["hi"]), bgcolor=P["card"], borderpad=4)
            show(fig, 420, hovermode="x unified", xaxis=dict(title="P&L (USD)", tickformat="$,.0f", showgrid=False),
                 yaxis=dict(ticksuffix="%", griddash="dot", range=[0, y.max() * 1.15]))
        with b:
            sh("Who loses in the worst 1%", "Average loss of each bucket on the worst 1% of days. <b>Hedges point the other way</b> because they gain when physical loses. The bars add up to the total.")
            names = list(BCOL)
            vals = [R["tail_comp"][k] for k in names] + [R["cvar"]]
            labs = names + ["Total (CVaR)"]
            cols = [BCOL[k] for k in names] + [P["ink"]]
            fig = go.Figure(go.Bar(y=labs, x=vals, orientation="h", marker=dict(color=cols, cornerradius=6),
                                   text=[usdk(v) for v in vals], textposition="outside", cliponaxis=False,
                                   hovertemplate="%{y}: %{x:$,.0f} (+ = loss, − = offset)<extra></extra>"))
            fig.add_vline(x=0, line=dict(color=P["tick"], width=1))
            lim = max(abs(v) for v in vals) * 1.35
            show(fig, 300, xaxis=dict(tickformat="$,.0f", griddash="dot", range=[-lim, lim]), yaxis=dict(autorange="reversed"),
                 margin=dict(t=10, b=30, l=10, r=20))
            hed = 1 - R["var_flat"] / R["var_comp"]["Physical"] if R["var_comp"]["Physical"] else 0
            html(f"<div class='note'>On its own the physical book would risk <b>{usd(R['var_comp']['Physical'])}</b>. With hedges the "
                 f"flat-price risk drops to <b>{usd(R['var_flat'])}</b> ({hed:.0%} hedged). The <b>basis</b> left behind cannot be hedged with futures.</div>")

    # ───────────────────────────────────────────── Exposure
    elif tab == "Exposure":
        gross_t = ph.groupby("Market")["Tonnes"].sum().reindex(MKTS).fillna(0)
        kpis([("Physical delta", f"{L_ph.sum():+,.0f} lots", "fixed price + stock", ""),
              ("Hedges", f"{L_hd.sum():+,.0f} lots", "futures", ""),
              ("Net hedged", f"{L_net.sum():+,.0f} lots", "physical + hedges", "hi"),
              ("Prop", f"{L_pr.sum():+,.0f} lots", "trading book", ""),
              ("Unfixed (PTBF)", f"{ph.loc[ph['Pricing'] == 'PTBF', 'Tonnes'].sum():,.0f} t", "basis only, no flat delta", "")])
        sh("Net delta by market · lots", "Physical tonnes turned into futures lots, then netted against hedges. <b>Net hedged</b> is what the market can still hit.")
        body = ""
        for j, m in enumerate(MKTS):
            body += (f"<tr><td><b>{m}</b><span>{NAMES[m]}</span></td><td>{gross_t[m]:,.0f}</td>"
                     + "".join(f"<td class='{cls(v)}'>{v:+,.0f}</td>" for v in (L_ph[j], L_hd[j], L_net[j], L_pr[j], L_net[j] + L_pr[j]))
                     + f"<td>{usdk((L_net[j] + L_pr[j]) * LOTUSD[m])}</td></tr>")
        tot = [L_ph.sum(), L_hd.sum(), L_net.sum(), L_pr.sum(), (L_net + L_pr).sum()]
        body += (f"<tr class='tot'><td>Total</td><td>{gross_t.sum():,.0f}</td>" + "".join(f"<td>{v:+,.0f}</td>" for v in tot)
                 + f"<td>{usdk(sum((L_net[j] + L_pr[j]) * LOTUSD[m] for j, m in enumerate(MKTS)))}</td></tr>")
        html("<table class='tb'><tr><th>Market</th><th>Physical tonnes</th><th>Physical</th><th>Hedges</th><th>Net hedged</th>"
             f"<th>Prop</th><th>Total</th><th>Total $ exposure</th></tr>{body}</table>")
        mk = seg("Market", MKTS, "LCC", "ex_mkt")
        sh(f"{NAMES[mk]} · delta by futures month", "Same netting, month by month. A dot away from zero is open <b>calendar (spread) risk</b>, even if the total is flat.")
        months = sorted(set(ph.loc[ph["Market"] == mk, "Fut month"]) | set(hd.loc[hd["Market"] == mk, "Month"]), key=mlabel)
        pv = [ph.loc[(ph["Market"] == mk) & (ph["Fut month"] == mo), "Lots"].sum() for mo in months]
        hv = [hd.loc[(hd["Market"] == mk) & (hd["Month"] == mo), "Lots"].sum() for mo in months]
        fig = go.Figure()
        fig.add_trace(go.Bar(x=months, y=pv, name="Physical", marker=dict(color=BCOL["Physical"], cornerradius=5)))
        fig.add_trace(go.Bar(x=months, y=hv, name="Hedges", marker=dict(color=BCOL["Hedges"], cornerradius=5)))
        fig.add_trace(go.Scatter(x=months, y=np.array(pv) + np.array(hv), name="Net", mode="markers+lines",
                                 marker=dict(size=11, color=P["hi"], line=dict(color="#fff", width=2)), line=dict(color=P["hi"], width=1.5, dash="dot")))
        fig.add_hline(y=0, line=dict(color=P["grid"]))
        show(fig, 360, legend=True, barmode="relative", bargap=.4, yaxis=dict(title="Lots", griddash="dot"), xaxis=dict(showgrid=False))
        html("<div class='note'>Each fixed-price contract is mapped to the first futures month on or after its shipment month. "
             "A net that is flat in total but not by month is a spread (calendar) risk.</div>")

    # ───────────────────────────────────────────── Basis
    elif tab == "Basis":
        kpis([("Basis VaR · 99%", usd(R["var_basis"]), "stand-alone", "hi"),
              ("Share of book tail", f"{R['tail_comp']['Basis'] / R['cvar']:.0%}" if R["cvar"] else "–", "of CVaR", ""),
              ("Tonnes exposed", f"{ph['Tonnes'].sum():,.0f} t", "fixed and PTBF", ""),
              ("Net tonnes", f"{ph['Signed t'].sum():+,.0f} t", "long minus short", "")])
        sh("Differential risk by contract", "Each contract's exposure to its origin premium. Futures cannot hedge this. <b>PTBF</b> carries it too.")
        body = ""
        for i, c in ph.iterrows():
            v, tl = R["basis_contract"][i]
            tg = "<span class='tag f'>FIXED</span>" if c["Pricing"] == "Fixed" else "<span class='tag p'>PTBF</span>"
            body += (f"<tr><td><b>{c['Contract']}</b><span>{c['Market']}</span></td><td>{tg}</td><td>{c['Side']}</td>"
                     f"<td class='{cls(c['Signed t'])}'>{c['Signed t']:+,.0f}</td><td>${c['Diff vol $/t']:,.0f}</td>"
                     f"<td>{usd(v)}</td><td class='{cls(-tl)}'>{usd(tl)}</td></tr>")
        html("<table class='tb'><tr><th>Contract</th><th>Pricing</th><th>Side</th><th>Tonnes</th><th>Diff vol / day</th>"
             f"<th>Stand-alone VaR</th><th>Tail contribution</th></tr>{body}</table>")
        sh("Tail contribution · who hurts in the worst 1%", "Average basis loss per contract on the worst 1% of days. Negative bars are sales that offset the buys.")
        order = np.argsort([-x[1] for x in R["basis_contract"]])
        fig = go.Figure(go.Bar(x=[ph["Contract"][i] for i in order], y=[R["basis_contract"][i][1] for i in order],
                               marker=dict(color=[P["hi"] if R["basis_contract"][i][1] > 0 else P["acc2"] for i in order], cornerradius=6),
                               hovertemplate="%{x}<br>%{y:$,.0f}<extra></extra>"))
        show(fig, 320, xaxis=dict(showgrid=False, tickangle=-25), yaxis=dict(tickformat="$,.0f", griddash="dot"))
        html("<div class='note'>Futures hedge flat price, not the origin premium. Long physical is long the differential, "
             "short sales are short it, so buys and sales in the same market partly offset. PTBF contracts carry basis risk even "
             "though they have no flat-price delta.</div>")

    # ───────────────────────────────────────────── Cash calls
    elif tab == "Cash calls":
        CP = cash_paths(tuple((L_hd + L_pr).tolist()), cfg["win"], cfg["t_df"], ASOF)
        kpis([("Initial margin now", usdk(im_now), "demo rates · hedges + prop", ""),
              ("99% cash call · 1 day", usdk(R["cash1"]), "variation margin", "warn"),
              ("99% · 5 days", usdk(CP["peak"][1]), "simulated, cumulative", ""),
              ("99% · 20 days", usdk(CP["peak"][3]), "simulated, cumulative", ""),
              ("Physical gain, same path", usdk(R["phys_paper"]), "paper only, no cash", "")])
        a, b = st.columns([1.6, 1], gap="medium")
        with a:
            sh("Tomorrow's futures cash · variation margin", "How much cash the exchange could take or give tomorrow on hedges and prop. <b>Red</b> = the worst 1%.")
            cm, cy = R["cmid"], R["cy"]
            q = -R["cash_q"][0]
            fig = go.Figure()
            fig.add_trace(go.Scatter(x=cm[cm >= q], y=cy[cm >= q], fill="tozeroy", mode="lines", line=dict(color=P["acc2"], width=2.2, shape="spline"),
                                     fillcolor=f"rgba({P['acc_rgb']},.12)", hovertemplate="%{y:.2f}%<extra></extra>"))
            fig.add_trace(go.Scatter(x=cm[cm <= q], y=cy[cm <= q], fill="tozeroy", mode="lines", line=dict(color="#c4556b", width=2.2, shape="spline"),
                                     fillcolor="rgba(196,85,107,.35)", hovertemplate="%{y:.2f}%<extra></extra>"))
            fig.add_vline(x=q, line=dict(color="#c4556b", width=1.4))
            fig.add_annotation(x=q, y=.97, yref="paper", xanchor="right", xshift=-6, showarrow=False, text=f"<b>99% call</b> {usd(-q)}",
                               font=dict(size=11.5, color="#c4556b"), bgcolor=P["card"], borderpad=4)
            show(fig, 400, hovermode="x unified", xaxis=dict(title="Cash in (+) / out (−), USD", tickformat="$,.0f", showgrid=False),
                 yaxis=dict(ticksuffix="%", griddash="dot"))
        with b:
            sh("Initial margin by market", "Deposit locked at the broker today: lots × margin per lot (demo rates).")
            imv = [(abs(L_hd[j]) + abs(L_pr[j])) * IM_DEMO[m] for j, m in enumerate(MKTS)]
            fig = go.Figure(go.Bar(x=MKTS, y=imv, marker=dict(color=[MCOL[m] for m in MKTS], cornerradius=6),
                                   text=[usdk(v) for v in imv], textposition="outside", cliponaxis=False,
                                   hovertemplate="%{x}: %{y:$,.0f}<extra></extra>"))
            show(fig, 300, xaxis=dict(showgrid=False), yaxis=dict(tickformat="$,.0f", griddash="dot"))
            html("<div class='note'>The trap: a rally makes short hedges pay variation margin in cash today, while the matching gain "
                 "on physical stock only shows up when the cocoa or coffee is sold. Hedged is not the same as funded.</div>")
        sh("Cumulative cash over the next 20 trading days · 5,000 paths", "VM added up day by day on 5,000 paths. <b>Red dotted</b> = the 1% bad path: how deep the cash hole can get by each day.")
        B, x = CP["b"], np.arange(CP["b"].shape[1])
        fig = go.Figure()
        for path in CP["s"]:
            fig.add_trace(go.Scatter(x=x, y=path, mode="lines", line=dict(color=f"rgba({P['acc_rgb']},.13)", width=1), hoverinfo="skip", showlegend=False))
        fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[B[4], B[0][::-1]], fill="toself", fillcolor="rgba(196,85,107,.08)", line=dict(width=0), name="1–99%", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[B[3], B[1][::-1]], fill="toself", fillcolor=f"rgba({P['acc_rgb']},.18)", line=dict(width=0), name="5–95%", hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=B[2], mode="lines", name="Median", line=dict(color=P["ink"], width=2.2), hovertemplate="median %{y:$,.0f}<extra></extra>"))
        fig.add_trace(go.Scatter(x=x, y=B[0], mode="lines", name="1% (cash out)", line=dict(color="#c4556b", width=2, dash="dot"), hovertemplate="1% %{y:$,.0f}<extra></extra>"))
        fig.add_hline(y=0, line=dict(color=P["grid"]))
        show(fig, 420, legend=True, hovermode="x unified", xaxis=dict(title="Trading days ahead", showgrid=False),
             yaxis=dict(title="Cumulative cash in (+) / out (−), USD", tickformat="$,.0f", griddash="dot"))
        html("<div class='note'>Only futures (hedges and prop) settle in cash. The red dotted line is the 1% path: on 1 day in 100 "
             "the cumulative cash outflow is at least that deep by that day. Cards above show the deepest point reached, not just the end.</div>")
        with st.expander("How these numbers are calculated"):
            steps = [
                ("Learn how prices move", f"We look at how KC, RC, CC and LCC moved each day over the last <b>{cfg['win']}</b>: how big the moves were, "
                 "and how often they moved together."),
                ("Make up 100,000 tomorrows", "We use that to create 100,000 possible next days. Some calm, a few wild. Big surprise days show up "
                 "a bit more often than a textbook bell curve would allow, because real markets do that."),
                ("Work out tomorrow's margin cash", "For each made-up day: lots × value of one lot × how much the price moved. Only "
                 "<b>hedges and prop</b> count, because only exchange futures are settled in cash every day."),
                ("99% cash call · 1 day", "Line up the 100,000 results from worst to best. The cash call is where the worst 1% starts. "
                 "So on 99 days out of 100, tomorrow's cash need is smaller than this."),
                ("Initial margin", "Number of lots × the margin the exchange asks per lot (demo rates)."),
                ("20-day paths", "Same idea, but we chain 20 days together, 5,000 times, adding up the cash day by day. "
                 "The bands show the middle 90% and 98% of those paths on each day."),
                ("5- and 20-day cards", "For each path we note the deepest cash hole reached so far, not just where it ends, because the money "
                 "is needed at the worst moment. The card is the worst 1% of those holes."),
                ("Physical gain, same path", "On exactly those worst-1% cash days, how much the physical book gained on paper. "
                 "Real value, but no cash until the goods are sold."),
            ]
            html("".join(f"<div class='mh'>{i} · {t}</div><div class='mt'>{x}</div>" for i, (t, x) in enumerate(steps, 1))
                 + "<div class='mh'>Keep in mind</div><div class='mt'>We assume positions, volatility and margin rates stay the same. "
                 "In a real squeeze all three get worse, so treat these numbers as a <b>floor, not a ceiling</b>.</div>")

    # ───────────────────────────────────────────── Book
    else:
        html("<div class='title'>Edit the <b>demo book</b>, then press <b>Apply</b>. Every tab updates.</div>")
        with st.form("book"):
            sh("Physical contracts", "Every purchase, sale and stock line. Fixed and Stock count as delta, PTBF only as basis.")
            e_ph = st.data_editor(ss.phys, num_rows="dynamic", hide_index=True, width="stretch", key="ed_ph", column_config={
                "Side": st.column_config.SelectboxColumn(options=["Buy", "Sell", "Stock"], required=True),
                "Market": st.column_config.SelectboxColumn(options=MKTS, required=True),
                "Pricing": st.column_config.SelectboxColumn(options=["Fixed", "PTBF"], required=True),
                "Tonnes": st.column_config.NumberColumn(min_value=0, step=50, format="%d"),
                "Shipment": st.column_config.TextColumn(help="Mon-YY, e.g. Mar-27"),
                "Diff vol $/t": st.column_config.NumberColumn(min_value=0, step=1, help="Daily volatility of the origin differential, USD per tonne")})
            a, b = st.columns(2)
            with a:
                sh("Futures hedges", "Exchange futures against the physical. Negative = short.")
                e_hd = st.data_editor(ss.hedge, num_rows="dynamic", hide_index=True, width="stretch", key="ed_hd", column_config={
                    "Market": st.column_config.SelectboxColumn(options=MKTS, required=True),
                    "Month": st.column_config.TextColumn(help="e.g. H27"), "Lots": st.column_config.NumberColumn(step=1)})
            with b:
                sh("Prop positions", "Trading bets, kept separate from hedges.")
                e_pr = st.data_editor(ss.prop, num_rows="dynamic", hide_index=True, width="stretch", key="ed_pr", column_config={
                    "Market": st.column_config.SelectboxColumn(options=MKTS, required=True), "Lots": st.column_config.NumberColumn(step=1)})
            c1, c2 = st.columns(2)
            if c1.form_submit_button("Apply", type="primary", width="stretch"):
                ss.phys, ss.hedge, ss.prop = e_ph.reset_index(drop=True), e_hd.reset_index(drop=True), e_pr.reset_index(drop=True)
                st.rerun()
            if c2.form_submit_button("Reset to demo", width="stretch"):
                ss.phys, ss.hedge, ss.prop = PHYS_DEFAULT.copy(), HEDGE_DEFAULT.copy(), PROP_DEFAULT.copy()
                for k in ("ed_ph", "ed_hd", "ed_pr"):
                    ss.pop(k, None)
                st.rerun()
        sh("How each contract maps to futures", "Shipment month → futures month → lots. This is the bridge from tonnes to the risk numbers.")
        body = "".join(f"<tr><td><b>{c['Contract']}</b><span>{c['Market']}</span></td><td>{c['Pricing']}</td><td>{c['Shipment']}</td>"
                       f"<td>{c['Fut month']}</td><td class='{cls(c['Signed t'])}'>{c['Signed t']:+,.0f}</td>"
                       f"<td class='{cls(c['Lots'])}'>{c['Lots']:+,.1f}</td></tr>" for _, c in ph.iterrows())
        html("<table class='tb'><tr><th>Contract</th><th>Pricing</th><th>Shipment</th><th>Futures month</th><th>Tonnes</th>"
             f"<th>Lots</th></tr>{body}</table>")
        html(f"<div class='note'>Lots = signed tonnes ÷ tonnes per lot (KC {TPL['KC']:.1f} t, RC/CC/LCC 10 t). PTBF contracts get zero "
             "lots until they are fixed. Margin rates are demo values: " + ", ".join(f"{m} ${v:,}" for m, v in IM_DEMO.items()) + " per lot.</div>")


if __name__ == "__main__":
    main()
