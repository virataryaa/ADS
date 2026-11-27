"""Collapsible 'Methodology & mathematics' sections shown at the bottom of every tab.
Each entry is a list of blocks: ("h", heading), ("p", markdown text) or ("eq", LaTeX)."""
import streamlit as st

# ── shared building blocks
_RETURNS = [
    ("h", "Returns"),
    ("p", "Daily log returns of each market's continuous, roll-adjusted price over the chosen window $W$ (20, 60 or 120 days)."),
    ("eq", r"r_{m,t}=\ln\frac{P_{m,t}}{P_{m,t-1}},\qquad \hat\sigma_m^2=\frac{1}{W-1}\sum_{t}\left(r_{m,t}-\bar r_m\right)^2,\qquad \hat\Sigma=\operatorname{cov}(r)"),
]
_SHOCKS = [
    ("h", "Correlated, fat-tailed shocks"),
    ("p", "$\\Sigma$ is factorised with a Cholesky decomposition (eigenvalues clipped at $10^{-12}$ if it is not positive definite). "
          "Independent normals are coloured by $L$. With fat tails on, one chi-square draw is shared by all markets, which gives a "
          "multivariate Student-t, rescaled so the variance is unchanged."),
    ("eq", r"\Sigma=LL^{\top},\qquad z\sim\mathcal N(0,I_k),\qquad w=\sqrt{\tfrac{\nu-2}{\nu}}\Big/\sqrt{\tfrac{\chi^2_\nu}{\nu}},\qquad r=w\,Lz,\qquad \nu=5"),
    ("p", "Log returns are converted to simple returns before P&L, so gains and losses are not distorted on large moves."),
    ("eq", r"R_m=e^{r_m}-1"),
]
_STRESS = [
    ("h", "Correlation stress"),
    ("p", "Correlations are pushed a share $s$ of the way towards 1, volatilities unchanged. The blend of two correlation matrices stays positive semi-definite."),
    ("eq", r"C_s=(1-s)\,C+s\,\mathbf 1\mathbf 1^{\top},\qquad \Sigma_s=D\,C_s\,D,\qquad D=\operatorname{diag}(\hat\sigma)"),
]
_VAR = [
    ("h", "VaR and CVaR"),
    ("p", "With $N$ simulated P&Ls, VaR is the 1st percentile with the sign flipped. CVaR (expected shortfall) is the average of the paths at or beyond it."),
    ("eq", r"\mathrm{VaR}_{99\%}=-Q_{0.01}(\mathrm{PnL}),\qquad \mathrm{CVaR}_{99\%}=-\,\mathbb E\!\left[\mathrm{PnL}\;\middle|\;\mathrm{PnL}\le Q_{0.01}\right]"),
]
_EXPOSURE = [
    ("h", "Exposure"),
    ("p", "USD exposure of a position is lots × contract multiplier × today's price in USD (LCC converted with GBPUSD)."),
    ("eq", r"e_m=n_m\,M_m\,P_m^{\$},\qquad \mathrm{PnL}=\sum_m e_m R_m=e^{\top}R"),
]

METHODS = {
    # ════════════════════════ Monte Carlo (main app)
    "mc:Distribution": _RETURNS + _STRESS + _SHOCKS + _EXPOSURE + _VAR + [
        ("h", "The curve"),
        ("p", "The P&L of all paths is binned into 180 bins between the 0.05th and 99.95th percentiles, as % of paths, then smoothed "
              "with a binomial kernel. The tail left of VaR is shaded."),
        ("eq", r"\tilde y_j=\tfrac{1}{16}\left(y_{j-2}+4y_{j-1}+6y_j+4y_{j+1}+y_{j+2}\right)"),
    ],
    "mc:Paths": _RETURNS + _SHOCKS + [
        ("h", "Multi-day paths"),
        ("p", "Each of 4,000 paths draws an independent shock per day; log returns add up, P&L is revalued on the cumulative move. "
              "Bands are cross-sectional percentiles for each day."),
        ("eq", r"\mathcal R_{m,d}=\sum_{k=1}^{d}r_{m,k},\qquad \mathrm{PnL}_d=\sum_m e_m\left(e^{\mathcal R_{m,d}}-1\right),\qquad \text{band}_p(d)=Q_p\!\left(\mathrm{PnL}_d\right)"),
        ("p", "Volatility sliders rescale each market's volatility while keeping correlations."),
        ("eq", r"k_m=\frac{\sigma^{\text{slider}}_m}{\hat\sigma_m},\qquad \Sigma'=\left(kk^{\top}\right)\odot\Sigma"),
    ],
    "mc:Tail": _VAR + [
        ("h", "Component CVaR (Euler allocation)"),
        ("p", "Each position's share of the tail is its average P&L on the tail paths. Because PnL is linear in the positions, "
              "the components add up exactly to CVaR."),
        ("eq", r"\mathrm{CVaR}_m=-\,\mathbb E\!\left[e_m R_m\;\middle|\;\mathrm{PnL}\le Q_{0.01}\right],\qquad \sum_m \mathrm{CVaR}_m=\mathrm{CVaR}"),
        ("h", "VaR by window"),
        ("p", "The same shocks (first 200,000) are re-coloured with the 20, 60 and 120-day covariance, so only the window changes."),
    ],
    "mc:Correlation": _STRESS + [
        ("h", "Correlation and volatility"),
        ("eq", r"\rho_{ij}=\frac{\hat\Sigma_{ij}}{\hat\sigma_i\hat\sigma_j},\qquad \sigma^{\text{ann}}_m=\hat\sigma_m\sqrt{252}"),
    ],
    "mc:Diversification": [
        ("h", "Stand-alone and diversified risk"),
        ("eq", r"\mathrm{VaR}^{\text{sa}}_m=-Q_{0.01}\!\left(e_mR_m\right),\qquad \text{Diversification}=\sum_m\mathrm{VaR}^{\text{sa}}_m-\mathrm{VaR}"),
        ("h", "Diversification ratio and independent bets"),
        ("p", "$r$ is portfolio volatility over the sum of stand-alone volatilities. Its inverse square is the number of independent bets; "
              "inverting the equal-correlation formula gives the book's implied average correlation."),
        ("eq", r"r=\frac{\sqrt{e^{\top}\hat\Sigma e}}{\sum_m |e_m|\hat\sigma_m},\qquad N_{\text{eff}}=\frac{1}{r^2},\qquad \bar\rho=\frac{n r^2-1}{n-1}"),
        ("h", "The curves"),
        ("p", "Risk of $n$ equal bets with common correlation $\\rho$, relative to one undiversified bet."),
        ("eq", r"\frac{\sigma_n}{\sigma_1}=\sqrt{\frac{1+(n-1)\rho}{n}}\;\xrightarrow{\,n\to\infty\,}\;\sqrt{\rho}"),
    ],
    "mc:Book": _EXPOSURE + [
        ("h", "Columns"),
        ("p", "Stand-alone VaR uses each position alone; Component CVaR is its Euler share of the book tail; share of tail = component ÷ CVaR."),
        ("eq", r"\text{Share}_m=\frac{\mathrm{CVaR}_m}{\mathrm{CVaR}}"),
    ],
    # ════════════════════════ Regimes
    "regimes": [
        ("h", "Features"),
        ("p", "Two features per day: return and 20-day realised volatility, both in percent."),
        ("eq", r"x_t=\left(100\,r_t,\;\;100\sqrt{252}\;\hat\sigma^{(20)}_t\right)"),
        ("h", "Gaussian hidden Markov model, K = 3"),
        ("p", "A hidden state $s_t$ follows a Markov chain; each state emits a bivariate normal with its own mean and full covariance."),
        ("eq", r"P(s_t=j\mid s_{t-1}=i)=A_{ij},\qquad x_t\mid s_t=k\;\sim\;\mathcal N\!\left(\mu_k,\Sigma_k\right),\qquad P(s_1=k)=\pi_k"),
        ("h", "Fitting: Baum–Welch (EM)"),
        ("p", "E-step: scaled forward–backward gives state and transition posteriors. M-step: re-estimate parameters. Repeat until the "
              "log-likelihood stops improving. States are then sorted by mean volatility: Calm < Trending < Stressed."),
        ("eq", r"\gamma_t(k)=P(s_t=k\mid x_{1:T}),\qquad \xi_t(i,j)=P(s_t=i,s_{t+1}=j\mid x_{1:T})"),
        ("eq", r"A_{ij}=\frac{\sum_t\xi_t(i,j)}{\sum_t\gamma_t(i)},\qquad \mu_k=\frac{\sum_t\gamma_t(k)\,x_t}{\sum_t\gamma_t(k)},\qquad \Sigma_k=\frac{\sum_t\gamma_t(k)(x_t-\mu_k)(x_t-\mu_k)^{\top}}{\sum_t\gamma_t(k)}"),
        ("h", "Filtered probability (no look-ahead)"),
        ("p", "Only the forward pass is used live, so each day's probability uses data up to that day."),
        ("eq", r"\alpha_t(j)\;\propto\;\mathcal N\!\left(x_t;\mu_j,\Sigma_j\right)\sum_i\alpha_{t-1}(i)\,A_{ij},\qquad \sum_j\alpha_t(j)=1"),
        ("h", "Walk-forward"),
        ("p", "At each quarter start the model is refit on the previous 1,260 days only (warm-started from the last fit), then filtered "
              "forward through the quarter with parameters frozen."),
        ("h", "Expected life and alert rule"),
        ("eq", r"\mathbb E[\text{duration}_k]=\frac{1}{1-A_{kk}}"),
        ("p", "Switch to state $k$ on day $t$ when it is the most likely state with probability above $\\theta$ for $c$ days in a row, "
              "and the current regime is at least $d$ days old (defaults $\\theta=0.70,\\;c=2,\\;d=10$)."),
        ("eq", r"\arg\max_j\alpha_{t-i}(j)=k\;\;\text{and}\;\;\alpha_{t-i}(k)>\theta\quad\forall\,i<c,\qquad t-t_{\text{last}}\ge d"),
    ],
    # ════════════════════════ Physical
    "ph:Overview": _RETURNS + _SHOCKS + [
        ("h", "Four P&L buckets"),
        ("p", "$L$ = lots, $V_m$ = USD value of one lot. Physical, hedges and prop move with futures. Basis moves with each contract's differential."),
        ("eq", r"P^{\text{phys}}=\sum_m L^{\text{ph}}_mV_mR_m,\quad P^{\text{hedge}}=\sum_m L^{\text{hd}}_mV_mR_m,\quad P^{\text{prop}}=\sum_m L^{\text{pr}}_mV_mR_m"),
        ("h", "Differential shock (demo assumptions)"),
        ("p", "Each contract's diff moves with a link to its futures ($\\rho=-0.3$), a market-wide factor ($\\kappa=60\\%$ of the rest) "
              "and its own noise, scaled by its daily diff volatility $\\delta_c$ in \\$/t. $\\tau_c$ = signed tonnes."),
        ("eq", r"\Delta d_c=\delta_c\left(\rho\,\frac{r_m}{\hat\sigma_m}+\sqrt{1-\rho^2}\;w\left(\sqrt{\kappa}\,f_m+\sqrt{1-\kappa}\,\varepsilon_c\right)\right),\qquad P^{\text{basis}}=\sum_c\tau_c\,\Delta d_c"),
        ("h", "Book risk and tail contributions"),
        ("eq", r"P=P^{\text{phys}}+P^{\text{hedge}}+P^{\text{basis}}+P^{\text{prop}},\qquad \mathrm{VaR}=-Q_{0.01}(P)"),
        ("eq", r"\mathrm{TC}_b=-\,\mathbb E\!\left[P^{b}\;\middle|\;P\le Q_{0.01}(P)\right],\qquad \sum_b\mathrm{TC}_b=\mathrm{CVaR}"),
        ("p", "Hedges get a negative tail contribution because they gain on the days physical loses."),
    ],
    "ph:Exposure": [
        ("h", "From tonnes to lots"),
        ("p", "Sign $s_c=+1$ for Buy and Stock, $-1$ for Sell. Only Fixed and Stock create price delta; PTBF has none until fixed. "
              "$t_m$ = tonnes per lot (KC 17.01, RC / CC / LCC 10)."),
        ("eq", r"L_c=\begin{cases}\dfrac{s_c\,T_c}{t_m} & \text{Fixed or Stock}\\[4pt] 0 & \text{PTBF}\end{cases},\qquad L^{\text{ph}}_m=\sum_{c\in m}L_c"),
        ("h", "Netting"),
        ("eq", r"L^{\text{net}}_m=L^{\text{ph}}_m+L^{\text{hd}}_m,\qquad L^{\text{tot}}_m=L^{\text{net}}_m+L^{\text{pr}}_m,\qquad \$\text{exp}_m=L^{\text{tot}}_mV_m"),
        ("h", "Month ladder and hedge ratio"),
        ("p", "Each contract maps to the first listed futures month on or after its shipment month. Hedge ratio per market:"),
        ("eq", r"h_m=-\frac{L^{\text{hd}}_m}{L^{\text{ph}}_m}"),
    ],
    "ph:Basis": [
        ("h", "Differential risk per contract"),
        ("eq", r"\mathrm{VaR}^{\text{basis}}_c=-Q_{0.01}\!\left(\tau_c\,\Delta d_c\right),\qquad \mathrm{TC}_c=-\,\mathbb E\!\left[\tau_c\Delta d_c\;\middle|\;P\le Q_{0.01}(P)\right]"),
        ("p", "Contracts in the same market share the factor $f_m$, so long purchases and short sales partly cancel. The share of the book tail is"),
        ("eq", r"\frac{\mathrm{TC}_{\text{basis}}}{\mathrm{CVaR}}"),
    ],
    "ph:Cash calls": _SHOCKS + [
        ("h", "Variation margin"),
        ("p", "Only exchange futures settle in cash daily: hedges plus prop."),
        ("eq", r"\mathrm{VM}=\sum_m n_mV_m\left(e^{r_m}-1\right),\qquad n_m=L^{\text{hd}}_m+L^{\text{pr}}_m,\qquad \text{Call}_{99\%}=-Q_{0.01}(\mathrm{VM})"),
        ("h", "Initial margin"),
        ("eq", r"\mathrm{IM}=\sum_m|n_m|\,\mathrm{IM}_m"),
        ("h", "20-day cash paths"),
        ("eq", r"C_d=\sum_m n_mV_m\left(e^{\mathcal R_{m,d}}-1\right),\qquad \text{Need}_{99\%}(d)=-Q_{0.01}\!\left(\min_{k\le d}C_k\right)"),
        ("p", "The running minimum is used because cash must be found at the deepest point, not at the end."),
        ("h", "Physical gain on the same paths"),
        ("eq", r"G=\mathbb E\!\left[P^{\text{phys}}+P^{\text{basis}}\;\middle|\;\mathrm{VM}\le Q_{0.01}(\mathrm{VM})\right]"),
    ],
    "ph:Book": [
        ("h", "Contract multipliers"),
        ("p", "KC is quoted in US cents per pound: one lot is 37,500 lb, so $V=P\\times 375$ dollars. RC, CC and LCC are per tonne with 10 t lots; LCC is converted from GBP."),
        ("eq", r"V_{\text{KC}}=375\,P_{\text{c/lb}},\qquad V_m=10\,P^{\$}_{m}\;\;(m\in\{\text{RC},\text{CC},\text{LCC}\})"),
        ("h", "Futures month mapping"),
        ("eq", r"\text{month}(c)=\min\{\,\ell\in\text{listed}_m:\ \ell\ge\text{shipment}_c\,\}"),
    ],
}

_CSS = """<style>
.mm-h{font-size:10px;font-weight:800;letter-spacing:.2em;text-transform:uppercase;margin:18px 0 4px;opacity:.85}
.mm-h:first-child{margin-top:4px}
[data-testid="stExpander"] .katex-display{margin:.5em 0 .9em}
</style>"""


def render(key):
    blocks = METHODS.get(key)
    if not blocks:
        return
    with st.expander("Methodology & mathematics"):
        st.markdown(_CSS, unsafe_allow_html=True)
        for kind, body in blocks:
            if kind == "h":
                st.markdown(f"<div class='mm-h'>{body}</div>", unsafe_allow_html=True)
            elif kind == "p":
                st.markdown(body)
            else:
                st.latex(body)
