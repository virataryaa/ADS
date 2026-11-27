"""Maths for the three tools: Monte Carlo VaR, funding LP, Gaussian HMM regimes."""
import numpy as np
import pandas as pd
from scipy.optimize import linprog

# ════════════════════════════════════════════════════════════════════ Monte Carlo
def stressed_cov(ret: pd.DataFrame, stress: float) -> np.ndarray:
    """Covariance with correlations pushed `stress` of the way toward 1."""
    sd = ret.std().values
    corr = ret.corr().values
    corr = (1 - stress) * corr + stress * np.ones_like(corr)
    return corr * np.outer(sd, sd)


def chol(cov: np.ndarray) -> np.ndarray:
    try:
        return np.linalg.cholesky(cov)
    except np.linalg.LinAlgError:
        ev, V = np.linalg.eigh(cov)
        return np.linalg.cholesky((V * np.clip(ev, 1e-12, None)) @ V.T)


def draw(n: int, k: int, t_df, seed: int = 42):
    """Standard normal shocks plus a shared chi-square scale for multivariate t (None when normal)."""
    rng = np.random.default_rng(seed)
    Z = rng.standard_normal((n, k)).astype(np.float32)
    W = None
    if t_df:
        W = (np.sqrt((t_df - 2) / t_df) / np.sqrt(rng.chisquare(t_df, size=(n, 1)) / t_df)).astype(np.float32)
    return Z, W


def simulate(Z, W, L):
    """Correlated one-day LOG returns -> simple returns, so P&L = exposure x (e^r - 1)."""
    r = Z @ L.T.astype(np.float32)
    if W is not None:
        r = r * W
    return np.expm1(r)


def book_stats(sim: np.ndarray, exp: np.ndarray, cov: np.ndarray, alpha: float = 0.01) -> dict:
    pos = exp != 0
    pnl = sim @ exp.astype(np.float32)
    cut = float(np.percentile(pnl, alpha * 100))
    var = max(-cut, 0.0)
    tail = pnl <= cut
    cvar = float(-pnl[tail].mean()) if tail.any() else var
    indiv = np.array([max(-float(np.percentile(sim[:, i] * exp[i], alpha * 100)), 0.0) if pos[i] else 0.0
                      for i in range(len(exp))])
    comp = np.where(pos, -(sim[tail] * exp[None, :]).mean(axis=0), 0.0)
    sv = exp * np.sqrt(np.diag(cov))
    r = float(np.sqrt(max(exp @ cov @ exp, 0.0)) / np.abs(sv).sum()) if np.abs(sv).sum() else 0.0
    n = int(pos.sum())
    return dict(pnl=pnl, cut=cut, var=var, cvar=cvar, indiv=indiv, sum=float(indiv.sum()),
                div=float(indiv.sum()) - var, comp=comp, r=r, n=n, gross=float(np.abs(exp).sum()),
                eff=1 / r ** 2 if r > 0 else float("nan"),
                rho=(n * r ** 2 - 1) / (n - 1) if n > 1 else None)


# ════════════════════════════════════════════════════════════════════ Linear programme
TYPES = ["Prepayment", "Secured loan", "Revolver", "Equity"]


def lp_solve(df: pd.DataFrame, need: float, mult: float, ltv: float):
    """Minimise annual cost subject to: total = need, caps, debt <= mult x equity,
    secured loan <= ltv x (need - prepaid)."""
    n = len(df)
    c = df["Rate %"].values / 100.0
    t = df["Type"].values
    A = [np.isin(t, ["Secured loan", "Revolver"]) * 1.0 - mult * (t == "Equity"),
         (t == "Secured loan") * 1.0 + ltv * (t == "Prepayment")]
    b = [0.0, ltv * need]
    bounds = [(0, None if pd.isna(cap) else float(cap)) for cap in df["Cap €m"]]
    res = linprog(c, A_ub=np.array(A), b_ub=np.array(b), A_eq=np.ones((1, n)), b_eq=[need],
                  bounds=bounds, method="highs")
    if res.status != 0:
        return None
    x = res.x
    return dict(
        x=x, cost=float(c @ x),
        marginal=float(res.eqlin.marginals[0]) + ltv * float(res.ineqlin.marginals[1]),
        lev_binding=res.ineqlin.residual[0] < 1e-7,
        ltv_binding=res.ineqlin.residual[1] < 1e-7,
        caps_binding=[df["Source"][i] for i in range(n)
                      if not pd.isna(df["Cap €m"][i]) and df["Cap €m"][i] - x[i] < 1e-7],
    )


def lp_levers(df, need, mult, ltv, base) -> pd.DataFrame:
    rows = []
    for i, cap in enumerate(df["Cap €m"]):
        if pd.isna(cap):
            continue
        d2 = df.copy()
        d2.loc[i, "Cap €m"] = cap + 1.0
        r = lp_solve(d2, need, mult, ltv)
        if r:
            rows.append((f"+€1m {df['Source'][i].lower()}", (base["cost"] - r["cost"]) * 1000))
    r = lp_solve(df, need, mult + 0.5, ltv)
    if r:
        rows.append((f"Bank rule {mult:g}x → {mult + 0.5:g}x", (base["cost"] - r["cost"]) * 1000))
    if ltv < 1:
        new = min(ltv + 0.10, 1.0)
        r = lp_solve(df, need, mult, new)
        if r:
            rows.append((f"Bank lends {ltv:.0%} → {new:.0%}", (base["cost"] - r["cost"]) * 1000))
    out = pd.DataFrame(rows, columns=["Lever", "Saving €k"])
    out["Saving €k"] = out["Saving €k"].clip(lower=0).round(1)
    return out.sort_values("Saving €k")


def lp_real_cost(df, mult, ltv, lev_binding, ltv_binding) -> np.ndarray:
    t, r = df["Type"].values, df["Rate %"].values.astype(float)
    eq = r[t == "Equity"].min() if (t == "Equity").any() else np.nan
    real = r.copy()
    if lev_binding and not np.isnan(eq):
        debt = np.isin(t, ["Secured loan", "Revolver"])
        real[debt] = (mult * r[debt] + eq) / (1 + mult)
    if ltv_binding and (t == "Secured loan").any():
        sec = real[t == "Secured loan"].min()
        repl = real[t == "Revolver"].min() if (t == "Revolver").any() else (eq if not np.isnan(eq) else sec)
        real[t == "Prepayment"] += ltv * max(repl - sec, 0.0)
    return real


# ════════════════════════════════════════════════════════════════════ Hidden Markov Model
def _logpdf(X, mu, cov):
    L = np.linalg.cholesky(cov)
    z = np.linalg.solve(L, (X - mu).T)
    return -0.5 * (z ** 2).sum(0) - np.log(np.diag(L)).sum() - 0.5 * X.shape[1] * np.log(2 * np.pi)


def _emissions(X, mu, cov):
    logB = np.column_stack([_logpdf(X, mu[k], cov[k]) for k in range(len(mu))])
    m = logB.max(1, keepdims=True)
    return np.exp(logB - m), m


def _forward(B, A, pi, prior=None):
    T, K = B.shape
    alpha, c = np.empty((T, K)), np.empty(T)
    a = (prior @ A if prior is not None else pi) * B[0]
    c[0] = a.sum(); alpha[0] = a / c[0]
    for t in range(1, T):
        a = (alpha[t - 1] @ A) * B[t]
        c[t] = a.sum(); alpha[t] = a / c[t]
    return alpha, c


def fit_hmm(X: np.ndarray, K: int = 3, n_iter: int = 150, tol: float = 1e-5, init: dict = None) -> dict:
    """Baum-Welch for a full-covariance Gaussian HMM. States come back sorted by volatility
    (feature column 1), so 0 is always the calmest and K-1 the most stressed.
    `init` warm-starts from a previous fit, so a rolling refit converges in a few iterations."""
    T, d = X.shape
    reg = 1e-4 * np.eye(d)
    if init is not None:
        mu, cov, A, pi = (init[k].copy() for k in ("mu", "cov", "A", "pi"))
    else:
        q = np.quantile(X[:, 1], np.linspace(0, 1, K + 1)[1:-1])
        lab = np.searchsorted(q, X[:, 1])
        mu = np.array([X[lab == k].mean(0) for k in range(K)])
        cov = np.array([np.cov(X[lab == k].T) + reg for k in range(K)])
        A = np.full((K, K), 0.03 / (K - 1)); np.fill_diagonal(A, 0.97)
        pi = np.full(K, 1 / K)
    prev = -np.inf
    for _ in range(n_iter):
        B, m = _emissions(X, mu, cov)
        alpha, c = _forward(B, A, pi)
        ll = np.log(c).sum() + m.sum()
        beta = np.ones((T, K))
        for t in range(T - 2, -1, -1):
            beta[t] = (A @ (B[t + 1] * beta[t + 1])) / c[t + 1]
        g = alpha * beta
        g /= g.sum(1, keepdims=True)
        xi = (alpha[:-1, :, None] * A[None] * (B[1:] * beta[1:])[:, None, :]) / c[1:, None, None]
        A = xi.sum(0); A /= A.sum(1, keepdims=True)
        pi = g[0]
        w = g.sum(0)
        mu = (g.T @ X) / w[:, None]
        for k in range(K):
            D = X - mu[k]
            cov[k] = (g[:, k, None] * D).T @ D / w[k] + reg
        if ll - prev < tol:
            break
        prev = ll
    o = np.argsort(mu[:, 1])
    return dict(mu=mu[o], cov=cov[o], A=A[np.ix_(o, o)], pi=pi[o], ll=ll)


def filtered(m: dict, X: np.ndarray, prior=None) -> np.ndarray:
    """Forward pass only: row t uses data up to and including t, never after."""
    B, _ = _emissions(X, m["mu"], m["cov"])
    return _forward(B, m["A"], m["pi"], prior)[0]


def walk_forward(X: np.ndarray, idx: pd.DatetimeIndex, fit_len: int = 1260, freq: str = "QS"):
    """Out-of-sample filtered probabilities. At each quarter start the model is refit on the previous
    `fit_len` days only, then filtered forward through that quarter with the parameters frozen.
    Rows before the first full fit window stay NaN. Also returns the latest fit for display."""
    p = np.full((len(X), 3), np.nan)
    starts = idx.searchsorted(pd.date_range(idx[0], idx[-1], freq=freq))
    bounds = list(zip(starts, list(starts[1:]) + [len(X)]))
    M, prior = None, None
    for i0, i1 in bounds:
        if i0 < fit_len or i0 >= i1:
            continue
        M = fit_hmm(X[i0 - fit_len:i0], init=M, n_iter=150 if M is None else 40)
        pp = filtered(M, X[i0:i1], prior)
        p[i0:i1], prior = pp, pp[-1]
    return M, p


def track(p: np.ndarray, thr: float = 0.70, confirm: int = 2, dwell: int = 10):
    """Confirmed regime path + alert log. A switch needs another state above `thr` for `confirm`
    days in a row, and the current regime must be at least `dwell` days old."""
    T = len(p)
    am = p.argmax(1)
    cur, start = int(am[0]), 0
    reg = np.empty(T, dtype=int)
    reg[0] = cur
    alerts = []
    for t in range(1, T):
        k = int(am[t])
        ok = (k != cur and t - start >= dwell and t + 1 >= confirm
              and all(am[t - j] == k and p[t - j, k] > thr for j in range(confirm)))
        if ok:
            alerts.append((t, cur, k, float(p[t, k])))
            cur, start = k, t
        reg[t] = cur
    return reg, alerts, start
