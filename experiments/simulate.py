"""Synthetic harness CBO vs a fixed ReAct prompt.

Not a live agent trace. Each (task, plan) has a true success probability
and a true token-cost distribution. The CBO sees only execution outcomes
and updates Beta-Binomial success counts and a log-cost mean, the way
cardinality feedback updates a histogram from realized row counts.

Writes generated/macros.tex, generated/table_*.tex, and figures/*.pdf.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

plt.rcParams.update(
    {
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.family": "serif",
        "axes.labelsize": 9,
        "xtick.labelsize": 8,
        "ytick.labelsize": 8,
        "legend.fontsize": 8,
        "axes.titlesize": 9,
    }
)

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
GEN = ROOT / "generated"
FIG.mkdir(exist_ok=True)
GEN.mkdir(exist_ok=True)

SEED = 20261210
N = 4000
WINDOW = 200

# Task mix. Names are labels for the paper, not a production taxonomy.
TASKS = ["lookup", "extract", "code-fix", "multi-hop", "tool-heavy", "ambiguous"]
TASK_P = np.array([0.22, 0.18, 0.16, 0.16, 0.14, 0.14])

# Plan catalog. Index 2 is the fixed-prompt default (a ReAct template).
PLANS = ["Direct", "Single-tool", "ReAct", "Retrieve-then-act", "Escalate"]
FIXED = 2

# True success probability p[task, plan]
P_TRUE = np.array(
    [
        # Direct  Single  ReAct  Retrieve  Escalate
        [0.92, 0.88, 0.86, 0.90, 0.93],  # lookup
        [0.55, 0.78, 0.80, 0.84, 0.86],  # extract
        [0.22, 0.48, 0.61, 0.58, 0.79],  # code-fix
        [0.18, 0.40, 0.57, 0.74, 0.81],  # multi-hop
        [0.12, 0.52, 0.64, 0.70, 0.84],  # tool-heavy
        [0.35, 0.44, 0.50, 0.62, 0.71],  # ambiguous
    ]
)

# True mean token cost c[task, plan]
C_TRUE = np.array(
    [
        [420, 980, 1850, 1620, 4100],
        [610, 1410, 2400, 1980, 5200],
        [880, 2100, 3600, 3300, 7800],
        [740, 1880, 4100, 2900, 8600],
        [690, 2400, 4700, 3500, 9200],
        [800, 1700, 3200, 2600, 7000],
    ],
    dtype=float,
)

# Log-cost noise (sigma of lognormal around the mean).
C_SIGMA = 0.28

# Weakly informative priors: success ~ Beta(1, 1); cost mean starts empty.
ALPHA0 = 1.0
BETA0 = 1.0
# Token-equivalent value of one success. At this R, Direct wins on
# lookup and Escalate/Retrieve win on hard tasks. p/c alone cheapens out.
R_SUCCESS = 40000.0


def qerror(est: float, truth: float) -> float:
    if est <= 0 or truth <= 0:
        return np.nan
    return max(est / truth, truth / est)


def draw_cost(rng: np.random.Generator, mean: float) -> float:
    # Lognormal with E[X] = mean.
    sigma = C_SIGMA
    mu = np.log(mean) - 0.5 * sigma**2
    return float(np.exp(rng.normal(mu, sigma)))


def cost_hat(logc_sum, n_obs, j: int) -> float:
    if n_obs[j] >= 1:
        return float(np.exp(logc_sum[j] / n_obs[j]))
    return float(np.median(C_TRUE[:, j]))


def pick_cbo(alpha, beta, logc_sum, n_obs, rng, kind: str) -> int:
    """Thompson-sample p, then score the plan."""
    p_s = rng.beta(alpha, beta)
    c_hat = np.array([cost_hat(logc_sum, n_obs, j) for j in range(len(PLANS))])
    if kind == "utility":
        score = R_SUCCESS * p_s - c_hat
    elif kind == "ratio":
        score = p_s / np.maximum(c_hat, 1.0)
    elif kind == "success":
        score = p_s - 1e-9 * c_hat
    else:
        raise ValueError(kind)
    return int(np.argmax(score))


def pick_oracle(task: int, kind: str) -> int:
    p = P_TRUE[task]
    c = C_TRUE[task]
    if kind == "utility":
        score = R_SUCCESS * p - c
    elif kind == "ratio":
        score = p / c
    else:
        score = p - 1e-9 * c
    return int(np.argmax(score))


def run_policy(rng, policy: str, kind: str = "utility"):
    n_task, n_plan = P_TRUE.shape
    alpha = np.full((n_task, n_plan), ALPHA0)
    beta = np.full((n_task, n_plan), BETA0)
    logc_sum = np.zeros((n_task, n_plan))
    n_obs = np.zeros((n_task, n_plan), dtype=int)

    success = np.zeros(N, dtype=int)
    cost = np.zeros(N)
    chosen = np.zeros(N, dtype=int)
    task_id = np.zeros(N, dtype=int)
    qe = np.full(N, np.nan)

    for t in range(N):
        i = int(rng.choice(n_task, p=TASK_P))
        task_id[t] = i
        if policy == "fixed":
            j = FIXED
        elif policy == "oracle":
            j = pick_oracle(i, kind)
        elif policy == "cbo":
            j = pick_cbo(alpha[i], beta[i], logc_sum[i], n_obs[i], rng, kind)
        else:
            raise ValueError(policy)

        ok = int(rng.random() < P_TRUE[i, j])
        tok = draw_cost(rng, C_TRUE[i, j])
        success[t] = ok
        cost[t] = tok
        chosen[t] = j

        alpha[i, j] += ok
        beta[i, j] += 1 - ok
        logc_sum[i, j] += np.log(tok)
        n_obs[i, j] += 1
        if n_obs[i, j] >= 3:
            chat = np.exp(logc_sum[i, j] / n_obs[i, j])
            qe[t] = qerror(chat, C_TRUE[i, j])

    return {
        "success": success,
        "cost": cost,
        "chosen": chosen,
        "task": task_id,
        "qerror": qe,
        "n_obs": n_obs,
        "alpha": alpha,
        "beta": beta,
        "logc_sum": logc_sum,
    }


def rolling(x, w=WINDOW):
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = (c[w:] - c[:-w]) / w
    return np.arange(w, len(x) + 1), out


def fmt(x, nd=3):
    return f"{x:.{nd}f}"


def main():
    rng = np.random.default_rng(SEED)
    fixed = run_policy(rng, "fixed")
    cbo = run_policy(rng, "cbo", "utility")
    oracle = run_policy(rng, "oracle", "utility")
    cbo_ratio = run_policy(rng, "cbo", "ratio")
    cbo_succ = run_policy(rng, "cbo", "success")

    def summary(run):
        s = run["success"].mean()
        tok = run["cost"].mean()
        tps = run["cost"].sum() / max(run["success"].sum(), 1)
        return s, tok, tps

    fs, ft, ftps = summary(fixed)
    cs, ct, ctps = summary(cbo)
    os_, ot, otps = summary(oracle)
    rs, rt, rtps = summary(cbo_ratio)
    ss, st, stps = summary(cbo_succ)

    q_early = np.nanmedian(cbo["qerror"][:800])
    q_late = np.nanmedian(cbo["qerror"][-800:])

    # Share of ReAct under CBO vs always-1 under fixed.
    react_share = (cbo["chosen"] == FIXED).mean()
    direct_share = (cbo["chosen"] == 0).mean()
    esc_share = (cbo["chosen"] == 4).mean()

    lift_s = cs / fs - 1.0
    save_tps = 1.0 - ctps / ftps

    macros = {
        "NDraws": f"{N:,}",
        "NTasks": str(len(TASKS)),
        "NPlans": str(len(PLANS)),
        "FixedSuccess": fmt(fs),
        "CboSuccess": fmt(cs),
        "OracleSuccess": fmt(os_),
        "FixedTokens": f"{ft:.0f}",
        "CboTokens": f"{ct:.0f}",
        "OracleTokens": f"{ot:.0f}",
        "FixedTps": f"{ftps:.0f}",
        "CboTps": f"{ctps:.0f}",
        "OracleTps": f"{otps:.0f}",
        "LiftSuccess": f"{100 * lift_s:.1f}",
        "SaveTps": f"{100 * save_tps:.1f}",
        "QerrEarly": fmt(q_early, 2),
        "QerrLate": fmt(q_late, 2),
        "ReactShare": f"{100 * react_share:.0f}",
        "DirectShare": f"{100 * direct_share:.0f}",
        "EscShare": f"{100 * esc_share:.0f}",
        "RatioSuccess": fmt(rs),
        "RatioTokens": f"{rt:.0f}",
        "RatioTps": f"{rtps:.0f}",
        "MaxpSuccess": fmt(ss),
        "MaxpTokens": f"{st:.0f}",
        "MaxpTps": f"{stps:.0f}",
        "RSuccess": f"{R_SUCCESS:.0f}",
        "Seed": str(SEED),
        "Win": str(WINDOW),
    }
    with (GEN / "macros.tex").open("w") as f:
        for k, v in macros.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")

    def emit_grid(path, values, fmtn):
        lines = [
            r"\begin{tabular}{@{}l" + "r" * len(PLANS) + r"@{}}",
            r"\toprule",
            r"Task & " + " & ".join(PLANS) + r" \\",
            r"\midrule",
        ]
        for i, name in enumerate(TASKS):
            cells = " & ".join(fmtn(values[i, j]) for j in range(len(PLANS)))
            lines.append(f"{name} & {cells} \\\\")
        lines += [r"\bottomrule", r"\end{tabular}"]
        Path(path).write_text("\n".join(lines) + "\n")

    emit_grid(GEN / "table_p.tex", P_TRUE, lambda x: f"{x:.2f}")
    emit_grid(GEN / "table_c.tex", C_TRUE, lambda x: f"{x:.0f}")

    lines = [
        r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule",
        r"Policy & Success rate & Mean tokens & Tokens / success \\",
        r"\midrule",
        rf"Fixed ReAct prompt & {fs:.3f} & {ft:.0f} & {ftps:.0f} \\",
        rf"CBO $R\hat p-\hat c$ & {cs:.3f} & {ct:.0f} & {ctps:.0f} \\",
        rf"CBO $\hat p/\hat c$ & {rs:.3f} & {rt:.0f} & {rtps:.0f} \\",
        rf"CBO max $\hat p$ & {ss:.3f} & {st:.0f} & {stps:.0f} \\",
        rf"Oracle $Rp-c$ & {os_:.3f} & {ot:.0f} & {otps:.0f} \\",
        r"\bottomrule",
        r"\end{tabular}",
    ]
    (GEN / "table_results.tex").write_text("\n".join(lines) + "\n")

    # Mix table: CBO plan share by task (last half of the run, after learning).
    half = slice(N // 2, N)
    lines = [
        r"\begin{tabular}{@{}l" + "r" * len(PLANS) + r"@{}}",
        r"\toprule",
        r"Task & " + " & ".join(PLANS) + r" \\",
        r"\midrule",
    ]
    for i, name in enumerate(TASKS):
        mask = cbo["task"][half] == i
        ch = cbo["chosen"][half][mask]
        if len(ch) == 0:
            continue
        shares = [(ch == j).mean() for j in range(len(PLANS))]
        lines.append(name + " & " + " & ".join(f"{100 * s:.0f}\\%" for s in shares) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (GEN / "table_mix.tex").write_text("\n".join(lines) + "\n")

    xs_f, ys_f = rolling(fixed["success"])
    xs_c, ys_c = rolling(cbo["success"])
    xs_o, ys_o = rolling(oracle["success"])

    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    ax.plot(xs_f, ys_f, label="Fixed ReAct", color="#555555", lw=1.4)
    ax.plot(xs_c, ys_c, label="Feedback CBO", color="#1a4f8b", lw=1.6)
    ax.plot(xs_o, ys_o, label=r"Oracle $Rp-c$", color="#2f6b3a", lw=1.2, ls="--")
    ax.set_xlabel("Tasks")
    ax.set_ylabel(f"Success rate ({WINDOW}-task window)")
    ax.set_ylim(0.35, 0.95)
    ax.legend(frameon=False, loc="lower right")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_success.pdf")
    plt.close()

    def tps_series(run):
        tps = []
        xs = []
        succ = 0.0
        tok = 0.0
        buf_s = []
        buf_c = []
        for t in range(N):
            buf_s.append(run["success"][t])
            buf_c.append(run["cost"][t])
            if len(buf_s) > WINDOW:
                buf_s.pop(0)
                buf_c.pop(0)
            if t + 1 >= WINDOW:
                s = sum(buf_s)
                tps.append(sum(buf_c) / max(s, 1))
                xs.append(t + 1)
        return np.array(xs), np.array(tps)

    xf, yf = tps_series(fixed)
    xc, yc = tps_series(cbo)
    xo, yo = tps_series(oracle)
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    ax.plot(xf, yf, label="Fixed ReAct", color="#555555", lw=1.4)
    ax.plot(xc, yc, label="Feedback CBO", color="#1a4f8b", lw=1.6)
    ax.plot(xo, yo, label=r"Oracle $Rp-c$", color="#2f6b3a", lw=1.2, ls="--")
    ax.set_xlabel("Tasks")
    ax.set_ylabel(f"Tokens per success ({WINDOW}-task window)")
    ax.legend(frameon=False)
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_tps.pdf")
    plt.close()

    q = cbo["qerror"]
    # median q-error in windows
    xs, med = [], []
    for t in range(WINDOW, N + 1, 20):
        sl = q[t - WINDOW : t]
        sl = sl[~np.isnan(sl)]
        if len(sl):
            xs.append(t)
            med.append(np.median(sl))
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    ax.plot(xs, med, color="#1a4f8b", lw=1.6)
    ax.axhline(1.0, color="#2f6b3a", ls=":", lw=1, label="perfect")
    ax.set_xlabel("Tasks")
    ax.set_ylabel(f"Median cost $q$-error ({WINDOW}-task window)")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(FIG / "fig_qerror.pdf")
    plt.close()

    # Plan mix over time for CBO
    fig, ax = plt.subplots(figsize=(5.2, 2.6))
    colors = ["#8c6d31", "#6b7c85", "#555555", "#1a4f8b", "#a33b2b"]
    step = 100
    edges = np.arange(0, N + 1, step)
    bottom = np.zeros(len(edges) - 1)
    x = edges[:-1] + step / 2
    for j, name in enumerate(PLANS):
        share = []
        for a, b in zip(edges[:-1], edges[1:]):
            share.append((cbo["chosen"][a:b] == j).mean())
        share = np.array(share)
        ax.bar(x, share, width=step * 0.9, bottom=bottom, label=name, color=colors[j])
        bottom += share
    ax.set_xlabel("Tasks")
    ax.set_ylabel("Plan share (CBO)")
    ax.set_ylim(0, 1)
    ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    fig.savefig(FIG / "fig_mix.pdf")
    plt.close()

    print("fixed", fs, ft, ftps)
    print("cbo  ", cs, ct, ctps)
    print("orcl ", os_, ot, otps)
    print("q-error", q_early, q_late)
    print("wrote", GEN, FIG)


if __name__ == "__main__":
    main()
