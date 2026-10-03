#!/usr/bin/env python3
"""
make_paper_figs.py — regenerate IEEE paper figures from authoritative data
so that figure content matches the tables in main.tex exactly.
Run:  python experiments/make_paper_figs.py
Out:  paper/figures/*.pdf
"""
import os, sys, json, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.datasets import make_blobs
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from atcnd.search import search, estimate_k_n_clusters

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, '..', 'paper', 'figures')
os.makedirs(FIG, exist_ok=True)

DATA = json.load(open(os.path.join(HERE, 'results', 'authoritative.json')))
MAIN = DATA["reproduce"]["main"]
SIG = DATA["reproduce"]["significance"]
ABL_R = DATA["reproduce"]["ablation_refinement"]
ABL_H = DATA["reproduce"]["ablation_hotstart"]
EXT = DATA["reproduce"]["extended"]
PERDS = DATA["atcnd_perdataset"]
SOTA = DATA["sota_baselines"]

ORDER = ["grid", "binary", "golden_section", "ternary", "fibonacci",
         "interpolation", "exponential", "predictive"]
LABEL = {"grid": "Grid", "binary": "Binary", "golden_section": "Golden",
         "ternary": "Ternary", "fibonacci": "Fibonacci",
         "interpolation": "Interpolation", "exponential": "Exponential",
         "predictive": "Predictive"}


def save(fig, name):
    fig.savefig(os.path.join(FIG, name), bbox_inches="tight")
    plt.close(fig)


# ── fig: searchstrategies (4 strategies traverse silhouette) ─────────────
def fig_search_strategies():
    X, _ = make_blobs(n_samples=1000, n_features=50, centers=8, random_state=42)
    def f(k):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        lab = km.fit_predict(X)
        if len(set(lab)) < 2:
            return -1.0
        return float(silhouette_score(X, lab))
    show = ["grid", "binary", "golden_section", "ternary"]
    fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
    phase_colors = {"boundary": "#795548", "binary_search": "#4CAF50",
                    "golden_section": "#FF9800", "ternary_search": "#9C27B0",
                    "grid": "#607D8B", "refinement": "#E91E63",
                    "final_sweep": "#00BCD4"}
    for ax, s in zip(axes, show):
        r = search(f, 2, 30, strategy=s)
        ks = sorted(r.all_scores)
        ax.plot(ks, [r.all_scores[k] for k in ks], "-", color="#2196F3", lw=1.6)
        for e in r.search_history:
            ax.plot(e["k"], e["score"], "o", ms=4,
                    color=phase_colors.get(e.get("phase", ""), "#9E9E9E"))
        ax.axvline(r.optimal_k, color="#F44336", ls="--", lw=1.4)
        ax.set_title(f"{LABEL[s]} ({len(r.all_scores)} evals)")
        ax.set_xlabel("K"); ax.grid(alpha=.3)
    axes[0].set_ylabel("Silhouette")
    fig.suptitle("Structured search on the K-Means silhouette landscape "
                 "(SyntheticBlobs, $K_{\\mathrm{true}}$=8, range [2,30])")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "searchstrategies.pdf")


# ── fig: evalcomp (evals per strategy, K-Means + NMF) ────────────────────
def fig_evalcomp():
    ks = [LABEL[s] for s in ORDER]
    kme = [MAIN[s]["evals"] for s in ORDER]
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    x = np.arange(len(ks))
    ax.bar(x, kme, color="#2196F3", alpha=.85)
    for xi, v in zip(x, kme):
        ax.text(xi, v + 0.4, str(v), ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(ks, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Model evaluations")
    ax.set_title("K-Means (SyntheticBlobs, $K_{\\mathrm{true}}$=8, [2,30])")
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    save(fig, "evalcomp_kmeans.pdf")

    # NMF synthetic text
    nmf = json.load(open(os.path.join(HERE, 'results', 'nmf_8.json')))
    vals = [nmf[s]["evals"] for s in ORDER]
    fig, ax = plt.subplots(figsize=(7.5, 3.0))
    ax.bar(x, vals, color="#FF9800", alpha=.9)
    for xi, v in zip(x, vals):
        ax.text(xi, v + 0.4, str(v), ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(ks, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Model evaluations")
    ax.set_title("NMF topic models (synthetic text, $K_{\\mathrm{true}}$=8, [2,30])")
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    save(fig, "evalcomp_nmf.pdf")


# ── fig: significance evals (mean±std) ───────────────────────────────────
def fig_significance():
    ks = [LABEL[s] for s in ORDER]
    means = []
    stds = []
    for s in ORDER:
        ev = SIG[s]["evals"]  # "12.0±0.0"
        m, sd = ev.split("±")
        means.append(float(m)); stds.append(float(sd))
    fig, ax = plt.subplots(figsize=(7.5, 3.2))
    ax.bar(ks, means, yerr=stds, color="#4CAF50", alpha=.85,
           capsize=4, error_kw=dict(lw=1))
    for xi, v in zip(range(len(ks)), means):
        ax.text(xi, v + 0.3, f"{v:.0f}", ha="center", fontsize=8)
    ax.set_xticklabels(ks, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Evaluations (mean over 10 seeds)")
    ax.set_title("Statistical significance: evaluation counts")
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    save(fig, "significance_evals.pdf")


# ── fig: sota accuracy + evals ───────────────────────────────────────────
def fig_sota():
    dsets = ["Iris", "Wine", "Breast", "Digits", "Blobs"]
    names = {"Iris": "Iris", "Wine": "Wine", "Breast": "Breast Cancer",
             "Digits": "Digits", "Blobs": "Synth. Blobs"}
    kt = [3, 3, 2, 10, 8]
    methods = {"ATCND-binary": "#2196F3", "X-Means": "#4CAF50",
               "G-Means": "#FF9800", "Kneedle": "#9C27B0", "Gap": "#E91E63"}

    # accuracy
    fig, ax = plt.subplots(figsize=(9, 3.6))
    x = np.arange(len(dsets)); w = 0.15
    for i, (m, c) in enumerate(methods.items()):
        vals = []
        for ds in dsets:
            if m == "ATCND-binary":
                vals.append(PERDS[ds]["strategies"]["binary"]["k"])
            else:
                vals.append(SOTA[ds].get(m, {}).get("k", 0))
        ax.bar(x + (i - 2) * w, vals, w, label=m, color=c, alpha=.85)
    ax.plot(x, kt, "k--", lw=1.5, label="K_true")
    ax.set_xticks(x); ax.set_xticklabels([names[d] for d in dsets])
    ax.set_ylabel("Estimated K*")
    ax.legend(fontsize=8, ncol=3)
    ax.set_title("K* estimation across benchmark datasets")
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    save(fig, "sota_accuracy.pdf")

    # evals bar (ATCND binary/predictive vs Kneedle, Gap, BIC-GMM)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    x = np.arange(len(dsets)); w = 0.18
    rows = {"ATCND-binary": lambda ds: PERDS[ds]["strategies"]["binary"]["evals"],
            "ATCND-predictive": lambda ds: PERDS[ds]["strategies"]["predictive"]["evals"],
            "Kneedle": lambda ds: SOTA[ds]["Kneedle"]["evals"],
            "Gap": lambda ds: SOTA[ds]["Gap"]["evals"],
            "BIC-GMM": lambda ds: SOTA[ds]["BIC-GMM"]["evals"]}
    cols = ["#2196F3", "#4CAF50", "#FF9800", "#E91E63", "#9C27B0"]
    for i, (m, fn) in enumerate(rows.items()):
        vals = [fn(ds) for ds in dsets]
        ax.bar(x + (i - 2) * w, vals, w, label=m, color=cols[i], alpha=.9)
    ax.set_xticks(x); ax.set_xticklabels([names[d] for d in dsets])
    ax.set_yscale("log")
    ax.set_ylabel("Evaluations (log)")
    ax.legend(fontsize=8, ncol=3)
    ax.set_title("Evaluation count comparison")
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    save(fig, "sota_evals.pdf")


# ── fig: consistency (mean & max abs error) ──────────────────────────────
def fig_consistency():
    dsets = ["Iris", "Wine", "Breast", "Digits", "Blobs"]
    kt = {"Iris": 3, "Wine": 3, "Breast": 2, "Digits": 10, "Blobs": 8}
    errs = {}
    methods = ["ATCND-binary", "Kneedle", "X-Means", "Gap", "G-Means"]
    for m in methods:
        errs[m] = []
        for ds in dsets:
            if m == "ATCND-binary":
                k = PERDS[ds]["strategies"]["binary"]["k"]
            else:
                k = SOTA[ds][m]["k"]
            errs[m].append(abs(k - kt[ds]))
    fig, ax = plt.subplots(figsize=(8, 3.6))
    x = np.arange(len(methods))
    avg = [np.mean(v) for v in errs.values()]
    mx = [np.max(v) for v in errs.values()]
    ax.bar(x - 0.18, avg, 0.36, color="#2196F3", label="Avg |K*-K_true|")
    ax.bar(x + 0.18, mx, 0.36, color="#E91E63", label="Max |K*-K_true|")
    for xi, (a, m2) in enumerate(zip(avg, mx)):
        ax.text(xi - 0.18, a + 0.15, f"{a:.1f}", ha="center", fontsize=8)
        ax.text(xi + 0.18, m2 + 0.15, f"{m2:.0f}", ha="center", fontsize=8)
    ax.set_xticks(x); ax.set_xticklabels(methods)
    ax.set_ylabel("Absolute error")
    ax.set_title("Consistency across five datasets (ATCND never fails catastrophically)")
    ax.legend(fontsize=8)
    ax.grid(alpha=.3, axis="y")
    fig.tight_layout()
    save(fig, "consistency.pdf")


def fig_metrics():
    data = json.load(open(os.path.join(HERE, 'results', 'metrics_pkg.json')))
    dsets = ["Iris", "Wine", "BreastCancer", "Digits"]
    labels = {"Iris": "Iris", "Wine": "Wine", "BreastCancer": "Breast",
              "Digits": "Digits"}
    fig, axes = plt.subplots(2, 2, figsize=(9, 6))
    for ax, ds in zip(axes.ravel(), dsets):
        row = data[ds]
        metrics = ["silhouette", "silhouette_knee", "bic", "silhouette_drop"]
        names = ["Silhouette", "Knee", "BIC", "Drop"]
        vals = [row[m] for m in metrics]
        ax.bar(names, vals, color="#2196F3", alpha=.85)
        for xi, v in zip(range(4), vals):
            ax.text(xi, v + 0.1, str(v), ha="center", fontsize=8)
        ax.axhline(row["k_true"], color="#E91E63", ls="--", lw=1.2)
        ax.set_title(f"{labels[ds]} (K_true={row['k_true']})")
        ax.grid(alpha=.3, axis="y")
    fig.suptitle("K* under different quality metrics (ATCND framework)")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    save(fig, "metrics.pdf")


if __name__ == "__main__":
    fig_search_strategies()
    fig_evalcomp()
    fig_significance()
    fig_sota()
    fig_consistency()
    fig_metrics()
    print("figures written to", FIG)
