#!/usr/bin/env python3
"""
reproduce_paper.py — Single authoritative source of numbers for the ATCND paper.

Recomputes every quantitative table used by the IEEE manuscript with the
CURRENT atcnd package, so that all claims in the paper trace back to one
reproducible run. Outputs JSON into experiments/results/paper_results.json
and prints human-readable tables.

Run:  python experiments/reproduce_paper.py
"""
import os, sys, json, time, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))

import numpy as np
from sklearn.datasets import (load_iris, load_wine, load_breast_cancer,
                              load_digits, make_blobs)
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from atcnd.search import (search, estimate_k_n_clusters, suggest_k_range)
from atcnd.comparison import (baseline_xmeans, baseline_gmeans, baseline_kneedle,
                              baseline_gap_statistic, baseline_bic_gmm, baseline_eigengap)

OUTDIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
os.makedirs(OUTDIR, exist_ok=True)
OUTFILE = os.path.join(OUTDIR, "paper_results.json")


def _load():
    if os.path.exists(OUTFILE):
        return json.load(open(OUTFILE))
    return {}


def _save(data):
    json.dump(data, open(OUTFILE, "w"), indent=1)
    return data


def sil_factory(X, seed=42):
    def f(k):
        km = KMeans(n_clusters=k, random_state=seed, n_init=10)
        lab = km.fit_predict(X)
        if len(set(lab)) < 2:
            return -1.0
        return float(silhouette_score(X, lab))
    return f


def run_8(X, k_min=2, k_max=30, seed=42):
    strategies = ["grid", "binary", "golden_section", "ternary", "fibonacci",
                  "interpolation", "exponential", "predictive"]
    f = sil_factory(X, seed)
    hot = estimate_k_n_clusters(X, k_min, k_max)
    out = {}
    for s in strategies:
        kw = {"hot_start": hot} if s == "predictive" else {}
        r = search(f, k_min=k_min, k_max=k_max, strategy=s, **kw)
        out[s] = {"k": r.optimal_k, "score": round(float(r.optimal_score), 4),
                  "evals": len(r.all_scores)}
    return out


def sec_main():
    X, _ = make_blobs(n_samples=1000, n_features=50, centers=8, random_state=42)
    return run_8(X, 2, 30, 42)


def sec_significance(n_runs=10):
    strategies = ["grid", "binary", "golden_section", "ternary", "fibonacci",
                  "interpolation", "exponential", "predictive"]
    agg = {s: {"k": [], "score": [], "evals": []} for s in strategies}
    for run in range(n_runs):
        seed = 42 + run * 7
        X, _ = make_blobs(n_samples=500, n_features=50, centers=8, random_state=seed)
        hot = estimate_k_n_clusters(X, 2, 30)
        f = sil_factory(X, seed)
        for s in strategies:
            kw = {"hot_start": hot} if s == "predictive" else {}
            r = search(f, k_min=2, k_max=30, strategy=s, **kw)
            agg[s]["k"].append(r.optimal_k)
            agg[s]["score"].append(float(r.optimal_score))
            agg[s]["evals"].append(len(r.all_scores))
    return {s: {"k": f"{np.mean(v['k']):.1f}±{np.std(v['k']):.1f}",
                "score": f"{np.mean(v['score']):.4f}±{np.std(v['score']):.4f}",
                "evals": f"{np.mean(v['evals']):.1f}±{np.std(v['evals']):.1f}"}
            for s, v in agg.items()}


def sec_ablation_refinement():
    X, _ = make_blobs(n_samples=500, n_features=50, centers=8, random_state=42)
    f = sil_factory(X, 42)
    out = {}
    for delta in [0, 1, 2, 3, 4, 8]:
        r = search(f, k_min=2, k_max=30, strategy="binary")
        k_star, s_star = r.optimal_k, r.optimal_score
        for k in range(max(2, k_star - delta), min(30, k_star + delta) + 1):
            if k not in r.all_scores:
                sc = f(k)
                r.all_scores[k] = sc
                if sc > s_star:
                    s_star, k_star = sc, k
        out[f"Delta_{delta}"] = {"k": k_star, "score": round(float(s_star), 4),
                                 "evals": len(r.all_scores)}
    return out


def sec_ablation_hotstart():
    X, _ = make_blobs(n_samples=500, n_features=50, centers=8, random_state=42)
    f = sil_factory(X, 42)
    hot = estimate_k_n_clusters(X, 2, 30)
    out = {}
    for label, hs in [("no_hot", None), ("pca", hot), ("oracle8", 8),
                      ("pca+2", hot + 2), ("pca-2", hot - 2)]:
        r = search(f, k_min=2, k_max=30, strategy="predictive", hot_start=hs)
        out[label] = {"k": r.optimal_k, "score": round(float(r.optimal_score), 4),
                      "evals": len(r.all_scores), "hot": int(hs) if hs else None}
    return out


def sec_extended():
    X, _ = make_blobs(n_samples=500, n_features=50, centers=8, random_state=42)
    f = sil_factory(X, 42)
    out = {"dataset": "SyntheticBlobs(500,50,K=8)", "range": [2, 20]}
    baselines = {"X-Means": lambda: baseline_xmeans(X, 2, 20),
                 "G-Means": lambda: baseline_gmeans(X, 2, 20),
                 "Kneedle": lambda: baseline_kneedle(X, 2, 20),
                 "Gap": lambda: baseline_gap_statistic(X, 2, 20, n_refs=10),
                 "BIC-GMM": lambda: baseline_bic_gmm(X, 2, 20),
                 "EigenGap": lambda: baseline_eigengap(X, 2, 20)}
    for name, fn in baselines.items():
        try:
            r = fn()
            out[name] = {"k": int(r["k"]), "evals": int(r["evals"])}
        except Exception as e:
            out[name] = {"k": "ERR", "evals": "ERR", "err": str(e)[:80]}
    for s in ["binary", "predictive"]:
        r = search(f, k_min=2, k_max=20, strategy=s,
                   **({"hot_start": estimate_k_n_clusters(X, 2, 20)} if s == "predictive" else {}))
        out[f"ATCND-{s}"] = {"k": r.optimal_k, "score": round(float(r.optimal_score), 4),
                             "evals": len(r.all_scores)}
    return out


def _per_method(fn, timeout=180):
    """Run fn in a subprocess-guarded manner; returns dict or TIMEOUT marker."""
    import multiprocessing as mp
    try:
        mp.set_start_method("fork", force=True)
    except RuntimeError:
        pass
    q = mp.Queue()

    def runner(qq):
        try:
            qq.put(fn())
        except Exception as e:
            qq.put({"__err__": str(e)[:80]})

    p = mp.Process(target=runner, args=(q,))
    p.start()
    p.join(timeout)
    if p.is_alive():
        p.terminate()
        p.join()
        return {"k": "TIMEOUT", "evals": "TIMEOUT"}
    return q.get()


def sec_sota():
    datasets = {
        "Iris": (load_iris().data, 3, 2, 15),
        "Wine": (load_wine().data, 3, 2, 15),
        "BreastCancer": (load_breast_cancer().data, 2, 2, 10),
        "Digits": (load_digits().data, 10, 2, 20),
        "SyntheticBlobs": (make_blobs(n_samples=500, n_features=50, centers=8, random_state=42)[0], 8, 2, 30),
    }
    out = {}
    for name, (X, k_true, k_min, k_max) in datasets.items():
        entry = {"k_true": k_true}
        atcnd = run_8(X, k_min, k_max, 42)
        entry["atcnd_binary"] = {"k": atcnd["binary"]["k"], "evals": atcnd["binary"]["evals"]}
        entry["atcnd_predictive"] = {"k": atcnd["predictive"]["k"], "evals": atcnd["predictive"]["evals"]}
        entry["atcnd_golden"] = {"k": atcnd["golden_section"]["k"], "evals": atcnd["golden_section"]["evals"]}
        baselines = {"X-Means": lambda X=X, a=k_min, b=k_max: baseline_xmeans(X, a, b),
                     "G-Means": lambda X=X, a=k_min, b=k_max: baseline_gmeans(X, a, b),
                     "Kneedle": lambda X=X, a=k_min, b=k_max: baseline_kneedle(X, a, b),
                     "Gap": lambda X=X, a=k_min, b=k_max: baseline_gap_statistic(X, a, b, n_refs=10),
                     "BIC-GMM": lambda X=X, a=k_min, b=k_max: baseline_bic_gmm(X, a, b),
                     "EigenGap": lambda X=X, a=k_min, b=k_max: baseline_eigengap(X, a, b)}
        for bname, fn in baselines.items():
            res = _per_method(fn)
            if "__err__" in res:
                entry[bname] = {"k": "ERR", "evals": "ERR", "err": res["__err__"]}
            else:
                entry[bname] = {"k": res.get("k"), "evals": res.get("evals")}
        out[name] = entry
        print(f"sota {name} done", flush=True)
    return out


def sec_range():
    datasets = {
        "SynthBlobs": (make_blobs(n_samples=500, n_features=50, centers=8, random_state=42)[0], 8),
        "Iris": (load_iris().data, 3),
        "Wine": (load_wine().data, 3),
        "BreastCancer": (load_breast_cancer().data, 2),
        "Blobs50": (make_blobs(n_samples=10000, n_features=50, centers=50, random_state=42)[0], 50),
    }
    out = {}
    for name, (X, k_true) in datasets.items():
        r = suggest_k_range(X, model_type="kmeans")
        out[name] = {"n": X.shape[0], "d": X.shape[1], "k_true": k_true,
                     "k_min": r.k_min, "k_max": r.k_max,
                     "ratio": round(r.k_max / k_true, 2)}
    return out


if __name__ == "__main__":
    data = _load()
    print("running: main", flush=True);  data["main"] = sec_main();              _save(data)
    print("running: significance", flush=True); data["significance"] = sec_significance(); _save(data)
    print("running: ablation_refinement", flush=True); data["ablation_refinement"] = sec_ablation_refinement(); _save(data)
    print("running: ablation_hotstart", flush=True); data["ablation_hotstart"] = sec_ablation_hotstart(); _save(data)
    print("running: extended", flush=True); data["extended"] = sec_extended();    _save(data)
    print("running: sota", flush=True); data["sota"] = sec_sota();                _save(data)
    print("running: range", flush=True); data["range"] = sec_range();             _save(data)
    print("DONE", flush=True)
