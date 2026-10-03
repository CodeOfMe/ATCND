#!/usr/bin/env python3
"""populate_tables.py — final authoritative numbers for the paper.
All 'evals' = number of distinct K for which a model was trained = len(all_scores).
Writes experiments/results/final.json
"""
import warnings, json, os, sys
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import numpy as np
from sklearn.datasets import load_iris, load_wine, load_breast_cancer, load_digits, make_moons
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import cross_val_score
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score
from atcnd import (search_model, search_gmm_components, search_components,
                   search_dbscan_eps, search_trees, search_neighbors)

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "final.json")
D = {}

# ---------- real-world adapters (Table 4.3.3) ----------
ad = {}
iris = load_iris(); wine = load_wine(); digits = load_digits()
Xm, _ = make_moons(n_samples=500, noise=0.05, random_state=42)

r = search_model(KMeans, iris.data, param_name="n_clusters", k_min=2, k_max=15,
                 strategy="binary", metric="silhouette")
ad["Iris KMeans"] = {"K*": r.optimal_k, "evals": len(r.all_scores), "grid": 14,
                     "reduction": round(100*(1-len(r.all_scores)/14))}
r = search_gmm_components(wine.data, k_min=2, k_max=15, strategy="binary")
ad["Wine GMM"] = {"K*": r.optimal_k, "evals": len(r.all_scores), "grid": 14,
                  "reduction": round(100*(1-len(r.all_scores)/14))}
r = search_components(digits.data, k_min=1, k_max=64, strategy="binary")
ad["Digits PCA"] = {"K*": r.optimal_k, "evals": len(r.all_scores), "grid": 64,
                    "reduction": round(100*(1-len(r.all_scores)/64))}
r = search_dbscan_eps(Xm, eps_min=3, eps_max=30, strategy="binary")
ad["Moons DBSCAN eps"] = {"K*": round(r.optimal_k/10, 2), "evals": len(r.all_scores),
                          "grid": 28, "reduction": round(100*(1-len(r.all_scores)/28))}
r = search_trees(wine.data, wine.target, k_min=10, k_max=300, strategy="binary", cv=5)
ad["Wine RandomForest"] = {"K*": r.optimal_k, "evals": len(r.all_scores), "grid": 291,
                           "reduction": round(100*(1-len(r.all_scores)/291))}
r = search_neighbors(iris.data, k_min=1, k_max=30, strategy="binary", y=iris.target)
ad["Iris KNN"] = {"K*": r.optimal_k, "evals": len(r.all_scores), "grid": 30,
                  "reduction": round(100*(1-len(r.all_scores)/30))}
D["adapters"] = ad
print(json.dumps(ad, indent=1), flush=True)

json.dump(D, open(OUT, "w"), indent=1)
print("saved", OUT)
