"""Role clustering per position family: K-Means against Gaussian mixtures.

A solution is chosen by resampling stability (adjusted Rand index), then silhouette.
Unstable or weakly separated solutions are reported as such, not hidden.
"""

import warnings

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (
    adjusted_rand_score,
    calinski_harabasz_score,
    davies_bouldin_score,
    silhouette_score,
)
from sklearn.mixture import GaussianMixture

from .config import SEED
from .metrics import LABELS
from .similarity import FEATURES, standardise

MIN_CLUSTER = 5
STABLE_ARI = 0.6
SEPARATED_SILHOUETTE = 0.25


def _fit(method, k, x, seed):
    if method == "kmeans":
        model = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(x)
    else:
        model = GaussianMixture(
            n_components=k, covariance_type="diag", reg_covar=1e-3, n_init=5, random_state=seed
        ).fit(x)
    return model, model.predict(x)


def evaluate(x, n_boot=100, seed=SEED):
    """Quality and stability of every (method, k) candidate."""
    rng = np.random.default_rng(seed)
    rows = []
    for method in ("kmeans", "gmm"):
        for k in range(2, 6):
            if len(x) < k * MIN_CLUSTER:
                continue
            _, labels = _fit(method, k, x, seed)
            sizes = np.bincount(labels, minlength=k)
            if len(np.unique(labels)) < 2:
                continue
            aris = []
            for _ in range(n_boot):
                take = rng.integers(0, len(x), len(x))
                model, _ = _fit(method, k, x[take], seed)
                aris.append(adjusted_rand_score(labels, model.predict(x)))
            rows.append(
                {
                    "method": method,
                    "k": k,
                    "n": len(x),
                    "silhouette": float(silhouette_score(x, labels)),
                    "davies_bouldin": float(davies_bouldin_score(x, labels)),
                    "calinski_harabasz": float(calinski_harabasz_score(x, labels)),
                    "stability_ari": float(np.mean(aris)),
                    "min_size": int(sizes.min()),
                    "sizes": "/".join(map(str, sizes)),
                }
            )
    return pd.DataFrame(rows)


def choose(scores):
    ok = scores[scores["min_size"] >= MIN_CLUSTER]
    ok = scores if ok.empty else ok
    stable = ok[ok["stability_ari"] >= STABLE_ARI]
    if len(stable):
        return stable.sort_values("silhouette", ascending=False).iloc[0]
    return ok.sort_values("stability_ari", ascending=False).iloc[0]


def judge(best):
    """Plain-language verdict on the selected solution."""
    if best["min_size"] < MIN_CLUSTER:
        return f"not usable: a cluster has fewer than {MIN_CLUSTER} players"
    if best["stability_ari"] < STABLE_ARI:
        return "unstable: exploratory only"
    if best["silhouette"] < SEPARATED_SILHOUETTE:
        return "stable but overlapping"
    return "stable and separated"


def describe(z, labels, top=4):
    """Name each cluster from the features that differ most from the family average."""
    out = {}
    for c in np.unique(labels):
        centre = z[labels == c].mean(axis=0)
        order = np.argsort(-np.abs(centre))[:top]
        traits = [
            f"{'high' if centre[j] > 0 else 'low'} {LABELS[FEATURES[j]].lower()} "
            f"({centre[j]:+.1f} sd)"
            for j in order
        ]
        lead = [
            f"{'High' if centre[j] > 0 else 'Low'} {LABELS[FEATURES[j]].lower()}" for j in order[:2]
        ]
        out[int(c)] = (" / ".join(lead), "; ".join(traits))
    return out


def cluster_players(table, n_boot=100, seed=SEED):
    """Return (players with cluster and PCA coordinates, candidate scores, cluster profiles)."""
    players, scores, profiles = [], [], []
    for family_name, pool in table.groupby("family"):
        z = standardise(pool).to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cand = evaluate(z, n_boot=n_boot, seed=seed)
            if cand.empty:
                continue
            best = choose(cand)
            _, labels = _fit(best["method"], int(best["k"]), z, seed)
        pca = PCA(n_components=2, random_state=seed)
        xy = pca.fit_transform(z)
        verdict = judge(best)
        cand["family"] = family_name
        cand["selected"] = (cand["method"] == best["method"]) & (cand["k"] == best["k"])
        cand["verdict"] = np.where(cand["selected"], verdict, "")
        scores.append(cand)
        names = describe(z, labels)
        players.append(
            pd.DataFrame(
                {
                    "player_id": pool["player_id"].to_numpy(),
                    "family": family_name,
                    "cluster": labels,
                    "cluster_name": [names[int(c)][0] for c in labels],
                    "pc1": xy[:, 0],
                    "pc2": xy[:, 1],
                    "pc_variance": float(pca.explained_variance_ratio_.sum()),
                }
            )
        )
        for c, (name, traits) in names.items():
            profiles.append(
                {
                    "family": family_name,
                    "cluster": c,
                    "cluster_name": name,
                    "size": int((labels == c).sum()),
                    "traits": traits,
                    "verdict": verdict,
                }
            )
    return (
        pd.concat(players, ignore_index=True),
        pd.concat(scores, ignore_index=True),
        pd.DataFrame(profiles),
    )
