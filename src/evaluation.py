"""Métriques de classement et comparaison des méthodes."""
import numpy as np
import pandas as pd

KS = [1, 3, 5, 10]
SEED = 0


def rank_order(scores):
    perm = np.random.default_rng(SEED).permutation(len(scores))
    return perm[np.argsort(-scores[perm], kind="stable")]


def evaluate(S, offers, cvs):
    cv_disc = np.array([c["discipline"] for c in cvs])
    rows = []
    for i, o in enumerate(offers):
        rel = (cv_disc[rank_order(S[i])] == o["discipline"]).astype(int)
        n_rel = rel.sum()
        row = {"offer": o["id"], "discipline": o["discipline"]}
        for k in KS:
            row[f"P@{k}"] = rel[:k].mean()
        row["R-prec"] = rel[:n_rel].mean() if n_rel else np.nan
        row["AP"] = (np.cumsum(rel) / np.arange(1, len(rel) + 1) * rel).sum() / n_rel if n_rel else np.nan
        rows.append(row)
    return pd.DataFrame(rows)

METRICS = [f"P@{k}" for k in KS] + ["R-prec", "AP"]

def random_scores(offers, cvs):
    return np.random.default_rng(SEED + 1).random((len(offers), len(cvs)))


def expected_random(offers, cvs):
    cv_disc = np.array([c["discipline"] for c in cvs])

    # Espérance exacte pour une permutation uniforme sans remise.
    n = len(cvs)
    harmonic = (1 / np.arange(1, n + 1)).sum()
    rows = []
    for o in offers:
        r = int((cv_disc == o['discipline']).sum())
        ap = (harmonic + (r-1)*(n-harmonic)/(n-1))/n if n > 1 else 1.
        rows.append({"offer": o["id"], "discipline": o["discipline"], **{f'P@{k}': r/n for k in KS},
                     'R-prec': r/n if r else np.nan, 'AP': ap if r else np.nan})
    return pd.DataFrame(rows)


def compare(matrices, offers, cvs):
    tables = {name: evaluate(scores, offers, cvs) for name, scores in matrices.items()}
    tables["Aléatoire · espérance"] = expected_random(offers, cvs)
    return pd.concat(tables, names=["méthode"]).reset_index(level=0).reset_index(drop=True)


def summary(results, by_discipline=False):
    keys = ["discipline", "méthode"] if by_discipline else ["méthode"]
    return results.groupby(keys)[METRICS].mean().rename(columns={"AP": "MAP"})


def gains(results):
    indexed = results.set_index(["méthode", "offer"])
    delta = {}
    for name, ref in [("MiniLM global", "TF-IDF global"),
                      ("MiniLM pondéré", "TF-IDF pondéré"),
                      ("Hybride global", "TF-IDF global")]:
        for metric in ["P@5", "AP"]:
            delta[f"{name} {metric}"] = 100 * (indexed.loc[name, metric] - indexed.loc[ref, metric])
    return pd.DataFrame(delta)


def ranking(scores, cvs, offer, top=10):
    order = rank_order(scores)[:top]
    return pd.DataFrame([{"CV": cvs[j]["id"], "score": scores[j],
                          "pertinent": cvs[j]["discipline"] == offer["discipline"]}
                         for j in order], index=range(1, len(order)+1))
