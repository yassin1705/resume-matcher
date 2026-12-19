"""Exports sans noms de candidats."""
from matplotlib.figure import Figure

from .evaluation import summary, gains
from .scoring import ROOT

RESULTS = ROOT / "results"
COLORS = ["#176B87", "#D27832", "#427B56"]


def plot_gains(delta, folder=RESULTS):
    fig = Figure(figsize=(11, 7), layout="constrained")
    ax = fig.subplots()
    values = delta.filter(regex=" AP$").copy()
    values.columns = values.columns.str.removesuffix(" AP")
    values.index = values.index.str.replace(".txt", "", regex=False)
    values.iloc[::-1].plot.barh(ax=ax, color=COLORS, width=.8)
    ax.set_ylim(-.6, len(values)+.6)
    ax.axvline(0, color="#263748", lw=.8)
    fig.suptitle("Gain de précision moyenne par offre", fontsize=15)
    ax.set(ylabel="",
           xlabel="Écart avec TF-IDF de même structure (points de pourcentage)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, 1.01), ncol=3)
    fig.savefig(folder / "gains.png", dpi=160)
    groups = values.groupby(values.index.str.split("/").str[0]).mean()
    graph = Figure(figsize=(10, 5), layout="constrained")
    bars = graph.subplots()
    groups.plot.bar(ax=bars, color=COLORS, rot=0, width=.7)
    bars.axhline(0, color="#263748", lw=.8)
    bars.set(title="Gain de MAP par discipline", ylabel="Écart avec TF-IDF (points)", xlabel="")
    bars.legend(frameon=False)
    graph.savefig(folder / "gains_by_discipline.png", dpi=160)
    return fig


def export_results(results, folder=RESULTS):
    folder.mkdir(parents=True, exist_ok=True)
    overall = summary(results).sort_values("MAP", ascending=False)
    delta = gains(results)
    weighted = results[results["méthode"] == "TF-IDF pondéré"].set_index("offer")
    expected = results[results["méthode"] == "Aléatoire · espérance"].set_index("offer")
    detail = weighted[[]].copy()
    for metric in ["P@5", "AP"]:
        detail[metric+" hasard moyen"] = expected[metric]
        detail[metric+" TF-IDF pondéré"] = weighted[metric]
        detail[metric+" écart (points)"] = 100 * (weighted[metric] - expected[metric])
    for name, df in {"summary": overall, "by_discipline": summary(results, True),
                     "by_offer": results.set_index(["méthode", "offer"]),
                     "tfidf_weighted": detail, "gains": delta}.items():
        df.to_csv(folder / f"{name}.csv", encoding="utf-8-sig")
    fig = Figure(figsize=(10, 7), layout="constrained")
    ax = fig.subplots()
    (100 * overall[["MAP", "P@5"]].iloc[::-1]).plot.barh(ax=ax, color=COLORS[:2], width=.76)
    ax.set(title="Classement des CV par offre", xlabel="Performance (%)", ylabel="", xlim=(0, 100))
    ax.legend(frameon=False)
    fig.savefig(folder / "comparison.png", dpi=160)
    return fig, plot_gains(delta, folder)
