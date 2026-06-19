#!/usr/bin/env python3
"""Generate the report figures as PNG and PDF files."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import seaborn as sns

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import DS518.scripts.common as C  # noqa: E402

TASK = "make_figures"
BREAK = 6
BREAK_X = 5.5
GAP = 5
SUBS = ["climate", "climatechange", "environment", "sustainability"]
FRAMES = ["scientific", "energy_geopolitical", "ethical_moral", "economic",
          "lifestyle_behavioural"]
PALETTE = {
    "blue": "#0072B2", "orange": "#E69F00", "green": "#009E73",
    "red": "#D55E00", "purple": "#CC79A7", "sky": "#56B4E9",
    "yellow": "#F0E442", "grey": "#6B7280", "black": "#202124",
}
FRAME_COLORS = {
    "scientific": PALETTE["blue"], "energy_geopolitical": PALETTE["red"],
    "ethical_moral": PALETTE["purple"], "economic": PALETTE["orange"],
    "lifestyle_behavioural": PALETTE["green"], "NO_FRAME": PALETTE["grey"],
}
SUB_COLORS = dict(zip(SUBS, [PALETTE["blue"], PALETTE["orange"],
                             PALETTE["green"], PALETTE["purple"]]))
MONTHS = {0: "Sep\n2021", 1: "Oct", 2: "Nov", 3: "Dec", 4: "Jan\n2022",
          5: "Feb", 6: "Mar", 7: "Apr", 8: "May", 9: "Jun", 10: "Jul",
          11: "Aug", 12: "Sep", 13: "Oct", 14: "Nov", 15: "Dec"}


def setup_style():
    sns.set_theme(style="whitegrid", context="paper")
    plt.rcParams.update({
        "figure.dpi": 120, "savefig.dpi": 300, "font.size": 9,
        "axes.titlesize": 11, "axes.labelsize": 9, "legend.fontsize": 8,
        "axes.spines.top": False, "axes.spines.right": False,
        "grid.color": "#D1D5DB", "grid.alpha": 0.45, "grid.linewidth": 0.6,
        "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def mark_break(ax, label=False):
    ax.axvspan(4.85, 5.15, color="#9CA3AF", alpha=0.13, lw=0)
    ax.axvline(BREAK_X, color="#374151", ls="--", lw=1.15, zorder=1)
    if label:
        ax.text(BREAK_X + 0.12, 0.98, "24 Feb 2022", transform=ax.get_xaxis_transform(),
                ha="left", va="top", fontsize=7.5, color="#374151")


def time_axis(ax, label=False):
    mark_break(ax, label=label)
    ticks = [0, 2, 4, 6, 8, 10, 12, 14, 15]
    ax.set_xticks(ticks, [MONTHS[t] for t in ticks])
    ax.set_xlim(-0.45, 15.45)


def gap_plot(ax, x, y, **kwargs):
    x = np.asarray(x)
    y = np.asarray(y)
    first = True
    for mask in (x < GAP, x > GAP):
        if mask.any():
            draw = dict(kwargs)
            if not first:
                draw.pop("label", None)
            ax.plot(x[mask], y[mask], **draw)
            first = False


def save_figure(fig, out_dir: Path, stem: str, outputs: list[str]):
    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        final = out_dir / f"{stem}.{ext}"
        tmp = out_dir / f"{stem}.{ext}.tmp"
        fig.savefig(tmp, format=ext, bbox_inches="tight", facecolor="white")
        os.replace(tmp, final)
        outputs.append(str(final.relative_to(C.PROJECT_ROOT)))
    plt.close(fig)


def label_for(outcome: str) -> str:
    return (outcome.replace("climate_relevance", "Climate relevance")
            .replace("energy_geopolitical", "Energy/geopolitical")
            .replace("lifestyle_behavioural", "Lifestyle/behavioural")
            .replace("ethical_moral", "Ethical/moral")
            .replace("comment_post_ratio", "Comment/post ratio")
            .replace("sentiment_polarity", "Sentiment polarity")
            .replace("stance", "Net stance")
            .replace("mfd.", "MFD ").replace("frame.", "Frame ")
            .replace("volume.", "Volume ").replace(".", " · ").replace("_", " "))


class FigureData:
    def __init__(self):
        self.bydt = pd.read_csv(C.resolve("data/processed/series/series_by_doctype.csv"))
        self.cross = pd.read_csv(C.resolve("data/processed/series/series_cross.csv"))
        self.its = pd.read_csv(C.resolve("data/models/its/its_results.csv"))
        self.fit_checks = {}

    def series(self, outcome: str) -> tuple[pd.DataFrame, str]:
        tf = "identity"
        if outcome == "volume.post":
            d = self.cross[["subreddit", "time_index", "n_post"]].rename(
                columns={"n_post": "raw"}
            )
            tf = "log"
        elif outcome == "volume.comment":
            d = self.cross[["subreddit", "time_index", "n_comment"]].rename(
                columns={"n_comment": "raw"}
            )
            tf = "log"
        elif outcome == "comment_post_ratio":
            d = self.cross[["subreddit", "time_index", "comment_post_ratio"]].rename(
                columns={"comment_post_ratio": "raw"}
            )
            tf = "log"
        else:
            dt = "comment" if outcome.endswith(".comment") else "post"
            if outcome.startswith("climate_relevance"):
                col = "climate_relevance_mean"
            elif outcome.startswith("sentiment_polarity"):
                col = "sentiment_polarity_mean"
            elif outcome.startswith("stance"):
                col = "stance_score_mean"
            elif outcome.startswith("frame."):
                col = outcome.split(".")[1] + "_share"
            elif outcome.startswith("mfd."):
                col = "mfd_" + outcome.split(".")[1] + "_mean"
            else:
                raise KeyError(outcome)
            d = self.bydt[self.bydt.document_type.eq(dt)][["subreddit", "time_index", col]].rename(columns={col: "raw"})
        d = d[np.isfinite(d.raw)].copy()
        d["y"] = np.log(d.raw) if tf == "log" else d.raw
        return d.sort_values(["subreddit", "time_index"]), tf

    def car1_fit(self, outcome: str):
        d, tf = self.series(outcome)
        row = self.its[(self.its.outcome == outcome) & (self.its.term == "level")].iloc[0]
        phi = float(row.ar1_phi)
        names = ["intercept", "time", "post", "time_since"] + [f"sub:{s}" for s in SUBS[1:]]
        xtvi = np.zeros((len(names), len(names)))
        xtviy = np.zeros(len(names))
        for sub in SUBS:
            z = d[d.subreddit.eq(sub)]
            t = z.time_index.to_numpy(float)
            post = (t >= BREAK).astype(float)
            x = np.column_stack([np.ones(len(t)), t, post, post * (t - BREAK)] +
                                [(np.ones(len(t)) if sub == s else np.zeros(len(t))) for s in SUBS[1:]])
            corr = np.power(phi, np.abs(t[:, None] - t[None, :]))
            vi = np.linalg.pinv(corr)
            xtvi += x.T @ vi @ x
            xtviy += x.T @ vi @ z.y.to_numpy()
        beta = np.linalg.solve(xtvi, xtviy)
        b = dict(zip(names, beta))
        rlev = float(row.estimate)
        rslope = float(self.its[(self.its.outcome == outcome) & (self.its.term == "slope")].iloc[0].estimate)
        self.fit_checks[outcome] = max(abs(b["post"] - rlev), abs(b["time_since"] - rslope))
        return b, tf

    def predict(self, outcome: str, t: np.ndarray, counterfactual=False):
        b, tf = self.car1_fit(outcome)
        vals = []
        for sub in SUBS:
            post = np.zeros_like(t) if counterfactual else (t >= BREAK).astype(float)
            since = np.zeros_like(t) if counterfactual else post * (t - BREAK)
            y = b["intercept"] + b["time"] * t + b["post"] * post + b["time_since"] * since
            y += b.get(f"sub:{sub}", 0.0)
            vals.append(np.exp(y) if tf == "log" else y)
        return np.mean(vals, axis=0)

    def draw_outcome(self, ax, outcome, color, label=None, fit=True, marker="o"):
        d, _ = self.series(outcome)
        m = d.groupby("time_index", as_index=False).raw.mean()
        gap_plot(ax, m.time_index, m.raw, color=color, marker=marker, ms=3.5, lw=1.5,
                 label=label or label_for(outcome), zorder=3)
        if fit:
            for t in (np.arange(0, 5), np.arange(6, 16)):
                ax.plot(t, self.predict(outcome, t), color=color, lw=2.2, alpha=.85)


def f1_corpus_timeline(fd, out, outputs):
    fig, axes = plt.subplots(2, 1, figsize=(10.4, 6.2), sharex=True)
    for ax, dt in zip(axes, ["post", "comment"]):
        z = fd.bydt[fd.bydt.document_type.eq(dt)].pivot(index="time_index", columns="subreddit", values="n_docs")
        bottom = np.zeros(len(z))
        for s in SUBS:
            ax.bar(z.index, z[s], bottom=bottom, width=.76, color=SUB_COLORS[s], label=f"r/{s}")
            bottom += z[s].to_numpy()
        ax.set_ylabel(f"{dt.title()}s")
        time_axis(ax, label=(dt == "post"))
    axes[0].legend(ncol=4, loc="upper center", bbox_to_anchor=(.5, 1.26), frameon=False)
    axes[1].set_xlabel("Month (February 2022 intentionally absent)")
    fig.suptitle("F1. Climate-subreddit corpus timeline", y=1.01, fontweight="bold")
    save_figure(fig, out, "F1_corpus_timeline", outputs)


def f2_preprocessing(out, outputs):
    rep = json.load(open(C.resolve("data/reports/preprocessing_report.json")))
    raw = rep["dataset_overview"]["raw_loaded_records"]
    retained = rep["dataset_overview"]["retained_records"]
    drops = (pd.DataFrame(rep["drop_reasons_by_step"])
             .groupby("reason_code")["count"].sum().sort_values(ascending=False))
    if len(drops) > 6:
        drops = pd.concat([drops.iloc[:6], pd.Series({"Other exclusions": drops.iloc[6:].sum()})])
    fig, ax = plt.subplots(figsize=(10.2, 4.8))
    x = np.arange(len(drops) + 2)
    running = raw
    ax.bar(0, raw, color=PALETTE["blue"])
    labels = ["Raw loaded"]
    for i, (name, val) in enumerate(drops.items(), 1):
        new = running - val
        ax.bar(i, -val, bottom=running, color=PALETTE["red"], alpha=.8)
        ax.plot([i-.4, i+.4], [new, new], color=PALETTE["black"], lw=.7)
        running = new
        labels.append(name.replace("_", " ").title())
    ax.bar(len(drops) + 1, retained, color=PALETTE["green"])
    labels.append("Final retained")
    ax.set_xticks(x, labels, rotation=30, ha="right")
    ax.set_ylabel("Documents")
    ax.set_title("F2. Preprocessing retention waterfall", fontweight="bold")
    ax.text(.99, .98, f"Retention: {retained/raw:.1%}", transform=ax.transAxes, ha="right", va="top")
    save_figure(fig, out, "F2_preprocessing_waterfall", outputs)


def f3_irr(out, outputs):
    rep = json.load(open(C.resolve("data/reports/irr_report.json")))
    rows = [v for v in rep["results"].values() if v.get("alpha") is not None]
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    y = np.arange(len(rows))
    a = np.array([r["alpha"] for r in rows])
    lo = np.array([r["ci95"][0] for r in rows])
    hi = np.array([r["ci95"][1] for r in rows])
    ax.errorbar(a, y, xerr=[a-lo, hi-a], fmt="o", color=PALETTE["blue"], ecolor=PALETTE["grey"], capsize=4, ms=7)
    for yi, r in zip(y, rows):
        ax.plot([r["target"], r["target"]], [yi-.3, yi+.3], color=PALETTE["red"], lw=2)
        ax.text(a[yi]+.015, yi, f"α={a[yi]:.2f}", va="center")
    ax.set_yticks(y, ["Primary frame", "Stance"])
    ax.set_xlim(0.5, 1.02)
    ax.set_xlabel("Krippendorff’s α (95% bootstrap CI)")
    ax.set_title("F3. Pilot intercoder reliability exceeds preregistered gates", fontweight="bold")
    ax.text(.01, -.28, "Red ticks: gate thresholds. Security-element axes were undefined because ratings were degenerate.", transform=ax.transAxes, fontsize=8)
    save_figure(fig, out, "F3_irr_forest", outputs)


def f4_k_selection(out, outputs):
    fig, axes = plt.subplots(2, 3, figsize=(11, 6.6), sharex="col")
    for row, dt in enumerate(["comments", "posts"]):
        d = pd.read_csv(C.resolve(f"data/models/stm/{dt}/k_selection_results.csv"))
        conv = json.load(open(C.resolve(f"data/models/stm/{dt}/fit_convergence.json")))
        chosen = int(conv.get("K", 30 if dt == "comments" else 70))
        for ax, col, title in zip(axes[row], ["semcoh", "exclus", "heldout"], ["Semantic coherence", "Exclusivity", "Held-out likelihood"]):
            ax.plot(d.K, d[col], "o-", color=PALETTE["blue"], lw=1.5)
            ax.axvline(chosen, color=PALETTE["red"], ls="--", lw=1.2)
            ax.set_title(title if row == 0 else "")
            ax.set_ylabel(dt.title() if col == "semcoh" else "")
            if row == 1:
                ax.set_xlabel("K")
    fig.suptitle("F4. STM topic-count diagnostics (chosen K marked)", fontweight="bold")
    save_figure(fig, out, "F4_stm_k_selection", outputs)


def f5_topic_frame_map(out, outputs):
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.4))
    for ax, dt in zip(axes, ["comments", "posts"]):
        d = pd.read_excel(C.resolve(f"data/coding/topics/topic_label_sheet_{dt}.xlsx"))
        d = d[d.climate_relevant.astype(str).str.lower().eq("yes")].sort_values("prevalence", ascending=False)
        ax.bar(np.arange(len(d)), d.prevalence * 100, color=[FRAME_COLORS.get(str(x), PALETTE["grey"]) for x in d.frame])
        ax.set_xticks(np.arange(len(d)), [f"T{t}" for t in d.topic], rotation=0, fontsize=7)
        ax.set_ylabel("Corpus prevalence (%)")
        ax.set_title(dt.title())
    handles = [Line2D([0],[0], color=c, lw=7, label=k.replace("_", " ").title()) for k,c in FRAME_COLORS.items()]
    axes[0].legend(handles=handles, ncol=3, frameon=False, loc="upper right")
    fig.suptitle("F5. Climate-relevant STM topics mapped to frames (security absent)", fontweight="bold")
    save_figure(fig, out, "F5_topic_frame_map", outputs)


def pilot_join():
    pilot = pd.read_excel(C.resolve("data/coding/pilot/pilot_sample_coder_A_v0.2.xlsx"))
    scores = pq.read_table(C.resolve("data/processed/stance_scores/stance_scores.parquet"),
                           columns=["doc_id", "stance_score", "stance_score_sens"]).to_pandas()
    d = pilot[["doc_id", "stance"]].merge(scores, on="doc_id", how="inner")
    d["stance"] = d.stance.astype(str).str.upper()
    return d[d.stance.isin(["FATALIST", "NEUTRAL", "PRO_ACTION"])]


def f6_stance_validation(out, outputs):
    d = pilot_join()
    order = ["FATALIST", "NEUTRAL", "PRO_ACTION"]
    diag = json.load(open(C.resolve("data/processed/stance_scores/stance_diagnostic.json")))["pilot_sanity_check"]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    sns.violinplot(data=d, x="stance", y="stance_score", order=order, inner=None, cut=0, color=PALETTE["sky"], ax=ax)
    sns.boxplot(data=d, x="stance", y="stance_score", order=order, width=.25, showfliers=False,
                boxprops={"facecolor":"white"}, ax=ax)
    ax.axhline(0, color=PALETTE["grey"], lw=.8)
    ax.set_xlabel("Human pilot label")
    ax.set_ylabel("Lexicon net stance")
    ax.set_title(f"F6. Stance lexicon validation (n={diag['n_matched']}, Spearman ρ={diag['spearman_rho']:.2f})", fontweight="bold")
    save_figure(fig, out, "F6_stance_validation", outputs)


def f7_sentiment(out, outputs):
    d = pq.read_table(C.resolve("data/processed/sentiment_scores/sentiment_scores.parquet"), columns=["polarity", "sentiment_label"]).to_pandas()
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), gridspec_kw={"width_ratios":[2.2,1]})
    axes[0].hist(d.polarity, bins=80, color=PALETTE["blue"], alpha=.85)
    axes[0].axvline(d.polarity.mean(), color=PALETTE["red"], ls="--")
    axes[0].set_xlabel("Polarity (Ppositive − Pnegative)")
    axes[0].set_ylabel("Documents")
    vc = d.sentiment_label.value_counts().reindex(["negative","neutral","positive"])
    axes[1].bar(
        vc.index, vc / len(d) * 100,
        color=[PALETTE["red"], PALETTE["grey"], PALETTE["green"]],
    )
    axes[1].set_ylabel("Share (%)")
    fig.suptitle("F7. Sentiment distribution is negatively skewed", fontweight="bold")
    save_figure(fig, out, "F7_sentiment_distribution", outputs)


def f8_h1(fd, out, outputs):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for dt, c in [("comment", PALETTE["blue"]),("post", PALETTE["orange"])]: fd.draw_outcome(axes[0], f"climate_relevance.{dt}", c, dt.title())
    for dt, c in [("comment", PALETTE["blue"]),("post", PALETTE["orange"])]: fd.draw_outcome(axes[1], f"volume.{dt}", c, dt.title())
    fd.draw_outcome(axes[2], "comment_post_ratio", PALETTE["green"], "Comment/post")
    for i, (ax, title) in enumerate(zip(axes, ["Climate relevance", "Document volume", "Comment/post ratio"])):
        time_axis(ax, label=(i == 0))
        ax.set_title(title)
        ax.legend(frameon=False)
    fig.suptitle("F8. H1 attention trajectories and fitted ITS segments", fontweight="bold")
    save_figure(fig, out, "F8_h1_attention", outputs)


def f9_h2(fd, out, outputs):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
    for ax, base, title in zip(axes, ["sentiment_polarity", "stance"], ["Sentiment polarity", "Net stance"]):
        for dt, c in [("comment", PALETTE["blue"]),("post", PALETTE["orange"])]: fd.draw_outcome(ax, f"{base}.{dt}", c, dt.title())
        time_axis(ax, label=(base == "sentiment_polarity"))
        ax.set_title(title)
        ax.legend(frameon=False)
    fig.suptitle("F9. H2 affective trajectories remain flat across the break", fontweight="bold")
    save_figure(fig, out, "F9_h2_affective", outputs)


def f10_h3(fd, out, outputs):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
    for ax, dt in zip(axes, ["comment", "post"]):
        available = FRAMES if dt == "comment" else [f for f in FRAMES if f != "economic"]
        for f in available:
            fd.draw_outcome(ax, f"frame.{f}.{dt}", FRAME_COLORS[f], f.replace("_", " ").title(), fit=(f=="energy_geopolitical"), marker="o")
        time_axis(ax, label=(dt == "comment"))
        ax.set_ylabel("Conditional frame share")
        ax.set_title(dt.title())
        ax.legend(ncol=3, frameon=False)
    fig.suptitle("F10. H3 climate-frame composition (energy/geopolitical ITS highlighted)", fontweight="bold")
    save_figure(fig, out, "F10_h3_framing", outputs)


def f11_h4(fd, out, outputs):
    fig, axes = plt.subplots(2, 1, figsize=(10.6, 6.7), sharex=True)
    for ax, dt in zip(axes, ["comment", "post"]):
        for f, c in [("individualising", PALETTE["blue"]),("binding", PALETTE["red"]),("authority", PALETTE["purple"])]:
            fd.draw_outcome(ax, f"mfd.{f}.{dt}", c, f.title())
        time_axis(ax, label=(dt == "comment"))
        ax.set_ylabel("Mean lexical rate")
        ax.set_title(dt.title())
        ax.legend(frameon=False, ncol=3)
    fig.suptitle("F11. H4 moral-language trajectories and fitted ITS segments", fontweight="bold")
    save_figure(fig, out, "F11_h4_moral", outputs)


def f12_forest(fd, out, outputs):
    fams = ["H1","H2","H3","H3_post","H4","H4_post"]
    fig, axes = plt.subplots(3, 2, figsize=(13, 18))
    for ax, fam in zip(axes.flat, fams):
        d = fd.its[fd.its.family.eq(fam)].copy().sort_values(["outcome","term"])
        y = np.arange(len(d))
        cols = [PALETTE["red"] if s else PALETTE["blue"] for s in d.sig_bh]
        ax.hlines(y, d.ci_lo, d.ci_hi, color=cols, lw=1.5)
        ax.scatter(d.estimate, y, c=cols, s=np.where(d.sig_bh, 38, 22), zorder=3)
        ax.axvline(0, color=PALETTE["black"], lw=.8)
        ax.set_yticks(
            y, [label_for(o) + " · " + t for o, t in zip(d.outcome, d.term)],
            fontsize=7,
        )
        ax.invert_yaxis()
        ax.set_title(fam)
        ax.set_xlabel("Coefficient (95% CI; family-specific scale)")
    fig.suptitle("F12. Interrupted-time-series coefficient forest\nRed = BH-FDR significant within primary family", fontweight="bold", y=.995)
    save_figure(fig, out, "F12_its_coefficient_forest", outputs)


def f13_counterfactual(fd, out, outputs):
    outcomes = ["frame.energy_geopolitical.post", "mfd.binding.post", "mfd.authority.post"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for i, (ax, o) in enumerate(zip(axes, outcomes)):
        d, _ = fd.series(o)
        m = d.groupby("time_index", as_index=False).raw.mean()
        gap_plot(ax, m.time_index, m.raw, color=PALETTE["black"], marker="o", ms=4, lw=1, label="Observed")
        pre = np.arange(0, 5)
        post = np.arange(6, 16)
        ax.plot(pre, fd.predict(o,pre), color=PALETTE["blue"], lw=2, label="Fitted")
        ax.plot(post, fd.predict(o,post), color=PALETTE["blue"], lw=2)
        ax.plot(post, fd.predict(o,post,counterfactual=True), color=PALETTE["red"], lw=1.8, ls="--", label="Pre-trend counterfactual")
        rr=fd.its[fd.its.outcome.eq(o)].set_index("term")
        ax.text(.03,.97,f"Level {rr.loc['level','estimate']:+.3g}\nSlope {rr.loc['slope','estimate']:+.3g}", transform=ax.transAxes, va="top", fontsize=8)
        time_axis(ax, label=(i == 0))
        ax.set_title(label_for(o))
        ax.legend(frameon=False, fontsize=7)
    fig.suptitle("F13. Headline ITS counterfactuals (posts)", fontweight="bold")
    save_figure(fig, out, "F13_headline_counterfactuals", outputs)


def transformed_sd(fd, outcome):
    d, _ = fd.series(outcome)
    return float(d.y.std(ddof=1))


def comparison_forest(fd, other_path, title, stem, out, outputs):
    other = pd.read_csv(C.resolve(other_path))
    primary = fd.its[fd.its.sig_bh].copy()
    d = primary.merge(
        other[["outcome", "term", "estimate"]],
        on=["outcome", "term"],
        suffixes=("_full", "_other"),
    )
    d["sd"] = [transformed_sd(fd, outcome) for outcome in d.outcome]
    d["full_std"] = d.estimate_full / d.sd
    d["other_std"] = d.estimate_other / d.sd
    d = d.sort_values(["outcome", "term"])
    y = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(9, max(4, 0.38 * len(d) + 1.5)))
    ax.hlines(y, d.full_std, d.other_std, color="#CBD5E1", lw=2)
    ax.scatter(d.full_std, y, color=PALETTE["blue"], label="Primary", zorder=3)
    ax.scatter(
        d.other_std, y, color=PALETTE["orange"], marker="s",
        label="Comparison", zorder=3,
    )
    ax.axvline(0, color=PALETTE["black"], lw=0.8)
    ax.set_yticks(
        y, [label_for(o) + " · " + t for o, t in zip(d.outcome, d.term)],
        fontsize=8,
    )
    ax.invert_yaxis()
    ax.set_xlabel("Coefficient / outcome SD")
    ax.set_title(title, fontweight="bold")
    ax.legend(frameon=False)
    save_figure(fig, out, stem, outputs)


def f16_heatmap(out, outputs):
    d = pd.read_csv(
        C.resolve("data/models/its/triangulation_correlations.csv"), index_col=0
    )
    labels = [label_for(x).replace(" · comment", "") for x in d.columns]
    fig, ax = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        d.astype(float), vmin=-1, vmax=1, cmap="vlag", center=0,
        annot=True, fmt=".2f", square=True,
        cbar_kws={"label": "Pearson r"}, ax=ax,
    )
    ax.set_xticklabels(labels, rotation=50, ha="right", fontsize=7)
    ax.set_yticklabels(labels, rotation=0, fontsize=7)
    ax.set_title("F16. Cross-construct triangulation", fontweight="bold")
    save_figure(fig, out, "F16_triangulation_heatmap", outputs)


def f17_schematic(out, outputs):
    fig, ax = plt.subplots(figsize=(11, 5.5))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    ax.axis("off")
    boxes = [
        (1, 3.7, 2.2, 1.25, "Cognitive", "H1 attention: null\nH3 framing: supported", PALETTE["blue"]),
        (3.9, 3.7, 2.2, 1.25, "Affective", "H2 sentiment/stance: null", PALETTE["orange"]),
        (6.8, 3.7, 2.2, 1.25, "Normative", "H4 moral: post-side rise", PALETTE["purple"]),
    ]
    for x, y, width, height, heading, body, color in boxes:
        ax.add_patch(FancyBboxPatch(
            (x, y), width, height, boxstyle="round,pad=.08",
            fc=color, ec="none", alpha=.16,
        ))
        ax.text(
            x + width / 2, y + height * .68, heading, ha="center",
            fontweight="bold", color=color, fontsize=12,
        )
        ax.text(x + width / 2, y + height * .3, body, ha="center", va="center", fontsize=9)
        ax.add_patch(FancyArrowPatch(
            (x + width / 2, y), (5, 1.65), arrowstyle="-|>",
            mutation_scale=13, color="#64748B", lw=1.3,
        ))
    ax.add_patch(FancyBboxPatch(
        (3.35, .65), 3.3, 1.05, boxstyle="round,pad=.1",
        fc=PALETTE["red"], ec="none", alpha=.15,
    ))
    ax.text(
        5, 1.17, "Securitisation signal\nrecovered jointly by framing + moral language",
        ha="center", va="center", fontweight="bold", color=PALETTE["red"],
    )
    ax.set_title("F17. Tripartite climate-perception result", fontweight="bold", pad=10)
    save_figure(fig, out, "F17_tripartite_summary", outputs)


def f18_logit(out, outputs):
    d = pd.read_csv(C.resolve("data/models/its/sensitivity_logit_h3.csv"))
    d["row"] = [label_for(o) + " · " + t for o, t in zip(d.outcome, d.term)]
    mat = np.column_stack([d.sign_agree.astype(int), d.fdr_sig_agree.astype(int)])
    fig, ax = plt.subplots(figsize=(5.8, 7.2))
    sns.heatmap(
        mat, cmap=sns.color_palette(["#D55E00", "#009E73"], as_cmap=True),
        vmin=0, vmax=1, cbar=False, annot=np.where(mat == 1, "yes", "flip"),
        fmt="", yticklabels=d.row, xticklabels=["Sign", "FDR significance"], ax=ax,
    )
    ax.set_title(
        "F18. Linear-share vs logit-share H3 agreement\n0 cells clamped at δ=10⁻³",
        fontweight="bold",
    )
    save_figure(fig, out, "F18_h3_linear_vs_logit", outputs)


def f19_stance(fd, out, outputs):
    diag = json.load(open(C.resolve(
        "data/processed/stance_scores/stance_diagnostic.json"
    )))["pilot_sanity_check"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax, dt in zip(axes, ["comment", "post"]):
        z = (fd.bydt[fd.bydt.document_type.eq(dt)]
             .groupby("time_index")[["stance_score_mean", "stance_score_sens_mean"]]
             .mean().reset_index())
        gap_plot(
            ax, z.time_index, z.stance_score_mean,
            color=PALETTE["blue"], marker="o", label="Full",
        )
        gap_plot(
            ax, z.time_index, z.stance_score_sens_mean,
            color=PALETTE["orange"], marker="s", label="Confound-excluded",
        )
        time_axis(ax, label=(dt == "comment"))
        ax.set_title(dt.title())
        ax.set_ylabel("Mean net stance")
        ax.legend(frameon=False)
    fig.suptitle(
        f"F19. Stance sensitivity: H2 remains null; pilot ρ "
        f"{diag['spearman_rho']:.3f} to {diag['sensitivity']['spearman_rho']:.3f}",
        fontweight="bold",
    )
    save_figure(fig, out, "F19_stance_sensitivity", outputs)


def f20_mfd(fd, out, outputs):
    z = fd.bydt[fd.bydt.document_type.eq("post")].copy()
    binding = ["loyalty", "authority", "sanctity"]
    z["binding_virtue"] = z[[f"mfd_{f}_virtue_mean" for f in binding]].sum(axis=1)
    z["binding_vice"] = z[[f"mfd_{f}_vice_mean" for f in binding]].sum(axis=1)
    columns = [
        "mfd_authority_virtue_mean", "mfd_authority_vice_mean",
        "binding_virtue", "binding_vice",
    ]
    m = z.groupby("time_index")[columns].mean().reset_index()
    sens = pd.read_csv(C.resolve("data/models/its/sensitivity_mfd_split.csv"))
    outcomes = ["mfd.authority.virtue.post", "mfd.authority.vice.post"]
    slopes = sens[sens.term.eq("slope") & sens.outcome.isin(outcomes)]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4))
    for col, color, label in [
        ("mfd_authority_virtue_mean", PALETTE["blue"], "Virtue"),
        ("mfd_authority_vice_mean", PALETTE["red"], "Vice"),
    ]:
        gap_plot(axes[0], m.time_index, m[col], color=color, marker="o", label=label)
    for col, color, label in [
        ("binding_virtue", PALETTE["blue"], "Virtue"),
        ("binding_vice", PALETTE["red"], "Vice"),
    ]:
        gap_plot(axes[1], m.time_index, m[col], color=color, marker="o", label=label)
    for i, ax in enumerate(axes[:2]):
        time_axis(ax, label=(i == 0))
        ax.legend(frameon=False)
        ax.set_title(["Authority", "Binding composite"][i])
        ax.set_ylabel("Mean lexical rate")
    y = np.arange(len(slopes))
    colors = [PALETTE["blue"], PALETTE["red"]]
    axes[2].hlines(y, slopes.ci_lo, slopes.ci_hi, color=colors, lw=2)
    axes[2].scatter(
        slopes.estimate, y, c=colors, s=np.where(slopes.sig_bh, 55, 30)
    )
    axes[2].axvline(0, color=PALETTE["black"], lw=.8)
    axes[2].set_yticks(y, ["Authority virtue", "Authority vice"])
    axes[2].set_xlabel("Post slope change (95% CI)")
    axes[2].set_title("ITS decomposition")
    axes[2].xaxis.set_major_locator(MaxNLocator(5))
    axes[2].ticklabel_format(
        axis="x", style="sci", scilimits=(-3, -3), useMathText=True
    )
    fig.suptitle(
        "F20. Post authority rise is virtue-driven (obedience/respect), not vice-driven",
        fontweight="bold",
    )
    save_figure(fig, out, "F20_mfd_virtue_vice", outputs)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Generate DS510 research figures")
    ap.add_argument("--output-dir", default="data/reports/figures")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args(argv)
    out = C.resolve(args.output_dir)
    if out.exists() and any(out.glob("F*.png")) and not args.force:
        raise FileExistsError(f"{out} contains figures; pass --force")

    setup_style()
    run_id = C.gen_run_id()
    started = C.utc_now_iso()
    log = C.JsonLogger("data/logs/make_figures.log", run_id, TASK)
    outputs = []
    fd = FigureData()
    jobs = [
        lambda: f1_corpus_timeline(fd, out, outputs),
        lambda: f2_preprocessing(out, outputs),
        lambda: f3_irr(out, outputs),
        lambda: f4_k_selection(out, outputs),
        lambda: f5_topic_frame_map(out, outputs),
        lambda: f6_stance_validation(out, outputs),
        lambda: f7_sentiment(out, outputs),
        lambda: f8_h1(fd, out, outputs),
        lambda: f9_h2(fd, out, outputs),
        lambda: f10_h3(fd, out, outputs),
        lambda: f11_h4(fd, out, outputs),
        lambda: f12_forest(fd, out, outputs),
        lambda: f13_counterfactual(fd, out, outputs),
        lambda: comparison_forest(
            fd, "data/models/its/robustness_placebo.csv",
            "F14. True break vs November 2021 placebo", "F14_placebo_vs_real",
            out, outputs,
        ),
        lambda: comparison_forest(
            fd, "data/models/its/robustness_loso_environment.csv",
            "F15. Full sample vs leave-environment-out", "F15_loso_stability",
            out, outputs,
        ),
        lambda: f16_heatmap(out, outputs),
        lambda: f17_schematic(out, outputs),
        lambda: f18_logit(out, outputs),
        lambda: f19_stance(fd, out, outputs),
        lambda: f20_mfd(fd, out, outputs),
    ]
    for i, job in enumerate(jobs, 1):
        job()
        log.info("figure_complete", figure=f"F{i}")

    max_dev = max(fd.fit_checks.values()) if fd.fit_checks else None
    diag = {
        "run_id": run_id,
        "n_figures": len(jobs),
        "formats": ["png", "pdf"],
        "outputs": outputs,
        "car1_reconstruction_max_beta_deviation": max_dev,
        "gap_not_connected": True,
        "break_time_index": BREAK,
    }
    C.write_json_atomic(diag, out / "figure_manifest.json")
    finished = C.utc_now_iso()
    C.write_manifest(
        TASK, run_id, "config/stm.yaml", started, finished,
        input_counts={"series_cells": len(fd.bydt), "primary_its_rows": len(fd.its)},
        output_counts={"figures": len(jobs), "files": len(outputs)},
        parameter_dump={"dpi": 300, "formats": ["png", "pdf"], "palette": "Okabe-Ito"},
        extra={"diagnostic": diag},
    )
    print(f"generated 20 figures (PNG + PDF) -> {out}; max CAR1 beta reconstruction deviation={max_dev:.3g}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
