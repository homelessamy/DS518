# DS518 — Climate Perception Change in Reddit Climate Communities Around the Russia–Ukraine War

Computational-text analysis of whether the February 2022 invasion shifted climate discourse
in four Reddit climate communities. Perception is decomposed via the tripartite attitude model
into **cognitive**, **affective**, and **normative** facets and tested with segmented
**interrupted time series (ITS)**. Headline finding: discourse **reframed rather than re-felt**.

---

## Data

- **1,171,604** Reddit records (429,420 submissions + 742,184 comments) from the
  [Arctic Shift](https://github.com/ArthurHeitmann/arctic_shift) archive, seven communities.
- **Analytic panel** (posts + comments): `r/climate`, `r/climatechange`, `r/environment`,
  `r/sustainability`. **Context only** (attention): `r/worldnews`, `r/europe`, `r/geopolitics`.
- Four windows around the 24 Feb 2022 break: pre-invasion baseline (Sep 2021–Jan 2022),
  early-invasion (Mar–Apr 2022), energy-crisis peak (May–Sep 2022), Nord Stream / late-crisis
  (Oct–Dec 2022). **February 2022 is absent by design and never imputed.**
- Cleaning: schema validation → structural clean → language filter → exact dedup →
  MinHash/LSH near-dup (Jaccard 0.90, 128 permutations; 2.64% discarded).

![Study timeline](figures/timeline.png)
![Retained documents by subreddit and type](figures/sample_heatmap.png)

---

## Methodology

**Hypotheses** (tripartite attitude model):

| ID | Facet | Outcome | Instrument |
|----|-------|---------|------------|
| H1 | Cognitive | Climate attention (share, volume, ratio) | STM climate-topic mass |
| H2 | Affective | Sentiment (H2a) + stance (H2b) | RoBERTa polarity; pro-action/fatalism lexicon |
| H3 | Cognitive | Six-frame composition | STM frame mass |
| H4 | Normative | Moral vocabulary | Moral Foundations Dictionary 2.0 |

**Topic model & frames.** Structural Topic Models with document covariates $x_d$ (month,
subreddit); topic proportions follow a logistic-normal prior regressed on covariates,

$$
\boldsymbol{\theta}_d \sim \mathrm{LogisticNormal}\!\left(\boldsymbol{\Gamma}^{\!\top} x_d,\ \boldsymbol{\Sigma}\right),
\qquad
w_{d,n}\mid z_{d,n} \sim \mathrm{Mult}(\boldsymbol{\beta}_{z_{d,n}}).
$$

Separate fits for submissions ($K=70$) and comments ($K=30$), $K$ chosen by held-out likelihood
and semantic coherence (`searchK`). Document measures read off $\boldsymbol{\theta}_d$ — with
$\mathcal{C}$ the climate-relevant topics and $\mathcal{T}_f$ the topics of frame $f$, the
attention indicator (H1) and frame mass (H3) are

$$
a_d = \sum_{k \in \mathcal{C}} \theta_{d,k},
\qquad
\phi_{d,f} = \sum_{k \in \mathcal{T}_f} \theta_{d,k}.
$$

Six codebook (v0.2) frames — scientific, ethical, economic, security, energy-geopolitical,
lifestyle/behavioural. Reliability on a 220-doc double-coded pilot (human + LLM coder B):
Krippendorff $\alpha = 0.948$ (frame), $0.876$ (stance).

**Attitudinal measures.**
- *Sentiment:* Twitter-RoBERTa (TimeLMs), signed polarity
  $\pi_d = P(\text{pos}\mid d) - P(\text{neg}\mid d) \in [-1, 1]$.
- *Stance:* curated pro-action-vs-fatalism lexicon (MFD-style), with a confound-excluded
  sensitivity variant dropping collapse/extinction/apocalypse terms.
- *Moral:* MFD 2.0 salience $\mathrm{sal}_{d,g} = |\{n : w_{d,n} \in \mathcal{D}_g\}| / N_d$
  (dictionary hits normalised by document length $N_d$) → 5 foundations + **binding**
  (loyalty+authority+sanctity) and **individualising** (care+fairness) composites.

**Inference (ITS).** Monthly cell means $y_{s,t}$ (subreddit $s$ × month $t$ × doc-type) fit with
a segmented model, February 2022 ($t^{\ast}=6$) as the unobserved break:

$$
y_{s,t} = \beta_0 + \beta_1\,t + \beta_2\,D_t + \beta_3\,(t - t^{\ast})\,D_t + \gamma_s + \varepsilon_{s,t},
\qquad D_t = \mathbf{1}[\,t \ge t^{\ast}\,].
$$

$\beta_2$ = immediate **level** change, $\beta_3$ = post-break **slope** change, $\gamma_s$ =
subreddit fixed effect. Estimated by **GLS with AR(1) errors**,
$\varepsilon_{s,t} = \rho\,\varepsilon_{s,t-1} + \eta_{s,t}$; model-based 95% CIs;
**Benjamini–Hochberg FDR** ($q=0.05$) within each hypothesis family.

![ITS design schematic](figures/its_schematic.png)

**Robustness.** Placebo break (Nov 2021), leave-one-subreddit-out (drop `r/environment`),
H3 logit-share transform, H4 valence split, and a cross-measure triangulation matrix.

---

## Results

Across **32 outcome series (64 level/slope tests)**, **5 terms survive FDR** — 4 in the
submission track, 1 in comments. **H1 (attention) and H2 (affective) are null throughout.**

![Headline ITS effects (forest plot)](figures/fig_results_forest.png)

| Family | Track | Effect | Estimate | $p_{\text{BH}}$ |
|--------|-------|--------|----------|------|
| **H3** economic | comments | slope ↑ | $\beta_3 = +0.0037\ [+0.0022, +0.0053]$ | $\mathbf{1.6\times10^{-4}}$ (strongest) |
| **H3** energy-geopolitical | posts | level ↑ | $\beta_2 = +0.021\ [+0.006, +0.036]$ | $0.032$ |
| **H3** ethical-moral | posts | level ↓ | $\beta_2 = -0.0041\ [-0.0071, -0.0011]$ | $0.032$ |
| **H4** authority | posts | slope ↑ | $\beta_3 = +0.00090\ [+0.00039, +0.00141]$ | $0.0096$ |
| **H4** binding | posts | slope ↑ | $\beta_3 = +0.0019\ [+0.00077, +0.0030]$ | $0.0096$ |

- **H1 / H2 — null.** Attention flat (climate relevance ≈0.70 comments, ≈0.38 posts); sentiment
  stable (comment mean ≈ −0.33); stance flat (holds under the confound-excluded variant).
- **H3 — reframing.** Economic framing *accelerates* in comments (strongest single effect);
  energy-geopolitical framing rises and ethical-moral framing falls in posts. The *security*
  frame had no STM instrument, so securitisation surfaces indirectly via the energy-geopolitical
  channel.
- **H4 — normative shift.** Authority and the binding composite rise in posts; a valence split
  localises this to authority **virtue** ($\beta_3 = +0.000901$, $p_{\text{BH}} = 0.018$), not vice.

![Economic frame share in comments — strongest single effect](figures/fig_results_h3_economic_comment.png)

**Robustness.** Leave-one-subreddit-out preserves the sign and significance of all four primary
effects; the logit-share transform preserves all 18 H3 comparisons. The **Nov 2021 placebo**,
however, returns significant pre-period terms for several outcomes — the pre-intervention window
is not flat, so causal attribution is **suggestive, not clean**. Triangulation is internally
coherent (climate relevance ~ sentiment $r = +0.80$, ~ comment volume $r = -0.82$; scientific vs
lifestyle $r = -0.90$; individualising vs binding $r = +0.80$; sentiment vs stance $r = 0.04$).

![Triangulation cross-correlations](figures/fig_results_triangulation.png)

**Conclusion.** Around the invasion, climate discourse **reframed rather than re-felt** — the
cognitive and normative facets (energy-geopolitical/economic framing, authority/binding morality)
responded to the energy crisis while the affective facet (attention, sentiment, stance) did not.

---

## Repository layout

```
preprocess/   00–12 numbered pipeline (load → validate → clean → dedup → lang → outputs → report)
scripts/      run_stm.py / stm_pipeline.R, run_sentiment.py, score_stance.py, score_lexical.py,
              build_series.py, its_fit.R, make_figures.py, coder_b_llm.py, compute_irr.py
notebooks/    pilot_coding.ipynb, review_coder_b.ipynb
tests/        test_schemas.py, test_text_utils.py
figures/      paper figures reproduced above
```

Setup: `pip install -r requirements.txt` (pinned build in `requirements.lock`);
STM and ITS steps require R.

## AI use disclosure

Claude Opus and GPT-5.5 assisted with code, debugging, and report editing; GPT-5.5 (CLI) also
served as the LLM pilot coder (coder B). All analysis, interpretation, and final content are the
author's own.
