#!/usr/bin/env Rscript
# Segmented ITS pooled across four subreddits, with subreddit intercepts.
#   y_it = b0 + b1*time + b2*post + b3*time_since + g_subreddit + e_it
#   post = 1[time_index >= 6]; time_since = post * (time_index - 6)
#   e_it ~ AR(1) within subreddit
# b2 is the level change; b3 is the slope change. corCAR1 respects the missing
# February 2022 interval. BH correction is applied within each hypothesis family.

suppressPackageStartupMessages(library(nlme))
options(stringsAsFactors = FALSE)
SENSITIVITY <- "--sensitivity" %in% commandArgs(trailingOnly = TRUE)

PROJ <- normalizePath(file.path(dirname(sub("--file=", "",
          grep("--file=", commandArgs(FALSE), value = TRUE))), ".."))
if (length(PROJ) == 0 || is.na(PROJ)) PROJ <- normalizePath(".")
SERIES <- file.path(PROJ, "data/processed/series")
OUT <- file.path(PROJ, "data/models/its")
dir.create(OUT, recursive = TRUE, showWarnings = FALSE)
BREAK <- 6L
PLACEBO_BREAK <- 2L
CLIM <- c("climate", "climatechange", "environment", "sustainability")

bydt  <- read.csv(file.path(SERIES, "series_by_doctype.csv"))
cross <- read.csv(file.path(SERIES, "series_cross.csv"))

# Outcome registry: family, outcome, source, document type, column, transform.
reg <- list()
add <- function(...) reg[[length(reg) + 1]] <<- list(...)
add(family="H1", outcome="climate_relevance.comment", source="bydt", dt="comment", col="climate_relevance_mean", tf="identity")
add(family="H1", outcome="climate_relevance.post",    source="bydt", dt="post",    col="climate_relevance_mean", tf="identity")
add(family="H1", outcome="volume.post",               source="cross", col="n_post",            tf="log")
add(family="H1", outcome="volume.comment",            source="cross", col="n_comment",         tf="log")
add(family="H1", outcome="comment_post_ratio",        source="cross", col="comment_post_ratio", tf="log")
H3C <- c("scientific","energy_geopolitical","ethical_moral","economic","lifestyle_behavioural")
for (f in H3C) add(family="H3", outcome=paste0("frame.",f,".comment"), source="bydt", dt="comment", col=paste0(f,"_share"), tf="identity")
H3P <- c("scientific","energy_geopolitical","ethical_moral","lifestyle_behavioural")  # no economic topic in posts
for (f in H3P) add(family="H3_post", outcome=paste0("frame.",f,".post"), source="bydt", dt="post", col=paste0(f,"_share"), tf="identity")
# H2 sentiment and stance
if ("sentiment_polarity_mean" %in% names(bydt)) {
  add(family="H2", outcome="sentiment_polarity.comment", source="bydt", dt="comment", col="sentiment_polarity_mean", tf="identity")
  add(family="H2", outcome="sentiment_polarity.post",    source="bydt", dt="post",    col="sentiment_polarity_mean", tf="identity")
}
if ("stance_score_mean" %in% names(bydt)) {
  add(family="H2", outcome="stance.comment", source="bydt", dt="comment", col="stance_score_mean", tf="identity")
  add(family="H2", outcome="stance.post",    source="bydt", dt="post",    col="stance_score_mean", tf="identity")
}
# H4 moral-foundation salience
H4F <- c("care","fairness","loyalty","authority","sanctity","individualising","binding")
if ("mfd_care_mean" %in% names(bydt)) {
  for (f in H4F) add(family="H4",      outcome=paste0("mfd.",f,".comment"), source="bydt", dt="comment", col=paste0("mfd_",f,"_mean"), tf="identity")
  for (f in H4F) add(family="H4_post", outcome=paste0("mfd.",f,".post"),    source="bydt", dt="post",    col=paste0("mfd_",f,"_mean"), tf="identity")
}

get_series <- function(e) {
  if (e$source == "cross") {
    d <- cross[, c("subreddit","time_index", e$col)]
  } else {
    d <- bydt[bydt$document_type == e$dt, c("subreddit","time_index", e$col)]
  }
  names(d)[3] <- "raw"
  d <- d[is.finite(d$raw) & !is.na(d$raw), ]
  n_clamped <- 0L
  if (e$tf == "log") {
    d$y <- log(d$raw)
  } else if (e$tf == "logit") {
    delta <- 1e-3
    n_clamped <- sum(d$raw < delta | d$raw > 1 - delta)
    p <- pmin(pmax(d$raw, delta), 1 - delta)
    d$y <- log(p / (1 - p))
    message(sprintf("logit clamp: %s = %d/%d cells (delta=%g)",
                    e$outcome, n_clamped, nrow(d), delta))
  } else {
    d$y <- d$raw
  }
  d <- d[order(d$subreddit, d$time_index), ]
  attr(d, "n_clamped") <- n_clamped
  d
}

build_design <- function(d, brk) {
  d$time <- d$time_index
  d$post <- as.integer(d$time_index >= brk)
  d$time_since <- d$post * (d$time_index - brk)
  d$subreddit <- factor(d$subreddit)
  d
}

# Fall back to independent errors if the CAR(1) fit fails.
fit_its <- function(d, brk = BREAK, single_subreddit = FALSE) {
  d <- build_design(d, brk)
  rhs <- if (single_subreddit || nlevels(d$subreddit) < 2) "time + post + time_since"
         else "time + post + time_since + subreddit"
  form <- as.formula(paste("y ~", rhs))
  cor <- corCAR1(form = ~ time_index | subreddit)
  fit <- tryCatch(gls(form, data = d, correlation = cor, method = "REML"),
                  error = function(err) NULL)
  used <- "corCAR1"
  if (is.null(fit)) { fit <- gls(form, data = d, method = "REML"); used <- "none(OLS-GLS)" }
  list(fit = fit, cor = used, n = nrow(d))
}

extract <- function(fit, terms = c("post","time_since")) {
  tt <- summary(fit)$tTable
  dfres <- fit$dims$N - fit$dims$p
  out <- lapply(terms, function(tm) {
    if (!tm %in% rownames(tt)) return(NULL)
    est <- tt[tm, "Value"]; se <- tt[tm, "Std.Error"]; p <- tt[tm, "p-value"]
    q <- qt(0.975, dfres)
    data.frame(term = ifelse(tm == "post", "level", "slope"),
               estimate = est, se = se, df = dfres, t = tt[tm, "t-value"],
               p_raw = p, ci_lo = est - q*se, ci_hi = est + q*se)
  })
  do.call(rbind, out)
}

phi_of <- function(fit) {
  ps <- tryCatch(coef(fit$modelStruct$corStruct, unconstrained = FALSE), error = function(e) NA)
  if (length(ps)) as.numeric(ps[1]) else NA_real_
}

if (SENSITIVITY) {
  sreg <- list()
  sadd <- function(...) sreg[[length(sreg) + 1]] <<- list(...)

  for (f in H3C) sadd(family="H3_logit", outcome=paste0("frame.",f,".comment"),
                      source="bydt", dt="comment", col=paste0(f,"_share"), tf="logit")
  for (f in H3P) sadd(family="H3_post_logit", outcome=paste0("frame.",f,".post"),
                      source="bydt", dt="post", col=paste0(f,"_share"), tf="logit")
  if (!"stance_score_sens_mean" %in% names(bydt)) {
    stop("series_by_doctype.csv lacks stance_score_sens_mean; rerun build_series.py")
  }
  sadd(family="H2_sens", outcome="stance.sens.comment", source="bydt", dt="comment",
       col="stance_score_sens_mean", tf="identity")
  sadd(family="H2_sens", outcome="stance.sens.post", source="bydt", dt="post",
       col="stance_score_sens_mean", tf="identity")

  H4BASE <- c("care","fairness","loyalty","authority","sanctity")
  needed_split <- unlist(lapply(H4BASE, function(f) paste0("mfd_", f, c("_virtue_mean", "_vice_mean"))))
  if (!all(needed_split %in% names(bydt))) {
    stop("series_by_doctype.csv lacks MFD virtue/vice columns; rerun build_series.py")
  }
  for (v in c("virtue", "vice")) {
    fam <- paste0("H4_", v)
    for (f in H4BASE) for (dt in c("comment", "post")) {
      sadd(family=fam, outcome=paste("mfd", f, v, dt, sep="."), source="bydt", dt=dt,
           col=paste0("mfd_", f, "_", v, "_mean"), tf="identity")
    }
  }

  rows_s <- list()
  for (e in sreg) {
    d <- get_series(e)
    n_clamped <- attr(d, "n_clamped")
    r <- fit_its(d)
    ex <- extract(r$fit)
    ex$family <- e$family; ex$outcome <- e$outcome; ex$transform <- e$tf
    ex$cor_struct <- r$cor; ex$ar1_phi <- phi_of(r$fit); ex$n_obs <- r$n
    ex$n_clamped <- ifelse(is.null(n_clamped), 0L, n_clamped)
    rows_s[[length(rows_s) + 1]] <- ex
  }
  sens <- do.call(rbind, rows_s)
  sens$p_bh <- NA_real_
  for (fam in unique(sens$family)) {
    idx <- sens$family == fam
    sens$p_bh[idx] <- p.adjust(sens$p_raw[idx], method = "BH")
  }
  sens$sig_bh <- sens$p_bh < 0.05

  primary_path <- file.path(OUT, "its_results.csv")
  if (!file.exists(primary_path)) stop("Primary its_results.csv is required for sensitivity comparison")
  primary <- read.csv(primary_path)
  sens$primary_outcome <- sens$outcome
  sens$primary_outcome[sens$family == "H2_sens"] <- sub("stance.sens", "stance", sens$outcome[sens$family == "H2_sens"], fixed=TRUE)
  h4idx <- grepl("^H4_", sens$family)
  sens$primary_outcome[h4idx] <- sub("\\.(virtue|vice)\\.", ".", sens$outcome[h4idx])
  pmatch <- match(paste(sens$primary_outcome, sens$term), paste(primary$outcome, primary$term))
  if (any(is.na(pmatch))) stop("Could not match every sensitivity row to a primary result")
  sens$primary_family <- primary$family[pmatch]
  sens$primary_estimate <- primary$estimate[pmatch]
  sens$primary_p_bh <- primary$p_bh[pmatch]
  sens$primary_sig_bh <- primary$sig_bh[pmatch]
  sens$sign_agree <- sign(sens$estimate) == sign(sens$primary_estimate)
  sens$fdr_sig_agree <- sens$sig_bh == sens$primary_sig_bh
  sens$sign_flip <- !sens$sign_agree
  sens$significance_flip <- !sens$fdr_sig_agree
  sens$any_flip <- sens$sign_flip | sens$significance_flip
  sens <- sens[, c("family","outcome","transform","term","estimate","se","df","t",
                   "ci_lo","ci_hi","p_raw","p_bh","sig_bh","cor_struct","ar1_phi","n_obs",
                   "n_clamped","primary_family","primary_outcome","primary_estimate",
                   "primary_p_bh","primary_sig_bh","sign_agree","fdr_sig_agree",
                   "sign_flip","significance_flip","any_flip")]

  atomic_csv <- function(x, path) {
    tmp <- paste0(path, ".tmp")
    write.csv(x, tmp, row.names=FALSE)
    if (!file.rename(tmp, path)) stop("Atomic rename failed: ", path)
  }
  atomic_lines <- function(x, path) {
    tmp <- paste0(path, ".tmp")
    writeLines(x, tmp)
    if (!file.rename(tmp, path)) stop("Atomic rename failed: ", path)
  }
  logit <- sens[grepl("^H3", sens$family), ]
  stance <- sens[sens$family == "H2_sens", ]
  mfd <- sens[grepl("^H4", sens$family), ]
  atomic_csv(logit, file.path(OUT, "sensitivity_logit_h3.csv"))
  atomic_csv(stance, file.path(OUT, "sensitivity_stance_h2.csv"))
  atomic_csv(mfd, file.path(OUT, "sensitivity_mfd_split.csv"))

  fmt_s <- function(x, d=4) formatC(x, format="f", digits=d)
  comparison_table <- function(x) {
    out <- c("| outcome | term | sens sign | primary sign | sens FDR sig | primary FDR sig | agreement |",
             "|---|---|:--:|:--:|:--:|:--:|:--:|")
    for (i in seq_len(nrow(x))) {
      r <- x[i, ]
      out <- c(out, sprintf("| %s | %s | %s | %s | %s | %s | %s |",
               r$outcome, r$term, ifelse(r$estimate >= 0, "+", "-"),
               ifelse(r$primary_estimate >= 0, "+", "-"),
               ifelse(r$sig_bh, "yes", "no"), ifelse(r$primary_sig_bh, "yes", "no"),
               ifelse(r$any_flip, "**FLIP**", "same")))
    }
    out
  }
  h3_all_agree <- all(logit$sign_agree & logit$fdr_sig_agree)
  stance_null <- !any(stance$sig_bh)
  av <- mfd[mfd$outcome == "mfd.authority.virtue.post" & mfd$term == "slope", ]
  ax <- mfd[mfd$outcome == "mfd.authority.vice.post" & mfd$term == "slope", ]
  driver <- if (nrow(av) == 1 && nrow(ax) == 1) {
    if (av$sig_bh && !ax$sig_bh) "authority.virtue"
    else if (ax$sig_bh && !av$sig_bh) "authority.vice"
    else if (av$sig_bh && ax$sig_bh) "both authority.virtue and authority.vice"
    else if (av$estimate > 0 && ax$estimate <= 0) "authority.virtue directionally (neither split slope is FDR-significant)"
    else if (ax$estimate > 0 && av$estimate <= 0) "authority.vice directionally (neither split slope is FDR-significant)"
    else "neither valence uniquely (neither split slope is FDR-significant)"
  } else "undetermined"

  md <- c("# ITS sensitivity analyses", "",
          "Sensitivity families are fit separately from the primary H1/H2/H3/H3_post/H4/H4_post families. Primary outputs and primary BH-FDR membership are untouched.", "",
          "## H3 logit-share functional form", "",
          sprintf("Fixed boundary clamp delta=1e-3; %d cells were clamped across outcome series (counts are outcome-specific and therefore may repeat cells).", sum(logit$n_clamped)),
          "Logit level/slope coefficients are log-odds changes. Compare sign and FDR significance, not raw magnitude, with the linear-share primary model.", "",
          ifelse(h3_all_agree, "All H3 frame level/slope results retain both sign and FDR-significance status.", "At least one H3 result changes sign or FDR-significance status; rows are flagged below."), "",
          comparison_table(logit), "",
          "## H2 stance without topic-confound terms", "",
          ifelse(stance_null, "The H2 stance null holds after excluding collapse/extinction/apocalypse/apocalyptic.", "The sensitivity stance family contains an FDR-significant result; the primary H2 null is not fully robust."), "",
          comparison_table(stance), "",
          "## H4 virtue/vice split", "",
          sprintf("The post-side authority slope rise is driven by %s.", driver), "",
          comparison_table(mfd))
  atomic_lines(md, file.path(OUT, "sensitivity_summary.md"))

  clamp_by_outcome <- setNames(as.list(logit$n_clamped[logit$term == "level"]),
                               logit$outcome[logit$term == "level"])
  rec_s <- list(mode="sensitivity_only", break_time_index=BREAK, delta_logit=1e-3,
                families=as.list(table(sapply(sreg, function(e) e$family))),
                clamp_counts=clamp_by_outcome, h3_all_sign_and_fdr_agree=h3_all_agree,
                h2_stance_null_holds=stance_null, authority_post_slope_driver=driver,
                fdr="BH within each sensitivity family; primary families untouched",
                outputs=c("sensitivity_logit_h3.csv","sensitivity_stance_h2.csv",
                          "sensitivity_mfd_split.csv","sensitivity_summary.md"))
  atomic_lines(jsonlite::toJSON(rec_s, auto_unbox=TRUE, pretty=TRUE),
               file.path(OUT, "sensitivity_run_record.json"))
  cat("ITS sensitivities done ->", OUT, "\n")
  quit(save="no", status=0)
}

rows <- list()
fits <- list()
for (e in reg) {
  d <- get_series(e)
  r <- fit_its(d)
  fits[[e$outcome]] <- list(entry = e, fit = r$fit, d = d)
  ex <- extract(r$fit)
  ex$family <- e$family; ex$outcome <- e$outcome; ex$transform <- e$tf
  ex$cor_struct <- r$cor; ex$ar1_phi <- phi_of(r$fit); ex$n_obs <- r$n
  rows[[length(rows) + 1]] <- ex
}
res <- do.call(rbind, rows)

res$p_bh <- NA_real_
for (fam in unique(res$family)) {
  idx <- res$family == fam
  res$p_bh[idx] <- p.adjust(res$p_raw[idx], method = "BH")
}
res$sig_bh <- res$p_bh < 0.05
res <- res[, c("family","outcome","transform","term","estimate","se","df","t",
               "ci_lo","ci_hi","p_raw","p_bh","sig_bh","cor_struct","ar1_phi","n_obs")]
write.csv(res, file.path(OUT, "its_results.csv"), row.names = FALSE)

# Placebo break in the pre-intervention window.
placebo <- list()
for (e in reg) {
  d <- get_series(e)
  dpre <- d[d$time_index < BREAK, ]
  r <- tryCatch(fit_its(dpre, brk = PLACEBO_BREAK), error = function(err) NULL)
  if (is.null(r)) next
  ex <- tryCatch(extract(r$fit), error = function(err) NULL)
  if (is.null(ex)) next
  ex$outcome <- e$outcome; ex$family <- e$family; ex$n_obs <- r$n; ex$cor_struct <- r$cor
  placebo[[length(placebo) + 1]] <- ex
}
placebo_df <- do.call(rbind, placebo)
write.csv(placebo_df, file.path(OUT, "robustness_placebo.csv"), row.names = FALSE)

# Leave out r/environment.
loso <- list()
for (e in reg) {
  d <- get_series(e)
  d2 <- d[d$subreddit != "environment", ]
  r <- fit_its(d2)
  ex <- extract(r$fit)
  ex$outcome <- e$outcome; ex$family <- e$family; ex$n_obs <- r$n; ex$cor_struct <- r$cor
  loso[[length(loso) + 1]] <- ex
}
loso_df <- do.call(rbind, loso)
write.csv(loso_df, file.path(OUT, "robustness_loso_environment.csv"), row.names = FALSE)

# Correlations among monthly comment-side series.
key <- c("climate_relevance.comment","volume.comment","comment_post_ratio",
         "frame.scientific.comment","frame.energy_geopolitical.comment",
         "frame.lifestyle_behavioural.comment","frame.economic.comment",
         "frame.ethical_moral.comment",
         "sentiment_polarity.comment","stance.comment",
         "mfd.individualising.comment","mfd.binding.comment")
key <- key[key %in% names(fits)]
wide <- NULL
for (nm in key) {
  d <- fits[[nm]]$d[, c("subreddit","time_index","y")]
  names(d)[3] <- nm
  wide <- if (is.null(wide)) d else merge(wide, d, by = c("subreddit","time_index"), all = TRUE)
}
cormat <- cor(wide[, key], use = "pairwise.complete.obs", method = "pearson")
write.csv(round(cormat, 3), file.path(OUT, "triangulation_correlations.csv"))

fmt <- function(x, d=4) formatC(x, format="f", digits=d)
md <- c("# H1/H3 Interrupted Time Series — results", "",
        sprintf("Pooled GLS across %d climate subreddits; subreddit fixed-effect intercepts; %s AR(1) within subreddit. Break at time_index=%d (March 2022). b2=level, b3=slope change. BH-FDR within family.",
                length(CLIM), "gap-aware corCAR1", BREAK), "",
        "## Primary estimates (BH-FDR within family)", "",
        "| family | outcome | term | estimate | 95% CI | p_raw | p_BH | sig |",
        "|---|---|---|---:|---|---:|---:|:--:|")
for (i in seq_len(nrow(res))) {
  r <- res[i, ]
  md <- c(md, sprintf("| %s | %s | %s | %s | [%s, %s] | %s | %s | %s |",
      r$family, r$outcome, r$term, fmt(r$estimate),
      fmt(r$ci_lo), fmt(r$ci_hi), fmt(r$p_raw), fmt(r$p_bh),
      ifelse(isTRUE(r$sig_bh), "**yes**", "no")))
}
md <- c(md, "", "## Robustness", "",
        "- **Placebo (Nov-2021 break, pre-intervention window only, bins 0-4):** see `robustness_placebo.csv`. Few months → low power; near-null expected.",
        "- **LOSO-environment (drop dominant subreddit):** see `robustness_loso_environment.csv`; compare sign/significance to primary.",
        "- **Triangulation H1/H2/H3/H4:** Pearson correlations among comment-side monthly series (H1 attention, H2 sentiment/stance, H3 frames, H4 moral composites) in `triangulation_correlations.csv`.",
        "", "## Notes",
        "- `security` frame dropped (no STM topic; structurally 0) — H3 security has no instrument support.",
        "- Frame outcomes are conditional shares within the cell's climate-attention mass.",
        "- Feb-2022 (bin 5) absent by design; corCAR1 respects the gap.")
writeLines(md, file.path(OUT, "its_summary.md"))

rec <- list(break_time_index = BREAK, placebo_break = PLACEBO_BREAK,
            subreddits = CLIM, n_outcomes = length(reg),
            families = as.list(table(sapply(reg, function(e) e$family))),
            ar1 = "corCAR1(form=~time_index|subreddit), gap-aware",
            fdr = "BH within family over outcome x {level,slope}",
            R_version = as.character(getRversion()),
            nlme_version = as.character(packageVersion("nlme")),
            outputs = c("its_results.csv","robustness_placebo.csv",
                        "robustness_loso_environment.csv","triangulation_correlations.csv",
                        "its_summary.md"))
writeLines(jsonlite::toJSON(rec, auto_unbox = TRUE, pretty = TRUE),
           file.path(OUT, "its_run_record.json"))
cat("ITS done ->", OUT, "\n")
