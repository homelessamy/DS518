#!/usr/bin/env Rscript
# STM preparation, K search, and fitting. The Python driver handles Parquet I/O.

suppressMessages({
  library(stm)
})

args <- commandArgs(trailingOnly = TRUE)
getarg <- function(flag, default = NA) {
  i <- which(args == flag)
  if (length(i) == 1 && i < length(args)) return(args[i + 1])
  default
}
stage   <- getarg("--stage")
doctype <- getarg("--doctype")
indir   <- getarg("--indir")
outdir  <- getarg("--outdir")
seed    <- as.integer(getarg("--seed", "42"))
threads <- as.integer(getarg("--threads", "16"))
lower_thresh <- as.integer(getarg("--lower-thresh", "20"))
halt_loss <- as.numeric(getarg("--halt-doc-loss-pct", "5"))
kgrid <- as.integer(strsplit(getarg("--kgrid", "30,40,50,60,70"), ",")[[1]])
max_search <- as.integer(getarg("--max-em-its-search", "75"))
max_fit <- as.integer(getarg("--max-em-its-fit", "150"))
emtol <- as.numeric(getarg("--emtol", "1e-5"))
chosenK <- as.integer(getarg("--K", "0"))
ckpt_every <- as.integer(getarg("--checkpoint-every", "5"))
if (is.na(ckpt_every) || ckpt_every < 1) ckpt_every <- 5L

dir.create(outdir, showWarnings = FALSE, recursive = TRUE)
set.seed(seed)

ok <- requireNamespace("RhpcBLASctl", quietly = TRUE)
if (ok) {
  RhpcBLASctl::blas_set_num_threads(threads)
  RhpcBLASctl::omp_set_num_threads(threads)
} else {
  Sys.setenv(OMP_NUM_THREADS = threads, OPENBLAS_NUM_THREADS = threads)
}

custom_stop <- c("amp","gt","lt","https","www","urltoken","x200b","edit","deleted","removed")

log_msg <- function(...) cat(sprintf("[R %s] %s\n", stage, paste0(...)))

# Fallback used on hosts without jsonlite.
jsonlite_to_json <- function(x) {
  if (requireNamespace("jsonlite", quietly = TRUE)) return(jsonlite::toJSON(x, auto_unbox = TRUE, pretty = TRUE, null = "null"))
  enc <- function(v) {
    if (is.null(v) || length(v) == 0) return("null")
    if (is.character(v)) {
      if (length(v) > 1) return(paste0("[", paste0("\"", v, "\"", collapse = ","), "]"))
      return(paste0("\"", v, "\""))
    }
    if (is.logical(v)) return(if (length(v) > 1) paste0("[", paste0(tolower(as.character(v)), collapse = ","), "]") else tolower(as.character(v)))
    if (length(v) > 1) return(paste0("[", paste0(v, collapse = ","), "]"))
    as.character(v)
  }
  paste0("{", paste0(sprintf("\"%s\":%s", names(x), sapply(x, enc)), collapse = ","), "}")
}

read_corpus_csv <- function(path) {
  df <- read.csv(path, stringsAsFactors = FALSE, colClasses = "character",
                 quote = "\"", na.strings = c("NA"))
  df$text_topic[is.na(df$text_topic)] <- ""
  df$time_index <- as.numeric(df$time_index)
  df$created_utc <- as.numeric(df$created_utc)
  df
}

prep_documents <- function(df, doctype) {
  if (doctype == "comments") {
    df$subreddit <- droplevels(factor(df$subreddit))
  } else {
    df$subreddit <- factor(df$subreddit)
  }
  meta <- data.frame(
    doc_id = df$doc_id, subreddit = df$subreddit,
    window = df$window, time_index = df$time_index,
    document_type = df$document_type, created_utc = df$created_utc,
    stringsAsFactors = FALSE
  )
  proc <- textProcessor(
    documents = df$text_topic, metadata = meta,
    lowercase = FALSE, removestopwords = FALSE, removenumbers = TRUE,
    removepunctuation = FALSE, stem = FALSE, customstopwords = custom_stop,
    verbose = TRUE
  )
  out <- prepDocuments(proc$documents, proc$vocab, proc$meta,
                       lower.thresh = lower_thresh, verbose = TRUE)
  list(proc = proc, out = out, n_input = nrow(df),
       factor_levels = levels(df$subreddit))
}

if (stage == "prep") {
  df <- read_corpus_csv(file.path(indir, "corpus.csv"))
  log_msg("input docs: ", nrow(df))
  pp <- prep_documents(df, doctype)
  n_in <- pp$n_input
  n_after_proc <- length(pp$proc$documents)
  n_after_prep <- length(pp$out$documents)
  removed_total <- n_in - n_after_prep
  pct_removed <- 100 * removed_total / n_in
  log_msg(sprintf("docs: input=%d afterTextProcessor=%d afterPrepDocuments=%d removed=%.2f%%",
                  n_in, n_after_proc, n_after_prep, pct_removed))

  prep <- pp$out
  saveRDS(prep, file.path(outdir, "prep.rds"))
  diag <- list(
    document_type = doctype, n_input = n_in,
    n_after_textprocessor = n_after_proc, n_after_prepdocuments = n_after_prep,
    docs_removed = removed_total, pct_docs_removed = round(pct_removed, 4),
    n_vocab = length(prep$vocab), lower_thresh = lower_thresh,
    factor_levels_kept = pp$factor_levels,
    factor_levels_dropped = setdiff(
      if (doctype == "comments")
        c("climate","climatechange","environment","sustainability","worldnews","europe","geopolitics")
      else character(0),
      pp$factor_levels),
    halt_doc_loss_pct = halt_loss,
    halt_triggered = pct_removed > halt_loss
  )
  writeLines(jsonlite_to_json(diag), file.path(outdir, "prep_diagnostics.json"))
  if (pct_removed > halt_loss) {
    log_msg(sprintf("HALT: prepDocuments removed %.2f%% > %.2f%% threshold", pct_removed, halt_loss))
    quit(status = 3)
  }
  quit(status = 0)
}

if (stage == "ksearch") {
  prep <- readRDS(file.path(outdir, "prep.rds"))
  log_msg("searchK over K = ", paste(kgrid, collapse = ","))
  kres <- searchK(prep$documents, prep$vocab, K = kgrid,
                  prevalence = ~ subreddit + s(time_index),
                  data = prep$meta, init.type = "Spectral",
                  seed = seed, max.em.its = max_search, verbose = TRUE)
  saveRDS(kres, file.path(outdir, "k_selection_results.rds"))
  res <- as.data.frame(lapply(kres$results, function(c) unlist(c)))
  write.csv(res, file.path(outdir, "k_selection_results.csv"), row.names = FALSE)

  # Select among non-dominated coherence and exclusivity results.
  semcoh <- as.numeric(res$semcoh)
  exclus <- if (!is.null(res$exclus)) as.numeric(res$exclus) else rep(NA, nrow(res))
  Kv <- as.numeric(res$K)
  heldout <- as.numeric(res$heldout)
  pareto <- rep(TRUE, length(Kv))
  if (all(!is.na(exclus))) {
    for (i in seq_along(Kv)) for (j in seq_along(Kv)) {
      if (i != j && semcoh[j] >= semcoh[i] && exclus[j] >= exclus[i] &&
          (semcoh[j] > semcoh[i] || exclus[j] > exclus[i])) { pareto[i] <- FALSE; break }
    }
  }
  cand <- which(pareto)
  chosen <- Kv[cand[which.max(heldout[cand])]]
  rationale <- sprintf(
    "Pareto-optimal Ks over (semantic coherence, exclusivity): {%s}. Among these, K=%d has the highest held-out likelihood (%.4f). Grid frozen at {%s} (addendum A9).",
    paste(Kv[pareto], collapse = ","), chosen, heldout[cand[which.max(heldout[cand])]],
    paste(kgrid, collapse = ","))
  pf <- list(document_type = doctype, K_grid = kgrid, pareto_optimal_K = Kv[pareto],
             chosen_K = chosen, rationale = rationale,
             results = lapply(seq_len(nrow(res)), function(i) list(
               K = Kv[i], heldout = heldout[i], semcoh = semcoh[i],
               exclus = if (is.na(exclus[i])) NULL else exclus[i],
               residual = as.numeric(res$residual)[i], lbound = as.numeric(res$lbound)[i])))
  writeLines(jsonlite_to_json(pf), file.path(outdir, "pareto_frontier.json"))

  png(file.path(outdir, "k_selection_diagnostic.png"), width = 1100, height = 850, res = 110)
  par(mfrow = c(2, 2))
  plot(Kv, heldout, type = "b", pch = 19, xlab = "K", ylab = "Held-out likelihood",
       main = "Held-out likelihood"); abline(v = chosen, lty = 2, col = "red")
  plot(Kv, semcoh, type = "b", pch = 19, xlab = "K", ylab = "Semantic coherence",
       main = "Semantic coherence"); abline(v = chosen, lty = 2, col = "red")
  if (all(!is.na(exclus))) {
    plot(Kv, exclus, type = "b", pch = 19, xlab = "K", ylab = "Exclusivity",
         main = "Exclusivity"); abline(v = chosen, lty = 2, col = "red")
  } else plot.new()
  plot(Kv, as.numeric(res$residual), type = "b", pch = 19, xlab = "K",
       ylab = "Residual", main = "Residuals"); abline(v = chosen, lty = 2, col = "red")
  dev.off()

  log_msg("fitting sample model at chosen K=", chosen, " for FREX preview")
  fit0 <- stm(prep$documents, prep$vocab, K = chosen,
              prevalence = ~ subreddit + s(time_index), data = prep$meta,
              init.type = "Spectral", seed = seed, max.em.its = max_search, verbose = FALSE)
  lab <- labelTopics(fit0, n = 15)
  frex_df <- data.frame(topic = seq_len(chosen),
                        frex = apply(lab$frex, 1, paste, collapse = ", "),
                        prob = apply(lab$prob, 1, paste, collapse = ", "),
                        stringsAsFactors = FALSE)
  write.csv(frex_df, file.path(outdir, sprintf("frex_at_chosenK_%d.csv", chosen)), row.names = FALSE)
  saveRDS(fit0, file.path(outdir, sprintf("sample_fit_k%d.rds", chosen)))
  log_msg("ksearch complete; chosen K=", chosen)
  quit(status = 0)
}

if (stage == "fit") {
  prep <- readRDS(file.path(outdir, "prep.rds"))
  K <- chosenK
  if (K <= 0) stop("--K must be provided for fit stage")
  log_msg("full fit at K=", K, " on ", length(prep$documents),
          " docs; checkpoint every ", ckpt_every, " EM iterations")

  # stm treats max.em.its as cumulative when continuing from an existing model.
  ckpt_path <- file.path(outdir, sprintf("fit_checkpoint_k%d.rds", K))
  save_checkpoint <- function(fit, iters) {
    tmp <- paste0(ckpt_path, ".tmp")
    saveRDS(list(fit = fit, iters = iters, K = K, seed = seed,
                 max_fit = max_fit, emtol = emtol, ts = format(Sys.time())), tmp)
    file.rename(tmp, ckpt_path)
  }

  fit <- NULL; done_its <- 0L
  if (file.exists(ckpt_path)) {
    ck <- tryCatch(readRDS(ckpt_path), error = function(e) NULL)
    if (!is.null(ck) && isTRUE(ck$K == K) && !is.null(ck$fit)) {
      fit <- ck$fit
      done_its <- length(fit$convergence$bound)
      log_msg(sprintf("RESUMING from checkpoint at %d iterations", done_its))
    } else {
      log_msg("checkpoint present but K mismatch / unreadable -> fresh fit")
    }
  }

  converged <- !is.null(fit) && isTRUE(fit$convergence$converged)
  while (!converged && done_its < max_fit) {
    target <- min(done_its + ckpt_every, max_fit)
    if (is.null(fit)) {
      log_msg(sprintf("fit chunk -> %d its (fresh Spectral init)", target))
      fit <- stm(prep$documents, prep$vocab, K = K,
                 prevalence = ~ subreddit + s(time_index), data = prep$meta,
                 init.type = "Spectral", seed = seed, max.em.its = target,
                 emtol = emtol, verbose = TRUE)
    } else {
      log_msg(sprintf("fit chunk -> %d its (continue from %d)", target, done_its))
      fit <- stm(prep$documents, prep$vocab, K = K,
                 prevalence = ~ subreddit + s(time_index), data = prep$meta,
                 seed = seed, max.em.its = target, emtol = emtol,
                 verbose = TRUE, model = fit)
    }
    new_its <- length(fit$convergence$bound)
    save_checkpoint(fit, new_its)
    converged <- isTRUE(fit$convergence$converged) || new_its <= done_its
    log_msg(sprintf("checkpoint saved at %d iterations (converged=%s)",
                    new_its, converged))
    done_its <- new_its
  }
  log_msg(sprintf("fit loop done; iterations=%d converged=%s",
                  done_its, isTRUE(fit$convergence$converged)))
  saveRDS(fit, file.path(outdir, sprintf("final_k%d.rds", K)))

  # Dispersion above one may indicate too few topics.
  resid <- tryCatch(checkResiduals(fit, prep$documents), error = function(e) NULL)
  if (!is.null(resid)) {
    rd <- list(dispersion = as.numeric(resid$dispersion),
               df = as.numeric(resid$df), pvalue = as.numeric(resid$pvalue),
               interpretation = if (as.numeric(resid$dispersion) > 1)
                 "dispersion>1: residual over-dispersion, more topics could help (grid frozen at A9)"
               else "dispersion<=1: no residual over-dispersion")
    writeLines(jsonlite_to_json(rd), file.path(outdir, "residuals.json"))
    log_msg(sprintf("residual dispersion = %.4f (df=%g)", rd$dispersion, rd$df))
  }

  bound <- fit$convergence$bound
  delta <- c(NA, diff(bound))
  write.csv(data.frame(em_iter = seq_along(bound), lower_bound = bound, delta = delta),
            file.path(outdir, "convergence_trace.csv"), row.names = FALSE)

  lab <- labelTopics(fit, n = 15)
  tt <- data.frame(topic = seq_len(K),
                   prob_terms = apply(lab$prob, 1, paste, collapse = ", "),
                   frex_terms = apply(lab$frex, 1, paste, collapse = ", "),
                   stringsAsFactors = FALSE)
  write.csv(tt, file.path(outdir, "topic_terms.csv"), row.names = FALSE)

  write.csv(data.frame(topic = seq_len(K),
                       provisional_label = apply(lab$frex[, 1:5, drop = FALSE], 1, paste, collapse = "_"),
                       top_frex = apply(lab$frex, 1, paste, collapse = ", "),
                       needs_human_review = TRUE),
            file.path(outdir, "topic_labels_provisional.csv"), row.names = FALSE)

  theta <- fit$theta
  colnames(theta) <- paste0("topic_", seq_len(K))
  tp <- cbind(data.frame(doc_id = prep$meta$doc_id, document_type = prep$meta$document_type,
                         subreddit = prep$meta$subreddit, window = prep$meta$window,
                         created_utc = prep$meta$created_utc, time_index = prep$meta$time_index,
                         stringsAsFactors = FALSE), as.data.frame(theta))
  write.csv(tp, file.path(outdir, "topic_proportions.csv"), row.names = FALSE)

  logbeta <- fit$beta$logbeta[[1]]
  vocab <- fit$vocab
  K2 <- nrow(logbeta); V <- ncol(logbeta)
  beta_long <- data.frame(
    topic_id = rep(seq_len(K2), times = V),
    term = rep(vocab, each = K2),
    log_prob = as.vector(logbeta))
  write.csv(beta_long, file.path(outdir, "beta_matrix.csv"), row.names = FALSE)

  # Use stm's relative-bound convergence flag; absolute deltas scale with corpus size.
  final_delta <- delta[length(delta)]
  rel_delta <- if (!is.na(final_delta)) abs(final_delta) / abs(bound[length(bound)]) else NA
  conv <- list(K = K, em_iterations = length(bound),
               final_bound = bound[length(bound)],
               final_delta = final_delta,
               final_rel_delta = rel_delta,
               converged = isTRUE(fit$convergence$converged),
               max_em_its = max_fit,
               hit_max_its = length(bound) >= max_fit)
  writeLines(jsonlite_to_json(conv), file.path(outdir, "fit_convergence.json"))
  si <- capture.output(sessionInfo())
  writeLines(si, file.path(outdir, "sessionInfo.txt"))
  log_msg("full fit complete; iterations=", length(bound))
  quit(status = 0)
}

stop(sprintf("unknown stage: %s", stage))
