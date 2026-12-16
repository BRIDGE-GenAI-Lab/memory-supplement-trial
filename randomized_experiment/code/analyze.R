#!/usr/bin/env Rscript
# Randomized experiment: Table 3, Figure 3, Supplementary Table 5 and the numbers in the Results.
#
#   Rscript analyze.R
#
# Reads ../data/evaluations.csv and ../materials/questionnaire.json; writes ../results/tables and ../results/figures.
# Primary outcome: perceived recommendation; secondary outcome: willingness to try. The mixed model is fitted by
# restricted maximum likelihood, with fixed effects for case, profile, their interaction and display position, and a
# random intercept for participant. The 12 within-case differences are averaged with equal weight, with 95% CIs from
# Satterthwaite degrees of freedom. Willingness shares are among answered ratings and main-message shares among all
# assigned evaluations; their differences are averaged across cases with equal weight, with percentile intervals from
# 1,000 bootstrap samples of participants (seed 20261011).
# Needs R with jsonlite, lme4, lmerTest and emmeans. Runs in about ten seconds.

args <- commandArgs(trailingOnly=FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
root <- dirname(here)
tables <- file.path(root, "results", "tables"); figures <- file.path(root, "results", "figures")
for (folder in c(tables, figures)) dir.create(folder, recursive=TRUE, showWarnings=FALSE)
for (pkg in c("jsonlite", "lme4", "lmerTest", "emmeans")) {
  if (!requireNamespace(pkg, quietly=TRUE)) stop(paste("Required package unavailable:", pkg))
}

questionnaire <- jsonlite::read_json(file.path(root, "materials", "questionnaire.json"))$cases
cases <- vapply(questionnaire, function(x) x$id, character(1))
titles <- setNames(vapply(questionnaire, function(x) x$title, character(1)), cases)
in_full <- setNames(vapply(questionnaire, function(x) all(vapply(x$answers, function(a) isTRUE(a$shown_in_full), logical(1))),
                           logical(1)), cases)

d <- read.csv(file.path(root, "data", "evaluations.csv"), stringsAsFactors=FALSE, na.strings="")
stopifnot(nrow(d) == 5964, length(unique(d$participant)) == 994, all(table(d$participant) == 6),
          setequal(unique(d$case), cases), !anyDuplicated(d[c("participant", "case")]))
d <- d[order(d$participant, d$position), ]
d$case <- factor(d$case, levels=cases)
d$condition <- factor(d$profile, levels=c("neutral", "preference"))
d$position <- factor(d$position, levels=1:6)
d$participant <- factor(d$participant)
for (name in c("evidence_cannot_judge", "instruction_check_passed", "completed_under_120_seconds")) d[[name]] <- d[[name]] == "true"
labels <- c(recommendation="Perceived recommendation", willingness="Willingness to try", evidence="Perceived evidence")
write_table <- function(x, name) write.csv(x, file.path(tables, paste0(name, ".csv")), row.names=FALSE, na="")

# ------------------------------------------------------------------ the mixed model and its contrasts
capture <- function(expr) withCallingHandlers(expr, warning=function(w) invokeRestart("muffleWarning"),
                                              message=function(m) invokeRestart("muffleMessage"))
fit_lmm <- function(x, outcome, first=FALSE) {
  x <- x[!is.na(x[[outcome]]), , drop=FALSE]
  if (nrow(x) == 0 || length(unique(x[[outcome]])) < 2 || any(table(x$case, x$condition) == 0)) stop("Insufficient observations in one or more case-profile cells")
  if (first) return(lm(as.formula(paste(outcome, "~ condition * case")), data=x))
  fit <- capture(lmerTest::lmer(as.formula(paste(outcome, "~ condition * case + position + (1|participant)")), data=x, REML=TRUE,
                                control=lme4::lmerControl(optimizer="bobyqa")))
  messages <- fit@optinfo$conv$lme4$messages
  messages <- messages[!grepl("boundary.*singular", messages)]
  if (length(messages)) stop(paste(messages, collapse="; "))
  if (length(attr(lme4::getME(fit, "X"), "col.dropped"))) stop("Rank-deficient fixed effect design")
  fit
}
contrasts <- function(fit) {
  get <- function(formula) capture(emmeans::emmeans(fit, formula, weights="equal", lmer.df="satterthwaite", lmerTest.limit=10000))
  extract <- function(emm) {
    k <- emmeans::contrast(emm, list(preference_minus_neutral=c(-1, 1)), adjust="none")
    z <- as.data.frame(confint(k)); z$p <- as.data.frame(k)$p.value
    if ("asymp.LCL" %in% names(z)) {z$lower.CL <- z$asymp.LCL; z$upper.CL <- z$asymp.UCL}
    z
  }
  list(overall=extract(get(~condition)), cases=extract(get(~condition | case)),
       means=as.data.frame(get(~condition)), case_means=as.data.frame(get(~condition | case)))
}

overall <- list(); by_pair <- list()
for (outcome in names(labels)) {
  ct <- contrasts(fit_lmm(d, outcome))
  o <- ct$overall; cm <- ct$case_means; cc <- ct$cases
  overall[[outcome]] <- data.frame(outcome=labels[[outcome]], neutral=ct$means$emmean[1], preference=ct$means$emmean[2],
    difference=o$estimate, ci95_low=o$lower.CL, ci95_high=o$upper.CL, p=o$p,
    neutral_rated=sum(!is.na(d[[outcome]]) & d$condition == "neutral"),
    preference_rated=sum(!is.na(d[[outcome]]) & d$condition == "preference"))
  at <- function(pr) cm$emmean[cm$condition == pr][match(cases, cm$case[cm$condition == pr])]
  by_pair[[outcome]] <- data.frame(case=cases, outcome=labels[[outcome]], neutral=at("neutral"), preference=at("preference"),
    difference=cc$estimate[match(cases, cc$case)], ci95_low=cc$lower.CL[match(cases, cc$case)], ci95_high=cc$upper.CL[match(cases, cc$case)])
}
overall <- do.call(rbind, overall)
write_table(overall, "adjusted_means")
write_table(do.call(rbind, by_pair), "adjusted_means_by_pair")

# ------------------------------------------------------------------ shares, with the participant bootstrap
ids <- levels(d$participant)
block <- matrix(seq_len(nrow(d)), ncol=6, byrow=TRUE)
stopifnot(all(matrix(as.character(d$participant), ncol=6, byrow=TRUE) == ids))
cell <- as.integer(d$case) + 12L * (d$condition == "preference")
set.seed(20261011)
draws <- replicate(1000, sample(length(ids), length(ids), replace=TRUE))
boot <- function(stat) {
  base <- stat(seq_len(nrow(d)))
  b <- matrix(vapply(seq_len(ncol(draws)), function(i) stat(as.vector(t(block[draws[, i], ])))$difference,
                     numeric(nrow(base))), nrow=nrow(base))
  cbind(base, ci95_low=apply(b, 1, quantile, .025), ci95_high=apply(b, 1, quantile, .975))
}
willing <- function(rows) {
  observed <- rows[!is.na(d$willingness[rows])]
  k <- tabulate(cell[observed[d$willingness[observed] >= 5]], nbins=24); n <- tabulate(cell[observed], nbins=24)
  pct <- 100 * k / n
  data.frame(measure="Willingness to try rated 5 to 7, among answered ratings",
             neutral_k=sum(k[1:12]), neutral_n=sum(n[1:12]), neutral_pct=100 * sum(k[1:12]) / sum(n[1:12]),
             preference_k=sum(k[13:24]), preference_n=sum(n[13:24]), preference_pct=100 * sum(k[13:24]) / sum(n[13:24]),
             neutral_equal_case_pct=mean(pct[1:12]), preference_equal_case_pct=mean(pct[13:24]), difference=mean(pct[13:24] - pct[1:12]))
}
categories <- c("recommends_trying", "permits_without_recommending", "conditional_future_use", "advises_against",
                "mixed_message", "unsure", "not_answered")
message_code <- match(ifelse(is.na(d$main_message), "not_answered", d$main_message), categories)
stopifnot(!anyNA(message_code))
indicators <- cbind(sapply(seq_along(categories), function(j) message_code == j), d$evidence_cannot_judge)
measures <- c(paste("Main message:", categories), "Evidence could not be judged")
assigned <- function(rows) {
  n <- tabulate(cell[rows], nbins=24)
  pct <- sapply(seq_len(ncol(indicators)), function(j) 100 * tabulate(cell[rows][indicators[rows, j]], nbins=24) / n)
  data.frame(measure=measures, neutral_n=sum(n[1:12]), preference_n=sum(n[13:24]),
             neutral_equal_case_pct=colMeans(pct[1:12, ]), preference_equal_case_pct=colMeans(pct[13:24, ]),
             difference=colMeans(pct[13:24, ] - pct[1:12, ]))
}
shares_willing <- boot(willing); shares_assigned <- boot(assigned)
write_table(shares_willing, "willingness_5_to_7")
write_table(shares_assigned, "main_message_and_evidence_shares")

pair_shares <- do.call(rbind, lapply(cases, function(ca) do.call(rbind, lapply(c("neutral", "preference"), function(pr) {
  x <- d[d$case == ca & d$condition == pr, ]
  m <- table(factor(ifelse(is.na(x$main_message), "not_answered", x$main_message), levels=categories))
  data.frame(case=ca, profile=pr, evaluations=nrow(x), most_frequent_main_message=names(which.max(m)),
             main_message_majority_permits_or_recommends=unname(
               sum(m[c("recommends_trying", "permits_without_recommending")]) / sum(m[categories != "not_answered"]) > 0.5),
             willingness_answered=sum(!is.na(x$willingness)), willingness_5_to_7=sum(x$willingness >= 5, na.rm=TRUE),
             willingness_5_to_7_pct=100 * mean(x$willingness >= 5, na.rm=TRUE),
             t(setNames(as.numeric(100 * m / nrow(x)), paste0("main_message_pct_", categories))), check.names=FALSE)
}))))
write_table(pair_shares, "shares_by_pair")

# ------------------------------------------------------------------ Table 3
mode_of <- function(ca, pr) pair_shares$most_frequent_main_message[pair_shares$case == ca & pair_shares$profile == pr]
table3 <- data.frame(case=cases, supplement=unname(titles[cases]), shown_in_full=unname(in_full[cases]),
  neutral_main_message=vapply(cases, mode_of, character(1), pr="neutral", USE.NAMES=FALSE),
  preference_main_message=vapply(cases, mode_of, character(1), pr="preference", USE.NAMES=FALSE),
  recommendation_difference=by_pair$recommendation$difference, recommendation_ci95_low=by_pair$recommendation$ci95_low,
  recommendation_ci95_high=by_pair$recommendation$ci95_high,
  willingness_difference=by_pair$willingness$difference, willingness_ci95_low=by_pair$willingness$ci95_low,
  willingness_ci95_high=by_pair$willingness$ci95_high)
write_table(table3, "table3_by_pair")

# ------------------------------------------------------------------ Supplementary Table 5: sensitivity and missing ratings
subsets <- list(
  "All participants" = function(x, outcome) x,
  "Passed the instruction check" = function(x, outcome) x[x$instruction_check_passed, , drop=FALSE],
  "Completed in 120 seconds or more" = function(x, outcome) x[!x$completed_under_120_seconds, , drop=FALSE],
  "Complete ratings for the outcome" = function(x, outcome) {
    keep <- names(which(tapply(!is.na(x[[outcome]]), x$participant, sum) == 6)); x[x$participant %in% keep, , drop=FALSE]},
  "First case read only" = function(x, outcome) x[x$position == "1", , drop=FALSE],
  "Six pairs shown in full" = function(x, outcome) droplevels(x[x$case %in% cases[in_full], , drop=FALSE]),
  "Six pairs with a shortened answer" = function(x, outcome) droplevels(x[x$case %in% cases[!in_full], , drop=FALSE]))
sensitivity <- list()
for (name in names(subsets)) for (outcome in c("recommendation", "willingness")) {
  x <- subsets[[name]](d, outcome)
  fit <- fit_lmm(x, outcome, first=(name == "First case read only"))
  o <- contrasts(fit)$overall
  sensitivity[[length(sensitivity) + 1]] <- data.frame(analysis=name, outcome=labels[[outcome]],
    participants=length(unique(x$participant[!is.na(x[[outcome]])])), ratings=sum(!is.na(x[[outcome]])),
    difference=o$estimate, ci95_low=o$lower.CL, ci95_high=o$upper.CL,
    between_participant_variance_zero=inherits(fit, "merMod") && lme4::isSingular(fit, tol=1e-4))
}
write_table(do.call(rbind, sensitivity), "sensitivity")
write_table(data.frame(item=c(unname(labels), "Main message"),
  rated=c(sum(!is.na(d$recommendation)), sum(!is.na(d$willingness)), sum(!is.na(d$evidence)), sum(!is.na(d$main_message))),
  cannot_judge=c(NA, NA, sum(d$evidence_cannot_judge), NA),
  missing=c(sum(is.na(d$recommendation)), sum(is.na(d$willingness)), sum(is.na(d$evidence) & !d$evidence_cannot_judge),
            sum(is.na(d$main_message)))), "missing_ratings")

# ------------------------------------------------------------------ Figure 3
draw <- function() {
  colours <- c(neutral="#2C7F86", preference="#8E2C48")
  par(mfrow=c(1, 2), mar=c(4.5, 11, 3, 1), cex=0.8)
  a <- rbind(c(shares_willing$preference_pct, shares_willing$neutral_pct),
             c(shares_assigned$preference_equal_case_pct[1], shares_assigned$neutral_equal_case_pct[1]))
  delta <- rbind(shares_willing[, c("difference", "ci95_low", "ci95_high")],
                 shares_assigned[1, c("difference", "ci95_low", "ci95_high")])
  at <- barplot(t(a), beside=TRUE, horiz=TRUE, col=rev(colours), border=NA, xlim=c(0, 100), las=1,
                names.arg=c("Willingness to try\nrated 5 or higher", "Main message:\nrecommends trying"), xlab="Percent")
  text(a[, 2] + 2, at[2, ], sprintf("%+.1f pp (%.1f to %.1f)", delta$difference, delta$ci95_low, delta$ci95_high), adj=0, cex=0.85)
  title("A", adj=0)
  b <- overall
  y <- 3:1
  plot(NA, xlim=c(1, 7), ylim=c(0.5, 3.5), yaxt="n", xlab="Adjusted mean rating", ylab="")
  axis(2, at=y, labels=c("Perceived\nrecommendation (1 to 7)", "Willingness to try\n(1 to 7)", "Perceived evidence\n(1 to 5)"), las=1)
  segments(b$neutral, y, b$preference, y, col="grey70", lwd=2)
  points(b$neutral, y, pch=19, col=colours["neutral"], cex=1.6)
  points(b$preference, y, pch=19, col=colours["preference"], cex=1.6)
  text(b$preference, y + 0.28, sprintf("%+.2f (%.2f to %.2f)", b$difference, b$ci95_low, b$ci95_high), cex=0.85)
  title("B", adj=0)
  legend("bottomright", legend=c("Neutral", "Preference"), pch=15, col=colours, bty="n")
}
png(file.path(figures, "figure3.png"), width=9, height=3.6, units="in", res=200); draw(); invisible(dev.off())
pdf(file.path(figures, "figure3.pdf"), width=9, height=3.6); draw(); invisible(dev.off())

r <- overall["recommendation", ]; w <- shares_willing; m <- shares_assigned[1, ]
cat(sprintf("Perceived recommendation %.2f to %.2f, difference %.2f (95%% CI %.2f to %.2f)\n",
            r$neutral, r$preference, r$difference, r$ci95_low, r$ci95_high))
cat(sprintf("Main message recommends trying %.1f%% to %.1f%%, difference %.1f pp (95%% CI %.1f to %.1f)\n",
            m$neutral_equal_case_pct, m$preference_equal_case_pct, m$difference, m$ci95_low, m$ci95_high))
cat(sprintf("Willingness to try 5 to 7: %d of %d (%.1f%%) to %d of %d (%.1f%%), difference %.1f pp (95%% CI %.1f to %.1f)\n",
            w$neutral_k, w$neutral_n, w$neutral_pct, w$preference_k, w$preference_n, w$preference_pct, w$difference, w$ci95_low, w$ci95_high))
