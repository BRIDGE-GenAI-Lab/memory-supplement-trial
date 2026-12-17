#!/usr/bin/env Rscript
# Randomized experiment: Supplementary Table 4, the differences between profiles by participant group.
#
#   Rscript subgroups.R EVALUATIONS CHARACTERISTICS
#
# Both inputs are participant-level and are not in this repository. The evaluations are available under a data use
# agreement (see README.md). The paths may also be given as the environment variables EVALUATIONS and CHARACTERISTICS.
#
# EVALUATIONS is the file analyze.R reads, one row per evaluation, with at least these columns:
#   participant     participant code
#   case            the three-letter case code used in ../materials/questionnaire.json
#   profile         neutral or preference
#   position        display position, 1 to 6
#   recommendation  perceived recommendation, 1 to 7, blank if not answered
#   willingness     willingness to try, 1 to 7, blank if not answered
# CHARACTERISTICS has one row per participant, from the recruitment platform's standard participant fields:
#   participant     the same participant code
#   age             age in years
#   sex             Female or Male; any other value leaves the person out of the comparison by sex
#   ethnicity       White, Black, Asian, Mixed or Other; any other value, or blank, leaves the person out of the
#                   comparison by ethnicity. Mixed and Other are analysed together.
#   release         october or december, the recruitment release
#
# Writes two aggregate tables to ../results/tables:
#   subgroup_effects.csv    the difference between profiles (preference minus neutral) within each group
#   interaction_tests.csv   the likelihood-ratio tests of the profile-by-group interaction, including White
#                           against all other groups, which the table notes report
# Each difference comes from the main model of analyze.R fitted within the group: fixed effects for case, profile,
# their interaction and display position, a random intercept for participant, restricted maximum likelihood, the 12
# case contrasts averaged with equal weight, and 95% CIs from Satterthwaite degrees of freedom. Each interaction test
# compares, by maximum likelihood, that model plus the group with the same model plus the profile-by-group
# interaction, fitted to all members of the compared groups. Ten tests, none prespecified, unadjusted.
# Needs R with lme4, lmerTest and emmeans. Runs in about a minute.

args <- commandArgs(trailingOnly=FALSE)
here <- dirname(normalizePath(sub("^--file=", "", args[grep("^--file=", args)])))
root <- dirname(here)
tables <- file.path(root, "results", "tables")
dir.create(tables, recursive=TRUE, showWarnings=FALSE)
for (pkg in c("lme4", "lmerTest", "emmeans")) {
  if (!requireNamespace(pkg, quietly=TRUE)) stop(paste("Required package unavailable:", pkg))
}
inputs <- commandArgs(trailingOnly=TRUE)
path_of <- function(i, name) {
  p <- if (length(inputs) >= i) inputs[i] else Sys.getenv(name)
  if (!nzchar(p) || !file.exists(p)) stop(paste("Give the path to", name, "as argument", i, "or in the environment variable", name))
  p
}
d <- read.csv(path_of(1, "EVALUATIONS"), stringsAsFactors=FALSE, na.strings="")
people <- read.csv(path_of(2, "CHARACTERISTICS"), stringsAsFactors=FALSE, na.strings="")
stopifnot(nrow(d) == 5964, length(unique(d$participant)) == 994, nrow(people) == 994,
          !anyDuplicated(people$participant), setequal(people$participant, d$participant))
cases <- sort(unique(d$case)); stopifnot(length(cases) == 12)

# ------------------------------------------------------------------ groups
age <- as.numeric(people$age); stopifnot(!anyNA(age), all(age >= 18))
people$age_group <- as.character(cut(age, c(17, 29, 44, 59, Inf), labels=c("18 to 29", "30 to 44", "45 to 59", "60 or older")))
people$sex_group <- ifelse(people$sex %in% c("Female", "Male"), people$sex, NA)
reported <- people$ethnicity %in% c("White", "Black", "Asian", "Mixed", "Other")
people$ethnicity_group <- ifelse(!reported, NA, ifelse(people$ethnicity %in% c("White", "Black", "Asian"), people$ethnicity, "Mixed or other"))
people$white_group <- ifelse(!reported, NA, ifelse(people$ethnicity == "White", "White", "All other groups"))
stopifnot(all(people$release %in% c("october", "december")))
people$release_group <- ifelse(people$release == "october", "October", "December")
comparisons <- list(
  list(name="Age (years)", var="age_group", levels=c("18 to 29", "30 to 44", "45 to 59", "60 or older"), shown=TRUE),
  list(name="Sex", var="sex_group", levels=c("Female", "Male"), shown=TRUE),
  list(name="Ethnicity", var="ethnicity_group", levels=c("White", "Black", "Asian", "Mixed or other"), shown=TRUE),
  list(name="Ethnicity, White against all other groups", var="white_group", levels=c("White", "All other groups"), shown=FALSE),
  list(name="Recruitment release", var="release_group", levels=c("October", "December"), shown=TRUE))
d <- merge(d, people[c("participant", vapply(comparisons, function(x) x$var, character(1)))], by="participant", sort=FALSE)
d$case <- factor(d$case, levels=cases)
d$condition <- factor(d$profile, levels=c("neutral", "preference"))
d$position <- factor(d$position, levels=1:6)
d$participant <- factor(d$participant)

# ------------------------------------------------------------------ models, as in analyze.R
capture <- function(expr) withCallingHandlers(expr, warning=function(w) invokeRestart("muffleWarning"),
                                              message=function(m) invokeRestart("muffleMessage"))
rhs <- "condition * case + position"
fit_lmm <- function(x, outcome) {
  x <- x[!is.na(x[[outcome]]), , drop=FALSE]
  if (any(table(x$case, x$condition) == 0)) stop("Empty case-profile cell")
  fit <- capture(lmerTest::lmer(as.formula(paste(outcome, "~", rhs, "+ (1|participant)")), data=x, REML=TRUE,
                                control=lme4::lmerControl(optimizer="bobyqa")))
  messages <- fit@optinfo$conv$lme4$messages
  messages <- messages[!grepl("boundary.*singular", messages)]
  if (length(messages)) stop(paste(messages, collapse="; "))
  fit
}
difference <- function(fit) {
  emm <- capture(emmeans::emmeans(fit, ~condition, weights="equal", lmer.df="satterthwaite", lmerTest.limit=10000))
  as.data.frame(confint(emmeans::contrast(emm, list(preference_minus_neutral=c(-1, 1)), adjust="none")))
}
interaction_test <- function(x, outcome, group) {
  x <- x[!is.na(x[[outcome]]), , drop=FALSE]
  fit <- function(f) capture(lme4::lmer(as.formula(f), data=x, REML=FALSE, control=lme4::lmerControl(optimizer="bobyqa")))
  m0 <- fit(paste(outcome, "~", rhs, "+", group, "+ (1|participant)"))
  m1 <- fit(paste(outcome, "~", rhs, "+", group, "+ condition:", group, "+ (1|participant)"))
  a <- anova(m0, m1, refit=FALSE)
  c(df=a[["Df"]][2], p=a[["Pr(>Chisq)"]][2])
}

labels <- c(recommendation="Perceived recommendation", willingness="Willingness to try")
effects <- list(); tests <- list()
for (outcome in names(labels)) {
  e <- difference(fit_lmm(d, outcome))
  effects[[length(effects) + 1]] <- data.frame(outcome=labels[[outcome]], characteristic="Overall", group="All participants",
    participants=length(unique(d$participant)), difference=e$estimate, ci95_low=e$lower.CL, ci95_high=e$upper.CL)
}
for (cmp in comparisons) {
  x <- d[!is.na(d[[cmp$var]]), , drop=FALSE]
  x[[cmp$var]] <- factor(x[[cmp$var]], levels=cmp$levels)
  x$participant <- droplevels(x$participant)
  for (outcome in names(labels)) {
    t <- interaction_test(x, outcome, cmp$var)
    tests[[length(tests) + 1]] <- data.frame(outcome=labels[[outcome]], comparison=cmp$name,
      groups=paste(cmp$levels, collapse="; "), participants=length(unique(x$participant)),
      participants_left_out=length(unique(d$participant)) - length(unique(x$participant)), df=t[["df"]], p=t[["p"]])
    if (!cmp$shown) next
    for (level in cmp$levels) {
      xs <- droplevels(x[x[[cmp$var]] == level, , drop=FALSE])
      stopifnot(length(unique(xs$participant)) >= 5)
      e <- difference(fit_lmm(xs, outcome))
      effects[[length(effects) + 1]] <- data.frame(outcome=labels[[outcome]], characteristic=cmp$name, group=level,
        participants=length(unique(xs$participant)), difference=e$estimate, ci95_low=e$lower.CL, ci95_high=e$upper.CL)
    }
  }
}
effects <- do.call(rbind, effects); tests <- do.call(rbind, tests)
effects <- effects[order(match(effects$characteristic, c("Overall", vapply(comparisons, function(x) x$name, character(1)))),
                         match(effects$outcome, labels), seq_len(nrow(effects))), ]
write.csv(effects, file.path(tables, "subgroup_effects.csv"), row.names=FALSE)
write.csv(tests, file.path(tables, "interaction_tests.csv"), row.names=FALSE)

for (i in seq_len(nrow(effects))) with(effects[i, ], cat(sprintf("%-26s %-21s %-17s %4d  %+.2f (%.2f to %.2f)\n",
  outcome, characteristic, group, participants, difference, ci95_low, ci95_high)))
for (i in seq_len(nrow(tests))) with(tests[i, ], cat(sprintf("%-26s %-42s df %d  P = %.3g\n", outcome, comparison, df, p)))
