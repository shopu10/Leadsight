library(survey)
library(splines)

options(survey.lonely.psu = "fail")

ROOT <- getwd()
OUT <- file.path(ROOT, "docs", "experiments")

dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

# ==========================================
# 1. LOAD VALIDATED DATA
# ==========================================

df <- read.csv(
  file.path(
    ROOT,
    "data/processed/LeadLens_CH_Validated.csv"
  ),
  stringsAsFactors = FALSE
)

required <- c(
  "Elevated_Lead",
  "C_Lead",
  "windex5",
  "HH6",
  "HH7A",
  "PSU",
  "stratum",
  "chblweight"
)

missing <- setdiff(required, names(df))

if (length(missing) > 0) {
  stop("Missing required variables: ",
       paste(missing, collapse = ", "))
}

df$Elevated_Lead <- as.numeric(df$Elevated_Lead)
df$C_Lead <- as.numeric(df$C_Lead)
df$chblweight <- as.numeric(df$chblweight)

if (anyNA(df[, required])) {
  stop("Missing values detected in core analytical variables.")
}

# Local wealth quintiles are only applicable to their respective areas.
if (!all(c("windex5u", "windex5r") %in% names(df))) {
  stop("Local wealth quintile variables are missing.")
}

if (anyNA(df$windex5u[df$HH6 == 1])) {
  stop("Unexpected missing urban wealth quintiles.")
}

if (anyNA(df$windex5r[df$HH6 == 2])) {
  stop("Unexpected missing rural wealth quintiles.")
}

if (any(df$chblweight <= 0)) {
  stop("Invalid survey weights.")
}

# ==========================================
# 2. FEATURE PREPARATION
# ==========================================

wealth_labels <- c(
  "Poorest",
  "Second",
  "Middle",
  "Fourth",
  "Richest"
)

df$wealth_factor <- factor(
  df$windex5,
  levels = 1:5,
  labels = wealth_labels
)

df$wealth_rank <- as.numeric(df$windex5)

df$area_type <- factor(
  ifelse(df$HH6 == 1, "Urban", "Rural"),
  levels = c("Rural", "Urban")
)

df$district_factor <- factor(df$HH7A)

df$urban_wealth_factor <- factor(
  df$windex5u,
  levels = 1:5,
  labels = wealth_labels
)

df$rural_wealth_factor <- factor(
  df$windex5r,
  levels = 1:5,
  labels = wealth_labels
)

# Automatically identify adjustment variables.
age_candidates <- c("CAGE", "child_age_months")
sex_candidates <- c("HL4", "child_sex")

age_var <- age_candidates[
  age_candidates %in% names(df)
][1]

sex_var <- sex_candidates[
  sex_candidates %in% names(df)
][1]

adjusters <- c(
  "district_factor",
  "area_type"
)

if (!is.na(age_var)) {
  df$age_adjust <- as.numeric(df[[age_var]])
  adjusters <- c(adjusters, "age_adjust")
}

if (!is.na(sex_var)) {
  df$sex_adjust <- factor(df[[sex_var]])
  adjusters <- c(adjusters, "sex_adjust")
}

cat("Age adjustment:", age_var, "\n")
cat("Sex adjustment:", sex_var, "\n")

# ==========================================
# 3. VERIFY THE SAMPLING DESIGN
# ==========================================

design <- svydesign(
  ids = ~PSU,
  strata = ~stratum,
  weights = ~chblweight,
  data = df,
  nest = TRUE
)

cat("\nSurvey design:\n")
cat("Children:", nrow(df), "\n")
cat("PSUs:", length(unique(df$PSU)), "\n")
cat("Strata:", length(unique(df$stratum)), "\n")
cat("Geographic units:", length(unique(df$HH7A)), "\n")

# ==========================================
# 4. PREVALENCE ESTIMATION
# ==========================================

estimate_prevalence <- function(
  d,
  group_name,
  group_value,
  population_weight
) {

  n <- nrow(d$variables)

  if (n < 2) return(NULL)

  estimate <- svymean(
    ~Elevated_Lead,
    d
  )

  ci <- confint(estimate)

  weighted_prevalence <- as.numeric(
    coef(estimate)[1]
  )

  data.frame(
    Group = group_name,
    Category = group_value,
    N = n,
    Positive_N = sum(d$variables$Elevated_Lead == 1),
    Unweighted_Prevalence_Pct =
      100 * mean(d$variables$Elevated_Lead),
    Weighted_Prevalence_Pct =
      100 * weighted_prevalence,
    CI_Lower = 100 * ci[1, 1],
    CI_Upper = 100 * ci[1, 2],
    Weighted_Population_Share_Pct =
      100 * sum(weights(d)) / population_weight
  )
}

total_weight <- sum(weights(design))

# National quintile prevalence
national_rows <- list()

for (q in 1:5) {

  d <- subset(design, windex5 == q)

  national_rows[[q]] <- estimate_prevalence(
    d,
    "National",
    wealth_labels[q],
    total_weight
  )
}

national <- do.call(rbind, national_rows)

# Urban/rural prevalence using comparable national quintiles
area_rows <- list()
counter <- 1

for (area in c("Urban", "Rural")) {

  area_design <- subset(
    design,
    area_type == area
  )

  area_weight <- sum(weights(area_design))

  for (q in 1:5) {

    d <- subset(
      area_design,
      windex5 == q
    )

    area_rows[[counter]] <- estimate_prevalence(
      d,
      area,
      wealth_labels[q],
      area_weight
    )

    counter <- counter + 1
  }
}

area_results <- do.call(rbind, area_rows)

write.csv(
  national,
  file.path(OUT, "wealth_national_prevalence.csv"),
  row.names = FALSE
)

write.csv(
  area_results,
  file.path(OUT, "wealth_urban_rural_prevalence.csv"),
  row.names = FALSE
)

# ==========================================
# 5. AREA-SPECIFIC WEALTH QUINTILES
# ==========================================

local_rows <- list()
counter <- 1

for (area in c("Urban", "Rural")) {

  variable <- if (area == "Urban") {
    "windex5u"
  } else {
    "windex5r"
  }

  area_design <- subset(
    design,
    area_type == area
  )

  area_weight <- sum(weights(area_design))

  for (q in 1:5) {

    d <- subset(
      area_design,
      get(variable) == q
    )

    local_rows[[counter]] <- estimate_prevalence(
      d,
      paste0(area, "_Local_Quintile"),
      wealth_labels[q],
      area_weight
    )

    counter <- counter + 1
  }
}

local_results <- do.call(rbind, local_rows)

write.csv(
  local_results,
  file.path(OUT, "wealth_local_quintile_sensitivity.csv"),
  row.names = FALSE
)

# ==========================================
# 6. REGRESSION HELPER
# ==========================================

extract_wealth_model <- function(
  fit,
  model_name
) {

  b <- coef(fit)
  ci <- confint(fit)

  terms <- grep(
    "^wealth_factor",
    names(b),
    value = TRUE
  )

  rows <- list()

  for (term in terms) {

    if (is.na(b[term])) next

    rows[[length(rows) + 1]] <- data.frame(
      Model = model_name,
      Contrast = term,
      OR = exp(b[term]),
      CI_Lower = exp(ci[term, 1]),
      CI_Upper = exp(ci[term, 2]),
      P_Value = coef(summary(fit))[term, "Pr(>|t|)"],
      N = nobs(fit)
    )
  }

  do.call(rbind, rows)
}

regression_rows <- list()

# Model 1: unadjusted national wealth gradient
fit_crude <- svyglm(
  Elevated_Lead ~ wealth_factor,
  design = design,
  family = quasibinomial()
)

regression_rows[[1]] <- extract_wealth_model(
  fit_crude,
  "Unadjusted"
)

# Model 2: adjusted for geography and available demographic variables
adjusted_formula <- as.formula(
  paste(
    "Elevated_Lead ~ wealth_factor +",
    paste(adjusters, collapse = " + ")
  )
)

fit_adjusted <- svyglm(
  adjusted_formula,
  design = design,
  family = quasibinomial()
)

regression_rows[[2]] <- extract_wealth_model(
  fit_adjusted,
  "District_Adjusted"
)

# Model 3: ordinal wealth trend
trend_formula <- as.formula(
  paste(
    "Elevated_Lead ~ wealth_rank +",
    paste(adjusters, collapse = " + ")
  )
)

fit_trend <- svyglm(
  trend_formula,
  design = design,
  family = quasibinomial()
)

trend_coef <- coef(summary(fit_trend))["wealth_rank", ]

trend_result <- data.frame(
  Model = "Adjusted_Ordinal_Trend",
  OR_Per_Quintile = exp(trend_coef["Estimate"]),
  CI_Lower = exp(
    trend_coef["Estimate"] -
      qt(0.975, df.residual(fit_trend)) *
      trend_coef["Std. Error"]
  ),
  CI_Upper = exp(
    trend_coef["Estimate"] +
      qt(0.975, df.residual(fit_trend)) *
      trend_coef["Std. Error"]
  ),
  P_Value = trend_coef["Pr(>|t|)"],
  N = nobs(fit_trend)
)

regression_results <- do.call(
  rbind,
  regression_rows
)

write.csv(
  regression_results,
  file.path(OUT, "wealth_regression_results.csv"),
  row.names = FALSE
)

write.csv(
  trend_result,
  file.path(OUT, "wealth_trend_results.csv"),
  row.names = FALSE
)

# ==========================================
# 7. FORMAL WEALTH x AREA INTERACTION
# ==========================================

common_table <- table(
  df$district_factor,
  df$area_type
)

common_districts <- rownames(common_table)[
  rowSums(common_table > 0) == 2
]

design64 <- subset(
  design,
  district_factor %in% common_districts
)

interaction_formula <- as.formula(
  paste(
    "Elevated_Lead ~ wealth_factor * area_type +",
    paste(adjusters, collapse = " + ")
  )
)

fit_interaction64 <- svyglm(
  interaction_formula,
  design = design64,
  family = quasibinomial()
)

fit_interaction67 <- svyglm(
  interaction_formula,
  design = design,
  family = quasibinomial()
)

test64 <- regTermTest(
  fit_interaction64,
  ~wealth_factor:area_type
)

test67 <- regTermTest(
  fit_interaction67,
  ~wealth_factor:area_type
)

interaction_results <- data.frame(
  Population = c(
    "Matched_64_Districts",
    "All_67_Geographic_Units"
  ),
  N = c(
    nobs(fit_interaction64),
    nobs(fit_interaction67)
  ),
  Interaction_F = c(
    test64$Ftest,
    test67$Ftest
  ),
  Numerator_DF = c(
    test64$df,
    test67$df
  ),
  Denominator_DF = c(
    test64$ddf,
    test67$ddf
  ),
  Interaction_P = c(
    test64$p,
    test67$p
  )
)

write.csv(
  interaction_results,
  file.path(OUT, "wealth_interaction_results.csv"),
  row.names = FALSE
)

# ==========================================
# 8. CONTINUOUS BLL SENSITIVITY
# ==========================================

# log1p transformation handles positive and zero values.
df$log_BLL <- log1p(df$C_Lead)

design_continuous <- update(
  design,
  log_BLL = log1p(C_Lead)
)

continuous_formula <- as.formula(
  paste(
    "log_BLL ~ wealth_factor +",
    paste(adjusters, collapse = " + ")
  )
)

fit_continuous <- svyglm(
  continuous_formula,
  design = design_continuous,
  family = gaussian()
)

continuous_coef <- coef(summary(fit_continuous))

continuous_result <- data.frame(
  Term = rownames(continuous_coef),
  Estimate = continuous_coef[, 1],
  SE = continuous_coef[, 2],
  P_Value = continuous_coef[, 4],
  N = nobs(fit_continuous)
)

write.csv(
  continuous_result,
  file.path(OUT, "wealth_continuous_bll_sensitivity.csv"),
  row.names = FALSE
)

# ==========================================

# ==========================================
# 8B. WEALTH EFFECTS WITHIN URBAN/RURAL AREAS
# ==========================================

calculate_wealth_area_effects <- function(fit, model_label) {

  beta <- coef(fit)
  V <- vcov(fit)
  design_df <- fit$df.residual

  wealth_groups <- c("Second", "Middle", "Fourth", "Richest")

  calculate_contrast <- function(weights, group, area, effect_type) {

    L <- setNames(rep(0, length(beta)), names(beta))

    for (term in names(weights)) {
      if (!term %in% names(beta)) {
        stop(paste("Missing model coefficient:", term))
      }
      L[term] <- weights[[term]]
    }

    estimate <- as.numeric(sum(L * beta))
    variance <- as.numeric(t(L) %*% V %*% L)
    se <- sqrt(variance)

    critical <- qt(0.975, df = design_df)
    statistic <- estimate / se
    p_value <- 2 * pt(-abs(statistic), df = design_df)

    data.frame(
      Model = model_label,
      Area = area,
      Wealth_Contrast = group,
      Effect_Type = effect_type,
      OR = exp(estimate),
      CI_Lower = exp(estimate - critical * se),
      CI_Upper = exp(estimate + critical * se),
      P_Value = p_value
    )
  }

  results <- list()

  for (q in wealth_groups) {

    main_term <- paste0("wealth_factor", q)
    interaction_term <- paste0(
      "wealth_factor", q, ":area_typeUrban"
    )

    # Wealth effect in rural areas.
    results[[length(results) + 1]] <-
      calculate_contrast(
        setNames(1, main_term),
        paste(q, "vs Poorest"),
        "Rural",
        "Within-area wealth OR"
      )

    # Wealth effect in urban areas.
    results[[length(results) + 1]] <-
      calculate_contrast(
        c(setNames(1, main_term),
          setNames(1, interaction_term)),
        paste(q, "vs Poorest"),
        "Urban",
        "Within-area wealth OR"
      )

    # Difference between urban and rural wealth associations.
    results[[length(results) + 1]] <-
      calculate_contrast(
        setNames(1, interaction_term),
        paste(q, "vs Poorest"),
        "Urban relative to Rural",
        "Ratio of wealth ORs"
      )
  }

  do.call(rbind, results)
}

wealth_area_effects <- rbind(
  calculate_wealth_area_effects(
    fit_interaction64,
    "Matched 64 districts"
  ),
  calculate_wealth_area_effects(
    fit_interaction67,
    "All 67 geographic units"
  )
)

write.csv(
  wealth_area_effects,
  file.path(OUT, "wealth_area_simple_effects.csv"),
  row.names = FALSE
)

cat("\\n==========================================\\n")
cat("WEALTH EFFECTS WITHIN URBAN/RURAL AREAS\\n")
cat("==========================================\\n")

print(wealth_area_effects, row.names = FALSE)

# 9. SAVE MODEL SUMMARIES
# ==========================================

capture.output(
  summary(fit_crude),
  summary(fit_adjusted),
  summary(fit_trend),
  summary(fit_interaction64),
  summary(fit_interaction67),
  file = file.path(OUT, "wealth_model_diagnostics.txt")
)

# ==========================================
# 10. CONSOLE RESULTS
# ==========================================

cat("\n==========================================\n")
cat("NATIONAL WEALTH PREVALENCE\n")
cat("==========================================\n")

print(national, row.names = FALSE)

cat("\n==========================================\n")
cat("URBAN/RURAL WEALTH GRADIENT\n")
cat("==========================================\n")

print(area_results, row.names = FALSE)

cat("\n==========================================\n")
cat("DISTRICT-ADJUSTED WEALTH ODDS RATIOS\n")
cat("==========================================\n")

print(regression_results, row.names = FALSE)

cat("\n==========================================\n")
cat("ADJUSTED WEALTH TREND\n")
cat("==========================================\n")

print(trend_result, row.names = FALSE)

cat("\n==========================================\n")
cat("WEALTH x AREA INTERACTION\n")
cat("==========================================\n")

print(interaction_results, row.names = FALSE)

cat("\n==========================================\n")
cat("CONTINUOUS BLL SENSITIVITY\n")
cat("==========================================\n")

print(continuous_result, row.names = FALSE)

cat("\nWEALTH ANALYSIS COMPLETE\n")
cat("Outputs saved to:", OUT, "\n")
