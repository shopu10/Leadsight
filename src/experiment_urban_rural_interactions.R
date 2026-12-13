library(survey)

options(survey.lonely.psu = "fail")

ROOT <- getwd()
OUT <- file.path(ROOT, "docs", "experiments")

dir.create(OUT, recursive = TRUE, showWarnings = FALSE)

# ==========================================
# 1. LOAD DATA
# ==========================================

df <- read.csv(
  file.path(
    ROOT,
    "data/processed/LeadSight_Modeling_Dataset.csv"
  ),
  colClasses = c(
    district_code = "character"
  ),
  stringsAsFactors = FALSE
)

df$Elevated_Lead <- as.numeric(df$Elevated_Lead)
df$chblweight <- as.numeric(df$chblweight)

df$area_type <- factor(
  df$area_type,
  levels = c("Rural", "Urban")
)

df$district_code <- factor(df$district_code)
df$child_sex <- factor(df$child_sex)

# ==========================================
# 2. FEATURE CODING
# ==========================================

if (!all(na.omit(df$nearby_battery_any) %in% c(0, 1))) {
  stop("Unexpected nearby_battery_any coding.")
}

df$battery_factor <- factor(
  ifelse(df$nearby_battery_any == 1, "Yes", "No"),
  levels = c("No", "Yes")
)

df$ewaste_factor <- factor(
  df$nearby_ewaste,
  levels = c("No", "Yes", "Not_Sure")
)

df$paint_factor <- factor(
  df$interior_paint,
  levels = c("Good_Paint", "No_Paint", "Peeling_Paint")
)

df$wall_factor <- factor(
  df$wall_group,
  levels = c(
    "Cement_Concrete",
    "Tin",
    "Bricks",
    "Natural_Mud_Bamboo",
    "Other_Wood"
  )
)

df$education_factor <- factor(
  df$mother_education_ord
)

df$water_factor <- factor(
  df$water_source_group,
  levels = c(
    "Tubewell_Shallow",
    "Tubewell_Deep",
    "Piped_Dwelling_Yard",
    "Piped_Shared_Public",
    "Other_Water_Source"
  )
)

# ==========================================
# 3. VERIFY SAMPLING STRUCTURE
# ==========================================

strata_area <- tapply(
  as.character(df$area_type),
  df$stratum,
  function(x) length(unique(x))
)

strata_district <- tapply(
  as.character(df$district_code),
  df$stratum,
  function(x) length(unique(x))
)

psu_strata <- tapply(
  df$stratum,
  df$PSU,
  function(x) length(unique(x))
)

if (any(strata_area != 1)) {
  stop("Some strata contain multiple residence types.")
}

if (any(strata_district != 1)) {
  stop("Some strata contain multiple geographic units.")
}

if (any(psu_strata != 1)) {
  stop("Some PSUs appear in multiple strata.")
}

cat("\nSAMPLING DESIGN VERIFIED\n")
cat("Strata:", length(unique(df$stratum)), "\n")
cat("PSUs:", length(unique(df$PSU)), "\n")

# ==========================================
# 4. DEFINE EXPOSURES
# ==========================================

exposures <- c(
  "battery_factor",
  "ewaste_factor",
  "paint_factor",
  "wall_factor",
  "education_factor",
  "water_factor"
)

# ==========================================
# 5. STATISTICAL HELPER
# ==========================================

linear_result <- function(L, fit) {

  b <- coef(fit)
  V <- vcov(fit)

  estimate <- sum(L * b)

  variance <- as.numeric(
    t(L) %*% V %*% L
  )

  se <- sqrt(max(variance, 0))

  dfree <- df.residual(fit)

  if (!is.finite(dfree) || dfree <= 0) {
    dfree <- Inf
  }

  critical <- if (is.finite(dfree)) {
    qt(0.975, dfree)
  } else {
    qnorm(0.975)
  }

  p <- if (se > 0) {
    2 * pt(
      -abs(estimate / se),
      df = dfree
    )
  } else {
    NA_real_
  }

  list(
    estimate = estimate,
    se = se,
    lower = estimate - critical * se,
    upper = estimate + critical * se,
    p = p
  )
}

# ==========================================
# 6. MODEL AND INTERACTION EXTRACTION
# ==========================================

analyze_exposure <- function(dat, population, exposure) {

  cat("\n-------------------------------------\n")
  cat(population, "|", exposure, "\n")

  # Adjust for age, sex, district and maternal
  # education, except when education is itself
  # the exposure being tested.

  covariates <- c(
    "splines::ns(child_age_months, df=3)",
    "child_sex",
    "district_code"
  )

  if (exposure != "education_factor") {
    covariates <- c(
      covariates,
      "education_factor"
    )
  }

  formula_text <- paste(
    "Elevated_Lead ~",
    paste0(exposure, " * area_type +"),
    paste(covariates, collapse = " + ")
  )

  model_formula <- as.formula(formula_text)

  # Complete survey design
  design <- svydesign(
    ids = ~PSU,
    strata = ~stratum,
    weights = ~chblweight,
    data = dat,
    nest = TRUE
  )

  # Survey-weighted logistic regression
  fit <- svyglm(
    model_formula,
    design = design,
    family = quasibinomial(link = "logit")
  )

  cat("Formula:", formula_text, "\n")
  cat("Observations:", nobs(fit), "\n")

  # Joint test of all exposure x residence terms
  interaction_formula <- as.formula(
    paste0("~", exposure, ":area_type")
  )

  interaction_test <- regTermTest(
    fit,
    interaction_formula
  )

  interaction_result <- data.frame(
    Population = population,
    Feature = exposure,
    N = nobs(fit),
    PSUs = length(unique(dat$PSU)),
    Strata = length(unique(dat$stratum)),
    F_statistic = as.numeric(interaction_test$Ftest),
    Numerator_df = as.numeric(interaction_test$df),
    Denominator_df = as.numeric(interaction_test$ddf),
    Interaction_p = as.numeric(interaction_test$p)
  )

  # Extract coefficients
  b <- coef(fit)

  mm <- model.matrix(fit)
  assignment <- attr(mm, "assign")
  term_labels <- attr(terms(fit), "term.labels")

  main_index <- match(
    exposure,
    term_labels
  )

  interaction_index <- match(
    paste0(exposure, ":area_type"),
    term_labels
  )

  if (is.na(main_index) || is.na(interaction_index)) {
    stop("Could not identify exposure interaction terms.")
  }

  main_names <- colnames(mm)[assignment == main_index]
  interaction_names <- colnames(mm)[assignment == interaction_index]

  reference <- levels(dat[[exposure]])[1]

  effects <- list()

  for (main_name in main_names) {

    interaction_name <- paste0(
      main_name,
      ":area_typeUrban"
    )

    if (
      !main_name %in% names(b) ||
      !interaction_name %in% names(b)
    ) {
      cat("Skipping unstable coefficient:", main_name, "\n")
      next
    }

    if (
      is.na(b[main_name]) ||
      is.na(b[interaction_name])
    ) {
      next
    }

    # Rural exposure OR
    L_rural <- setNames(
      rep(0, length(b)),
      names(b)
    )

    L_rural[main_name] <- 1

    rural <- linear_result(L_rural, fit)

    # Urban exposure OR
    L_urban <- L_rural
    L_urban[interaction_name] <- 1

    urban <- linear_result(L_urban, fit)

    # Ratio of urban OR to rural OR
    L_ratio <- setNames(
      rep(0, length(b)),
      names(b)
    )

    L_ratio[interaction_name] <- 1

    ratio <- linear_result(L_ratio, fit)

    category <- sub(
      paste0("^", exposure),
      "",
      main_name
    )

    effects[[length(effects) + 1]] <- data.frame(
      Population = population,
      Feature = exposure,
      Contrast = paste0(category, " vs ", reference),

      Rural_OR = exp(rural$estimate),
      Rural_CI_Lower = exp(rural$lower),
      Rural_CI_Upper = exp(rural$upper),

      Urban_OR = exp(urban$estimate),
      Urban_CI_Lower = exp(urban$lower),
      Urban_CI_Upper = exp(urban$upper),

      Urban_Rural_OR_Ratio = exp(ratio$estimate),
      Ratio_CI_Lower = exp(ratio$lower),
      Ratio_CI_Upper = exp(ratio$upper),

      Individual_Interaction_p = ratio$p
    )
  }

  cat("Global interaction p-value:",
      interaction_result$Interaction_p, "\n")

  cat("Global F statistic:",
      interaction_result$F_statistic, "\n")

  list(
    interaction = interaction_result,
    effects = if (length(effects)) {
      do.call(rbind, effects)
    } else {
      data.frame()
    }
  )
}

# ==========================================
# 7. PRIMARY AND SENSITIVITY POPULATIONS
# ==========================================

area_table <- table(
  df$district_code,
  df$area_type
)

common_districts <- rownames(area_table)[
  rowSums(area_table > 0) == 2
]

cat("\nDistricts with both urban and rural data:",
    length(common_districts), "\n")

if (length(common_districts) != 64) {
  warning("Expected 64 common districts; verify geographic coverage.")
}

df_common <- droplevels(
  df[df$district_code %in% common_districts, ]
)

populations <- list(
  Matched_64_Districts = df_common,
  All_67_Geographic_Units = df
)

# ==========================================
# 8. RUN ALL INTERACTION MODELS
# ==========================================

interaction_results <- list()
effect_results <- list()

for (population in names(populations)) {

  dat <- populations[[population]]

  cat("\n=====================================\n")
  cat("POPULATION:", population, "\n")
  cat("N:", nrow(dat), "\n")
  cat("=====================================\n")

  for (exposure in exposures) {

    result <- tryCatch(
      analyze_exposure(
        dat,
        population,
        exposure
      ),
      error = function(e) {
        cat("ERROR:", conditionMessage(e), "\n")
        NULL
      }
    )

    if (!is.null(result)) {

      interaction_results[[length(interaction_results)+1]] <-
        result$interaction

      if (nrow(result$effects) > 0) {
        effect_results[[length(effect_results)+1]] <-
          result$effects
      }
    }
  }
}

# ==========================================
# 9. MULTIPLE TESTING CORRECTION
# ==========================================

tests <- do.call(rbind, interaction_results)

tests$Interaction_p_BH <- NA_real_

for (population in unique(tests$Population)) {

  idx <- tests$Population == population

  tests$Interaction_p_BH[idx] <- p.adjust(
    tests$Interaction_p[idx],
    method = "BH"
  )
}

effects <- do.call(rbind, effect_results)

# Attach global interaction results
effects <- merge(
  effects,
  tests[, c(
    "Population",
    "Feature",
    "Interaction_p",
    "Interaction_p_BH"
  )],
  by = c("Population", "Feature"),
  all.x = TRUE
)

# ==========================================
# 10. SAVE OUTPUTS
# ==========================================

write.csv(
  tests,
  file.path(OUT, "urban_rural_interaction_tests.csv"),
  row.names = FALSE
)

write.csv(
  effects,
  file.path(OUT, "urban_rural_interaction_effects.csv"),
  row.names = FALSE
)

cat("\n=====================================\n")
cat("INTERACTION TEST RESULTS\n")
cat("=====================================\n")

print(tests, row.names = FALSE)

cat("\n=====================================\n")
cat("AREA-SPECIFIC ODDS RATIOS\n")
cat("=====================================\n")

print(effects, row.names = FALSE)

cat("\nSaved interaction tests and odds ratios.")
cat("\nAnalysis complete.\n")
