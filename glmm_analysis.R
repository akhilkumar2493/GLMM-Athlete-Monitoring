# =============================================================================
# GLMM: Longitudinal Injury Risk Modelling in Elite Youth Athletes
# =============================================================================
# Research context:
#   Monitoring training load in youth athletes is central to injury prevention.
#   This analysis models weekly injury occurrence across a competitive season,
#   using a Generalised Linear Mixed-Effects Model (GLMM) with a binomial
#   outcome. Key predictors include acute:chronic workload ratio (ACWR),
#   biological maturity offset, and training monotony.
#
#   Random effects account for repeated measures within athletes (random
#   intercept per athlete + random slope for ACWR), capturing individual
#   differences in load tolerance.
#
# Packages: lme4, ggplot2, dplyr, performance
# =============================================================================

library(lme4)
library(dplyr)
library(ggplot2)
library(performance)

set.seed(42)


# -----------------------------------------------------------------------------
# 1. SIMULATE LONGITUDINAL ATHLETE DATA
# -----------------------------------------------------------------------------
# Design: 85 elite youth athletes, 36 weekly observations per athlete
# Predictors:
#   acwr          — Acute:Chronic Workload Ratio (AU)
#   maturity_offset — years from peak height velocity (PHV)
#   monotony      — SD of daily load / mean daily load (inverse variety)
#   session_rpe   — session RPE (1–10 scale)
# Outcome: injury_flag (1 = injury reported that week, 0 = no injury)

n_athletes <- 85
n_weeks    <- 36

athlete_info <- data.frame(
  athlete_id      = 1:n_athletes,
  maturity_offset = rnorm(n_athletes, mean = -0.5, sd = 1.2),
  random_intercept = rnorm(n_athletes, mean = 0, sd = 0.4),
  random_slope     = rnorm(n_athletes, mean = 0, sd = 0.15)
)

weekly_data <- lapply(1:n_athletes, function(i) {

  ai   <- athlete_info[i, ]
  week <- 1:n_weeks

  acwr      <- pmax(0.4, pmin(2.2, 1.0 + 0.3 * sin(week * pi / 12) +
                 rnorm(n_weeks, 0, 0.20)))
  monotony  <- pmax(0.5, pmin(3.0, 1.4 + rnorm(n_weeks, 0, 0.35)))
  session_rpe <- pmax(1, pmin(10, 6.5 + rnorm(n_weeks, 0, 1.2)))

  log_odds <- -3.5 +
              (1.8  * (acwr - 1.3)^2) +
              (0.35 * monotony) +
              (0.20 * session_rpe) +
              (-0.25 * ai$maturity_offset) +
              ai$random_intercept +
              ai$random_slope * acwr

  prob         <- plogis(log_odds)
  injury_flag  <- rbinom(n_weeks, 1, prob)

  data.frame(
    athlete_id      = i,
    week            = week,
    acwr            = round(acwr, 3),
    monotony        = round(monotony, 3),
    session_rpe     = round(session_rpe, 1),
    maturity_offset = round(ai$maturity_offset, 2),
    injury_flag     = injury_flag
  )
})

dat <- bind_rows(weekly_data)

cat(sprintf(
  "Dataset: %d athletes × %d weeks = %d observations\nInjury rate: %.1f%%\n\n",
  n_athletes, n_weeks, nrow(dat),
  100 * mean(dat$injury_flag)
))


# -----------------------------------------------------------------------------
# 2. DESCRIPTIVE STATISTICS
# -----------------------------------------------------------------------------

desc <- dat |>
  summarise(
    across(c(acwr, monotony, session_rpe, maturity_offset),
           list(mean = mean, sd = sd),
           .names = "{.col}_{.fn}")
  )

cat("Predictor descriptives:\n")
print(round(desc, 3))
cat("\n")


# -----------------------------------------------------------------------------
# 3. FIT NULL MODEL (intercept only)
# -----------------------------------------------------------------------------

model_null <- glmer(
  injury_flag ~ 1 + (1 | athlete_id),
  data   = dat,
  family = binomial(link = "logit"),
  control = glmerControl(optimizer = "bobyqa")
)

cat("Null model ICC:\n")
print(icc(model_null))
cat("\n")


# -----------------------------------------------------------------------------
# 4. FIT FULL MODEL
# -----------------------------------------------------------------------------
# Random intercept for athlete (baseline injury propensity)
# Random slope for ACWR (individual load-response tolerance)

model_full <- glmer(
  injury_flag ~ acwr + I(acwr^2) + monotony + session_rpe +
                maturity_offset + (1 + acwr | athlete_id),
  data    = dat,
  family  = binomial(link = "logit"),
  control = glmerControl(optimizer = "bobyqa", optCtrl = list(maxfun = 2e5))
)

cat("Full model summary:\n")
print(summary(model_full))


# -----------------------------------------------------------------------------
# 5. FIXED EFFECTS: ODDS RATIOS WITH 95% CI
# -----------------------------------------------------------------------------

coefs <- fixef(model_full)
ci    <- confint(model_full, method = "Wald", parm = "beta_")

or_table <- data.frame(
  Predictor = names(coefs),
  OR        = round(exp(coefs), 3),
  CI_lower  = round(exp(ci[, 1]), 3),
  CI_upper  = round(exp(ci[, 2]), 3)
)

cat("\nOdds Ratios (95% CI):\n")
print(or_table)


# -----------------------------------------------------------------------------
# 6. MODEL COMPARISON (null vs full)
# -----------------------------------------------------------------------------

cat("\nLikelihood ratio test — null vs full:\n")
print(anova(model_null, model_full))


# -----------------------------------------------------------------------------
# 7. VISUALISATION: ACWR AND INJURY RISK (U-SHAPED RELATIONSHIP)
# -----------------------------------------------------------------------------

acwr_range <- seq(0.5, 2.0, by = 0.05)

pred_df <- data.frame(
  acwr            = acwr_range,
  monotony        = mean(dat$monotony),
  session_rpe     = mean(dat$session_rpe),
  maturity_offset = mean(dat$maturity_offset)
)

pred_df$log_odds <- predict(model_full, newdata = pred_df, re.form = NA)
pred_df$prob     <- plogis(pred_df$log_odds)

acwr_plot <- ggplot(pred_df, aes(x = acwr, y = prob * 100)) +
  geom_ribbon(aes(ymin = plogis(log_odds - 0.5) * 100,
                  ymax = plogis(log_odds + 0.5) * 100),
              alpha = 0.15, fill = "#C0392B") +
  geom_line(colour = "#C0392B", linewidth = 1.2) +
  geom_vline(xintercept = 0.8, linetype = "dashed", colour = "grey50") +
  geom_vline(xintercept = 1.3, linetype = "dashed", colour = "grey50") +
  annotate("text", x = 0.8, y = max(pred_df$prob * 100) * 0.9,
           label = "Low zone", hjust = -0.1, size = 3.2, colour = "grey40") +
  annotate("text", x = 1.3, y = max(pred_df$prob * 100) * 0.9,
           label = "Optimal zone", hjust = -0.1, size = 3.2, colour = "grey40") +
  labs(
    title    = "Predicted Injury Probability by ACWR",
    subtitle = "GLMM population-average prediction (other predictors at mean)",
    x        = "Acute:Chronic Workload Ratio (ACWR)",
    y        = "Predicted Injury Probability (%)",
    caption  = "Note: Simulated data. Shaded band = ±0.5 log-odds uncertainty."
  ) +
  theme_minimal(base_size = 11) +
  theme(
    plot.title    = element_text(face = "bold"),
    panel.grid.minor = element_blank()
  )

print(acwr_plot)
ggsave("acwr_injury_risk.png", acwr_plot, width = 9, height = 6, dpi = 150)
cat("\nACWR plot saved to acwr_injury_risk.png\n")


# -----------------------------------------------------------------------------
# 8. VISUALISATION: RANDOM EFFECTS (ATHLETE-LEVEL VARIATION)
# -----------------------------------------------------------------------------

re_df <- ranef(model_full)$athlete_id |>
  as.data.frame() |>
  tibble::rownames_to_column("athlete_id") |>
  rename(intercept = `(Intercept)`, slope_acwr = acwr) |>
  arrange(intercept) |>
  mutate(rank = row_number())

re_plot <- ggplot(re_df, aes(x = rank, y = intercept)) +
  geom_hline(yintercept = 0, linetype = "dashed", colour = "grey60") +
  geom_point(colour = "#2C5F8A", alpha = 0.7, size = 1.8) +
  labs(
    title    = "Athlete-Level Random Intercepts",
    subtitle = "Each point represents one athlete's baseline injury propensity",
    x        = "Athlete (ranked by intercept)",
    y        = "Random Intercept (log-odds scale)"
  ) +
  theme_minimal(base_size = 11) +
  theme(plot.title = element_text(face = "bold"))

print(re_plot)
ggsave("random_effects.png", re_plot, width = 9, height = 5, dpi = 150)
cat("Random effects plot saved to random_effects.png\n")


# -----------------------------------------------------------------------------
# 9. WEEKLY INJURY INCIDENCE ACROSS THE SEASON
# -----------------------------------------------------------------------------

weekly_rate <- dat |>
  group_by(week) |>
  summarise(injury_rate = mean(injury_flag) * 100, .groups = "drop")

season_plot <- ggplot(weekly_rate, aes(x = week, y = injury_rate)) +
  geom_col(fill = "#E67E22", alpha = 0.8) +
  geom_smooth(method = "loess", se = FALSE, colour = "#C0392B", linewidth = 1) +
  labs(
    title    = "Weekly Injury Incidence Across the Season",
    x        = "Week",
    y        = "Injury Rate (%)",
    caption  = "Smoothed trend via LOESS."
  ) +
  theme_minimal(base_size = 11) +
  theme(plot.title = element_text(face = "bold"))

print(season_plot)
ggsave("season_injury_rate.png", season_plot, width = 10, height = 5, dpi = 150)
cat("Season plot saved to season_injury_rate.png\n")
