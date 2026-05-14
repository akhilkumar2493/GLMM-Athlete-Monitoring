# GLMM: Longitudinal Injury Risk Modelling in Elite Youth Athletes

A Generalised Linear Mixed-Effects Model (GLMM) for weekly injury risk across a competitive season, using training load metrics as predictors in a longitudinal youth athlete dataset.

## Background

Training load monitoring is central to injury prevention in elite youth sport. This analysis models binary injury occurrence (week-level) across 36 weeks for 85 athletes, using a binomial GLMM with a logit link.

The acute:chronic workload ratio (ACWR) is modelled with a quadratic term to capture its known U-shaped relationship with injury risk. Random effects account for individual differences in baseline injury propensity and load-response tolerance.

> **Note:** Data are simulated to reflect realistic parameter distributions from published sports science literature. The modelling approach mirrors that applied in real longitudinal athlete datasets; actual athlete data are confidential.

## Model Structure

```r
glmer(
  injury_flag ~ acwr + I(acwr^2) + monotony + session_rpe +
                maturity_offset + (1 + acwr | athlete_id),
  data = dat, family = binomial(link = "logit"),
  control = glmerControl(optimizer = "bobyqa")
)
```

| Component | Description |
|---|---|
| `acwr + I(acwr^2)` | Quadratic ACWR — captures U-shaped injury risk |
| `monotony` | Training variety (SD/mean daily load) |
| `session_rpe` | Perceived exertion (1–10) |
| `maturity_offset` | Years from peak height velocity (PHV) |
| `(1 + acwr \| athlete_id)` | Random intercept + random ACWR slope per athlete |

## Contents

```
glmm-athlete-monitoring/
├── glmm_analysis.R         # Full analysis script
├── acwr_injury_risk.png    # Predicted injury probability by ACWR
├── random_effects.png      # Athlete-level random intercepts
└── season_injury_rate.png  # Weekly injury incidence across the season
```

## Analysis Steps

1. Simulate longitudinal dataset: 85 athletes × 36 weeks = 3,060 observations
2. Descriptive statistics across all predictors
3. Fit null model (intercept only) — compute ICC
4. Fit full model with fixed and random effects
5. Extract odds ratios with 95% Wald CIs
6. Likelihood ratio test: null vs. full model
7. Visualise ACWR–injury risk curve (population-average prediction)
8. Plot athlete-level random intercepts (baseline propensity distribution)
9. Plot weekly injury incidence across the season (LOESS trend)

## Packages

```r
library(lme4)         # glmer()
library(dplyr)
library(ggplot2)
library(performance)  # icc()
```

Install via:
```r
install.packages(c("lme4", "dplyr", "ggplot2", "performance"))
```

## Key Outputs

- Fixed-effect odds ratios with 95% CI for all predictors
- ICC from null model (proportion of variance attributable to between-athlete differences)
- LRT comparing null vs. full model
- Three publication-quality plots saved as PNG

## Related Publication

Oliver JL, Ramachandran AK et al. Effects of Strength, Plyometric and Combined Training in High-Level Male Youth Soccer Players. *Sports Medicine.* 2024; 54(3):623–643.
