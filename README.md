# Corporate Bankruptcy Prediction

## Empirical Model Comparison Using Compustat North America (2000–2025)

This repository contains a fully reproducible empirical finance pipeline for evaluating
corporate bankruptcy prediction models using firm-level financial statement data from
**Compustat North America**.

The project compares **classical accounting-based distress scores** with **trained
statistical and machine-learning benchmark models** under a unified out-of-sample
evaluation framework. All data processing, model scoring, evaluation, figure generation,
and report construction are implemented through a deterministic Python pipeline using
**Pixi** and **pytask**.

______________________________________________________________________

# Project Overview

Corporate bankruptcy prediction is a central problem in empirical corporate finance,
credit risk analysis, and financial regulation. A large literature has proposed models
for identifying firms at risk of bankruptcy or liquidation, including the influential
contributions of:

- **Altman (1968)**
- **Ohlson (1980)**
- **Zmijewski (1984)**

This project revisits these classical models in a modern panel of **U.S. industrial
firms** using **Compustat North America** data for the period **2000–2025**. The
analysis compares three canonical distress scores with trained benchmark models using a
common target definition, a common evaluation framework, and a reproducible
computational pipeline.

______________________________________________________________________

# Quick Start

To reproduce the analysis from a **fresh repository clone**, run the following commands:

```bash
git clone https://github.com/iame-uni-bonn/final-project-Momen-Ismail.git
cd final-project-Momen-Ismail
pixi run prek install
pixi run pytask
```

This command sequence installs the project environment and executes the full pipeline.

All outputs are generated automatically and written to the build directory:

______________________________________________________________________

# How to Read This Repository

The project is organized as a staged empirical pipeline.

- **`src/bankruptcy_prediction/config.py`** Defines shared paths, constants, evaluation
  settings, feature sets, and the canonical build-directory layout.

- **`src/bankruptcy_prediction/data_management/`** Contains tasks and helper functions
  for raw-data extraction, validation, cleaning, ratio construction, and failure-label
  creation.

- **`src/bankruptcy_prediction/models/`** Contains model-specific helper functions and
  scoring tasks for Altman, Ohlson, Zmijewski, logit, probit, and neural network models.

- **`src/bankruptcy_prediction/evaluation/`** Computes overall, yearly, and
  crisis-period performance metrics.

- **`src/bankruptcy_prediction/figures/`** Generates the comparison plots used in the
  final report.

- **`src/bankruptcy_prediction/final/`** Builds report tables, Markdown summaries, and
  final paper outputs.

- **`tests/`** Contains automated unit tests for core logic.

The repository is intentionally structured to separate:

- **pure logic** in reusable source modules,
- **pipeline orchestration** in `task_*.py` files, and
- **generated artifacts** in `bld/`.

______________________________________________________________________

### Directory Roles

| Directory    | Purpose                                                                                |
| ------------ | -------------------------------------------------------------------------------------- |
| `src/`       | Source code implementing the pipeline logic                                            |
| `tests/`     | Unit tests for core functions and validation checks                                    |
| `documents/` | LaTeX source for the final research report                                             |
| `bld/`       | Generated artifacts produced by the pipeline (data, models, metrics, figures, reports) |

All pipeline outputs are written to the **`bld/` directory**, which is excluded from
version control to keep the repository lightweight and fully reproducible.

______________________________________________________________________

# Research Question

The project addresses the following empirical question:

> **How accurately do established bankruptcy prediction models identify financially
> distressed firms, and how does their predictive accuracy change over time and during
> major economic crises such as the Global Financial Crisis and the COVID-19 crisis?**

More specifically, the analysis studies:

1. Which model provides the strongest out-of-sample ranking performance.
1. How stable model performance is over time.
1. Whether predictive performance changes during major crisis periods.

Because bankruptcy events are extremely rare in large firm-year panels, the study
emphasizes **ranking-based evaluation** rather than simple classification accuracy.

______________________________________________________________________

# Data Requirement

This project uses firm-level accounting and market data from the **Compustat North
America Fundamentals Annual database (`funda`)** together with deletion information used
to identify bankruptcy and liquidation events.

The dataset includes:

- **Fundamentals Annual (`funda`)**
- deletion information (`dlrsn`, `dldte`) used to identify bankruptcy and liquidation
  events

______________________________________________________________________

## Raw Data Availability

The Compustat extract used in this project is stored in the repository as a compressed
archive located in:

```
src/bankruptcy_prediction/data/raw/
```

The repository is **private** and access is restricted to authorized users with
institutional access to Compustat. The dataset is included only to facilitate
reproducibility of the analysis and grading of the project.

The raw data are stored as a compressed archive to keep the repository size small. The
pipeline automatically extracts and processes the dataset during execution.

## Sample Restrictions

| Criterion        | Restriction       |
| ---------------- | ----------------- |
| Statement format | `indfmt = INDL`   |
| Data format      | `datafmt = STD`   |
| Consolidation    | `consol = C`      |
| Currency         | `curcd = USD`     |
| Firm status      | `costat ∈ {A, I}` |
| Industry filter  | `sic < 6000`      |
| Fiscal years     | `2000–2025`       |

Financial firms are excluded to maintain comparability with the classical distress
models.

______________________________________________________________________

## Sample Size

| Stage                         | Observations |
| ----------------------------- | ------------ |
| Raw Compustat extract         | 249,244      |
| Final cleaned firm-year panel | 114,621      |
| Unique firms                  | 11,725       |

The resulting dataset is an **unbalanced firm-year panel**.

______________________________________________________________________

# Bankruptcy Definition

The binary target variable is defined at the **firm-year level**.

A firm-year observation `(i,t)` is labeled as a failure event if:

- `dlrsn ∈ {02, 03}` (bankruptcy or liquidation),
- the deletion date `dldte` occurs **after** the fiscal reporting date `datadate`, and
- the deletion occurs **within 365 days** after the fiscal reporting date.

This definition ensures that the prediction task is **forward-looking** and avoids
**look-ahead bias**.

______________________________________________________________________

## Observed Failures

| Metric               | Value   |
| -------------------- | ------- |
| Failure observations | 92      |
| Total firm-years     | 114,621 |
| Failure rate         | 0.0803% |

Because failure events are extremely rare, the project focuses on **ranking-based
performance measures** rather than standard classification accuracy.

______________________________________________________________________

# Models

The project compares **three classical distress scores** with **three trained benchmark
models** under a common feature space and a common evaluation design.

## Classical Accounting-Based Models

| Model           | Reference        |
| --------------- | ---------------- |
| Altman Z-score  | Altman (1968)    |
| Ohlson O-score  | Ohlson (1980)    |
| Zmijewski score | Zmijewski (1984) |

These models combine financial ratios related to **profitability**, **leverage**,
**liquidity**, **retained earnings**, and **firm size**.

______________________________________________________________________

## Trained Benchmark Models

| Model          | Description                                  |
| -------------- | -------------------------------------------- |
| Logit          | Logistic regression trained on Altman ratios |
| Probit         | Probit regression trained on Altman ratios   |
| Neural network | Feed-forward MLP classifier                  |

All models are evaluated using a **consistent risk-score direction** in which larger
values indicate **higher predicted failure risk**.

______________________________________________________________________

# Evaluation Framework

Predictive performance is evaluated using complementary metrics suited to rare-event
prediction.

Estimated models are trained on fiscal years **2000–2016** and evaluated out-of-sample
on fiscal years **2017–2025**. This time-based split avoids temporal leakage and
reflects the forward-looking nature of bankruptcy prediction.

Because bankruptcy events are extremely rare, the project emphasizes ranking-based
performance measures rather than standard classification accuracy. **ROC-AUC** measures
how well a model ranks failing firms above non-failing firms across all thresholds,
while **PR-AUC** focuses on the precision--recall trade-off and is especially
informative under severe class imbalance. **Recall@Top1%** and **Recall@Top5%** measure
how many observed failures are captured among the highest-risk observations.

| Metric       | Interpretation                                                        |
| ------------ | --------------------------------------------------------------------- |
| ROC-AUC      | Ranking performance across the full score distribution                |
| PR-AUC       | Precision--recall performance under severe class imbalance            |
| Recall@Top1% | Share of failures captured among the top 1% highest-risk observations |
| Recall@Top5% | Share of failures captured among the top 5% highest-risk observations |

______________________________________________________________________

## Crisis-Period Analysis

Model performance is also compared across major macroeconomic episodes.

| Period                  | Years               |
| ----------------------- | ------------------- |
| Global Financial Crisis | 2008–2009           |
| COVID-19 crisis         | 2020–2021           |
| Non-crisis baseline     | all remaining years |

Year-by-year performance metrics are also computed to study the evolution of predictive
accuracy over time.

______________________________________________________________________

# Pipeline Overview

The repository implements the empirical analysis as a structured and deterministic
pipeline.

```
Raw Compustat input
        │
        ▼
Validation
        │
        ▼
Cleaning
        │
        ▼
Feature construction
(financial ratios + failure label)
        │
        ▼
Model scoring
        │
        ▼
Evaluation metrics
        │
        ▼
Tables and figures
        │
        ▼
Research outputs
(Markdown reports + LaTeX PDF)
```

All generated artifacts are written to the **`bld/` directory**, which is not version
controlled.

______________________________________________________________________

# Build Directory Layout

All generated artifacts are written to **`bld/`** and organized by pipeline stage.

| Directory             | Purpose                                             |
| --------------------- | --------------------------------------------------- |
| `bld/00_meta/`        | metadata, diagnostics, and processing reports       |
| `bld/01_data/`        | validated and cleaned datasets                      |
| `bld/02_features/`    | model base dataset with financial ratios and labels |
| `bld/03_models/`      | trained model objects and scalers                   |
| `bld/04_predictions/` | model prediction outputs                            |
| `bld/05_metrics/`     | evaluation metrics                                  |
| `bld/06_tables/`      | CSV result tables used in the paper                 |
| `bld/07_figures/`     | generated figures and plots                         |
| `bld/08_report/`      | Markdown reports and LaTeX paper outputs            |

______________________________________________________________________

# Project Outputs

The most important generated outputs are listed below.

## Data Artifacts

| File                                                | Description                                        |
| --------------------------------------------------- | -------------------------------------------------- |
| `bld/01_data/validated/validated_compustat.parquet` | validated firm-year panel                          |
| `bld/01_data/clean/clean_compustat.parquet`         | cleaned firm-year panel                            |
| `bld/02_features/model/model_base.parquet`          | model input dataset with ratios and failure labels |

______________________________________________________________________

## Model Objects

| File                                     | Description                 |
| ---------------------------------------- | --------------------------- |
| `bld/03_models/logit_model.pkl`          | fitted logit model          |
| `bld/03_models/probit_model.pkl`         | fitted probit model         |
| `bld/03_models/neural_network_model.pkl` | fitted neural network model |

______________________________________________________________________

## Prediction Files

| File                                             | Description                |
| ------------------------------------------------ | -------------------------- |
| `bld/04_predictions/pred_altman.parquet`         | Altman risk scores         |
| `bld/04_predictions/pred_ohlson.parquet`         | Ohlson risk scores         |
| `bld/04_predictions/pred_zmijewski.parquet`      | Zmijewski risk scores      |
| `bld/04_predictions/pred_logit.parquet`          | logit predictions          |
| `bld/04_predictions/pred_probit.parquet`         | probit predictions         |
| `bld/04_predictions/pred_neural_network.parquet` | neural network predictions |

______________________________________________________________________

## Evaluation Metrics

| File                                   | Description                |
| -------------------------------------- | -------------------------- |
| `bld/05_metrics/metrics_models.json`   | overall model metrics      |
| `bld/05_metrics/metrics_by_year.csv`   | yearly performance metrics |
| `bld/05_metrics/metrics_by_crisis.csv` | crisis-window metrics      |

______________________________________________________________________

## Tables

| File                                        | Description              |
| ------------------------------------------- | ------------------------ |
| `bld/06_tables/table_model_performance.csv` | overall model comparison |
| `bld/06_tables/table_crisis.csv`            | crisis-period results    |
| `bld/06_tables/failure_counts_by_year.csv`  | yearly failure counts    |
| `bld/06_tables/table_metrics_by_year.csv`   | yearly metrics table     |

______________________________________________________________________

## Figures

Generated figures include:

- Overall ROC-AUC comparison across models
- Overall PR-AUC comparison across models
- Overall Recall@Top5% comparison
- Crisis-period performance comparisons
- Yearly ROC-AUC and PR-AUC plots split by model family

______________________________________________________________________

## Final Reports

The pipeline produces two main report artifacts.

| File                            | Purpose                                        |
| ------------------------------- | ---------------------------------------------- |
| `bld/08_report/report.pdf`      | Final academic research report (LaTeX).        |
| `bld/08_report/build_report.md` | Automatically generated pipeline build report. |

### `report.pdf`

The **final research report** presents the full academic analysis, including:

- research question
- dataset description
- model specifications
- empirical results
- interpretation and conclusions

### `build_report.md`

The **pipeline build report** is generated automatically during execution of the
workflow. It documents the computational process and includes:

- data diagnostics and validation outputs
- model performance tables
- crisis-period evaluation results
- links to generated artifacts such as tables, metrics, and figures

The build report is intended for **reproducibility verification and pipeline
inspection**, while the PDF report presents the **final research narrative and
interpretation of results**.

______________________________________________________________________

# Main Findings

The empirical results show that **classical accounting-based distress scores**
outperform the trained benchmark models when all approaches are restricted to the same
limited set of accounting predictors.

The main findings are:

- **Ohlson** achieves the strongest overall **ROC-AUC** (approximately **0.813**).
- **Zmijewski** achieves the strongest overall **PR-AUC** (approximately **0.00235**).
- **Altman** also outperforms the trained benchmark models on the main ranking metrics.
- **Logit**, **probit**, and the **neural network** perform substantially worse in this
  rare-event setting.
- The classical distress scores remain stronger not only in aggregate, but also across
  crisis and non-crisis environments.

These results suggest that when the predictor set is narrow and bankruptcy events are
extremely rare, economically structured distress scores remain highly competitive and
robust ranking tools.

______________________________________________________________________

# Reproducing the Analysis

The project uses:

- **Pixi** for environment management
- **pytask** for deterministic workflow execution
- **pytest** for automated testing

______________________________________________________________________

## Setup

Clone the repository:

```bash
git clone https://github.com/iame-uni-bonn/final-project-Momen-Ismail.git
cd final-project-Momen-Ismail
```

Install the environment:

```bash
pixi run prek install
```

Execute the full pipeline:

```bash
pixi run pytask
```

This command rebuilds **all pipeline outputs**, including tables, figures, Markdown
reports, and the final PDF report, provided that the required raw Compustat input data
are available in the expected location.

Run the test suite:

```bash
pixi run pytest
```

> [!IMPORTANT]
> Some tests verify the existence and structure of generated outputs (such as figures
> and evaluation tables). Therefore, the pipeline must be executed before running the
> test suite.

______________________________________________________________________

# Reproducibility Notes

The project is designed to be reproducible from a **fresh repository clone**,
conditional on the required Compustat input data being available in the expected
raw-data location.

All generated outputs are recreated directly by the pipeline and written to **`bld/`**.
No generated artifacts are intended to be version controlled.
