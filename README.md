---
title: "Alpha Discovery and Portfolio Optimization with LightGBM LambdaRank: GP-Driven Factors on a 100-Stock S&P 500 Universe"
subtitle: "Algorithmic Trading with Python — Group Assignment, S4"
author:
  - "Yixuan Guo"
date: "In-Sample: January 2015 – December 2020 | Out-of-Sample: January 2021 – December 2024"
geometry: "top=1in, bottom=1in, left=1.2in, right=1.2in"
fontsize: 10pt
toc: true
toc-depth: 3
numbersections: false
colorlinks: true
linkcolor: blue
mainfont: "Palatino"
monofont: "Menlo"
---
# 1. Data and Stock Universe

Please find the data files and factor mining scripts in this link: [https://drive.google.com/drive/folders/1pV9-cxVRgKaic3YJ-8y4sgGZb4oefRfN?usp=sharing]([https://drive.google.com/drive/folders/1pV9-cxVRgKaic3YJ-8y4sgGZb4oefRfN?usp=sharing]())

## 1.1 Stock Universe

The investment universe consists of 100 stocks selected from the S&P 500 index, identified via their CRSP Permanent Number (PERMNO) and stored in `data/selected_stocks.csv`. The following table summarizes the sector composition of the universe.

| GICS Sector            | Key Tickers                                                                                             | Count | Weight |
| ---------------------- | ------------------------------------------------------------------------------------------------------- | ----- | ------ |
| Information Technology | AAPL, NVDA, INTC, MU, AMAT, SWKS, JNPR                                                                  | 7     | 7%     |
| Financials             | BAC, MS, WFC, AXP, DFS, FITB, USB, NTRS, RJF, MET, PRU, AMP, AFL, L, RE, HIG, TMK, TROW, MKTX, ZION, … | 21    | 21%    |
| Consumer Discretionary | GME, GPS, JWN, KSS, FL, KMX, NKE, TGT, TJX, LULU, ULTA, URBN, HOG, CMG, LEN, GM, GT                     | 17    | 17%    |
| Energy                 | XOM, HAL, HES, MPC, HFC, RIG, NBR                                                                       | 7     | 7%     |
| Health Care            | MOH, ILMN, VRTX, DXCM, BIO                                                                              | 5     | 5%     |
| Industrials            | CAT, CSX, EXPD, JBHT, FLS, GWW, CMI, BWA, R, MLM, FAST                                                  | 11    | 11%    |
| Consumer Staples       | WMT, KR, BG, CF                                                                                         | 4     | 4%     |
| Utilities              | EIX, EXC, SO, PEG, NI, CMS, XEL, AWK, SRE, WR, NU                                                       | 11    | 11%    |
| Communication Services | GOOG, FB, NFLX, CSGP                                                                                    | 4     | 4%     |
| Materials              | APD, NEM, STLD                                                                                          | 3     | 3%     |
| Other / Multi-sector   | BRK, ACN, MHK, ALGN, ALK, GRMN, NVR                                                                     | 7     | 7%     |

*Sources: CRSP, Compustat. Sector classification follows GICS. Counts and weights are approximate.*

The 100 stocks were selected randomly from the pool of S&P 500 constituents active over the study period, with no deliberate tilt toward any particular sector, industry, or investment theme. This random draw was an intentional methodological choice in the main consideration of the data completeness of OAP database, which is intensively used for our factor discovery framework.

The universe includes well-known growth and technology names (AAPL, NVDA, GOOG, NFLX, TSLA, FB), large financial institutions (BAC, MS, WFC, AXP), energy majors (XOM, HAL, HES), consumer brands (NKE, WMT, CMG, LULU), and regulated utilities (EXC, SO, PEG). This diversity provides meaningful cross-sectional variation in factor exposures, which is essential for a ranking-based model. Outperforming such a portfolio in the bull run from 2021 to 2024 is arguably quite a challenge.

## 1.2 Data Source

The following data sources are employed:

- **CRSP daily data** (`data/sp500crsp.parquet`): `PRC` and `SHROUT` are used to construct daily benchmark weights (`|PRC| × SHROUT`, normalized within the 100-stock universe on each trading day). The 1-day forward return embedded in this data also serves as the prediction target label.
- **Fama–French daily risk-free rate** (`data/benchmark_targets.csv`): Daily one-month T-bill rate (`RF`) used in performance evaluation to convert gross portfolio and benchmark returns into daily excess returns, from which Sharpe and Sortino ratios are computed.
- **S&P 500 constituent history** (`data/selected_stocks.csv`, PERMNO-based): The fixed list of 100 PERMNOs defining the investment universe. Used to filter the CRSP panel to the universe and to align factor, prediction, and benchmark data to a consistent cross-section on every trading day.
- **FF4 style betas** (`data/stock_exposures.parquet`): Pre-estimated daily rolling betas for `beta_mkt`, `beta_smb`, `beta_hml`, `beta_mom`. Used in two stages: (1) as regressors in the cross-sectional Industry + FF4 joint OLS neutralization during feature engineering; (2) as the risk matrix **F** in the QP portfolio optimizer, enforcing the constraint $|\mathbf{F}^\top \mathbf{w} - \mathbf{F}^\top \mathbf{w}_{bm}| \leq 0.1$ to keep active style exposures within ±0.1 of the benchmark.
- **OpenAssetPricing (OAP)** (Chen, Pelger, and Zhu, 2020): 211 signed cross-sectional predictors covering established academic anomalies across Profitability (e.g., RoE), Investment (e.g., AssetGrowth), and Valuation (e.g., BPEBM) dimensions. Point-in-time compliant firm-level accounting signals, mandatory lagged by 1 month before alignment to the daily trading grid to prevent look-ahead bias. Serves as the fundamental feature pool for the GP+LLM factor discovery pipeline.

## 1.3 Benchmark Definition

The benchmark portfolio (BNCH) is defined as the **daily** cap-weighted portfolio of the same 100 selected stocks. Weights are set proportional to each stock's market capitalisation (`PRC × SHROUT` from CRSP) and recomputed on every trading day. Crucially, the benchmark does not correspond to the full S&P 500 index; it is an investable passive reference constructed from the identical universe as the active strategy. This design isolates the value added by the active weighting from any universe selection effect.

## 1.5 Sample Periods

- **In-Sample (IS)**: `2015-01-02` to `2020-12-31` (six years, **1,511 trading days**). Used for factor discovery, model training, cross-validation, and hyperparameter selection.
- **Out-of-Sample (OOS)**: `2021-01-04` to `2024-12-31` (four years, **1,005 trading days**). The model architecture and all parameters are fixed from the IS period; no re-fitting occurs on OOS data.

---

# Factor Discovery and Factor Evaluation Framework

## 1. Data Foundations

To achieve robust factor discovery, the framework synthesizes distinct data sources into a unified daily panel (2015–2024).

### 1.1 Price and Volume Data

The **Center for Research in Security Prices (CRSP)** serves as the primary source for survival-bias-free pricing. The framework utilizes `PRC` (Price), `VOL` (Volume), and `SHROUT` (Shares Outstanding) to construct the daily investment universe and calculate the **T+1 Forward Return Labels** used for target evaluation.

### 1.2 Technical Features

Derived from the **Qlib (Quantitative Investment Library)** standard, the technical dataset consists of 158 price-volume features. These metrics capture rolling trends, mean reversion, and momentum signals across multiple lookback windows (e.g., 5d, 20d, 60d). These features capture high-frequency price action dynamics that low-frequency fundamental data inherently omits.

### 1.3 Fundamental Predictors

The library incorporates **211 Signed Predictors** from the **OpenAssetPricing** project (Chen, Pelger, and Zhu, 2020). These represent established academic anomalies across dimensions such as Profitability (e.g., RoE), Investment (e.g., AssetGrowth), and Valuation (e.g., BPEBM).

**Point-in-Time (PIT) Compliance**: To prevent look-ahead bias from corporate reporting delays, all fundamental features are mandatorily lagged by **1 month** before being aligned to the daily trading grid.

## 2. Discovery Methodology: Logic Synthesis and Evolution

The transformation of raw features into alpha signals is structured as an evolutionary pipeline combining **Genetic Programming (GP)** with **Large Language Model (LLM)** semantic reasoning.

### 2.1 Initialization and AST Encoding

The discovery process begins by instantiating a population of candidate signals represented as **Abstract Syntax Trees (AST)**.

- **Seeding**: The initial generation consists of both randomly generated trees and hand-crafted baseline seeds (e.g., standard Mean Reversion or Value metrics) to accelerate early convergence.
- **Structure**: Terminal nodes consist of the raw features ($\mathcal{F}$), while internal nodes represent mathematical operators. The library utilizes over 40 operators, categorized into:
  - **Temporal ($\mathcal{T}$)**: `TsMean`, `TsStd`, `TsDecay` (Linear time-weighting), `TsRank`, `TsDelta`, `Delay`.
  - **Cross-Sectional ($\mathcal{CS}$)**: `Rank` (Global percentile ranking), `Interact` (Cross-feature multiplicative synergy), and `Resid` (for isolating orthogonal signals via OLS).
  - **Logical ($\mathcal{L}$)**: `IF(Condition, True_Branch, False_Branch)` for regime-aware switching.

### 2.2 The Stochastic Search Phase (Genetic Programming)

During the standard evolutionary loop, the engine explores the non-linear search space via biologically-inspired operations:

- **Tournament Selection**: Candidates are evaluated via a multi-dimensional fitness function, weighted heavily by monotonicity and Sharpe ratio. The top performers are selected as parents.
- **Crossover**: Two parent ASTs swap entire sub-branches, mechanically simulating "logic hybridization."
- **Mutation**: Random sub-trees are pruned and replaced with newly generated branches to inject variance and prevent local optima stagnation.

### 2.3 LLM-Assisted Mutation

When the stochastic GP process plateaus (i.e., generational fitness improvements stagnate), the framework invokes a **Prompt-Engineered LLM Module** to provide targeted, semantic mutations.

1. **Node Credit Assignment (NCA)**: The engine isolates which specific part of the formula is failing by calculating the marginal Sharpe contribution ($MSC$) of each AST sub-branch:

$$
MSC_{node} = \text{Sharpe}(\text{Full}) - \text{Sharpe}(\text{Full} \setminus \{\text{node}\})
$$

2. **Hypothesis Generation**: Using **In-Context Learning**, the LLM ingests the failing AST structure, the NCA report, and specific failure diagnostics (e.g., "monotonicity collapses in high-volatility environments").
3. **Logic Injection**: The LLM synthesizes a corrective financial hypothesis and outputs the rewritten AST code directly into the next generation.

## 3. The Quality Audit: A Five-Dimensional Framework

The audit framework subjects each candidate to a multi-dimensional quantitative evaluation to mitigate overfitting.

### 3.1 Efficiency

Efficiency is defined as the risk-adjusted return relative to the transactional friction:

$$
Efficiency = \frac{Sharpe_{Alpha}}{Turnover}
$$

A high score ensures that the factor represents a persistent market inefficiency rather than a result of excessive trading noise.

### 3.2 Stability

To prevent overfitting to specific macro regimes, the variance of the Sharpe Ratio is measured across $K$ rolling sub-windows:

$$
Stability = \frac{\bar{S}}{\sigma_{S}}
$$

Factors with high variance (low stability) are rejected to ensure performance robustness.

### 3.3 Monotonicity (Yearly Consistency Anchor)

To ensure reliable quantile stratification and mitigate the "flat-line" problem (where large clusters of stocks share identical low-frequency values), two mechanisms are enforced:

1. **Stochastic Tie-Breaking (Jitter)**: An infinitesimal uniform perturbation ($\epsilon \sim U(0, 10^{-6})$) is added to the residualized signals before ordinal ranking. This guarantees that the 5 quantiles are strictly uniform in size, enabling mathematically precise decile calculations.
2. **Consistency Evaluation**: A strict yearly-point audit is enforced to measure the structural soundness of the sorting mechanism:

$$
\forall y \in \{2015 \dots 2020\}, \text{Spearman}(\text{Rank}_{group}, \text{MeanReturn}_{group}) \ge 0.6
$$

This guarantees that the factor's sorting mechanism is structurally sound across all historical contexts within the training sample.

### 3.4 Diversity

Every new factor must demonstrate statistical independence from the existing factor pool. A maximum correlation threshold is enforced:

$$
\max_{j \in \text{Pool}} \text{Corr}(\text{Alpha}_{new}, \text{Alpha}_j) < 0.70
$$

### 3.5 Information Entropy (PIT Integrity)

The final dimension verifies signal vitality. Low-frequency fundamental data often exhibits low daily variability. A **Daily Change Rate ($\mathcal{CR}$)** constraint is enforced:

$$
\mathcal{CR}(S) = \frac{1}{T} \sum_{t=1}^{T} \mathbb{I} \left( \mathrm{Rank}_{t} \ne \mathrm{Rank}_{t-1} \right) \ge 20\%
$$

This mathematical constraint mandates that low-frequency fundamental data be hybridized with daily technical catalysts, ensuring the signal provides continuous information for daily portfolio rebalancing.

## 4. Empirical Yield and Factor Interpretability

Following the rigorous multi-dimensional audit, the discovery engine converged on a final library of **27 idiosyncratic factors** (the Alpha-27 Library, as documented in `config/Alpha_27_Formulas.csv`). Unlike traditional "black-box" machine learning signals, the AST representation ensures that every surviving factor remains financially interpretable.

### 4.1 Case Study: Delayed Fundamental-Seasonality Interaction (Representative Alpha-27 Formula)

To illustrate how the framework combines accounting information with timing structure, consider one representative discovered formula:

**Formula**: `Delay(Interact(RIO_Disp,Rank(Interact(PctTotAcc,Mom12mOffSeason))),1)`

**Deconstruction & Economic Logic**:

- `RIO_Disp` (Fundamental Dispersion Proxy): Captures cross-sectional dispersion in accounting-related signals, which may reflect heterogeneity in firm conditions or reporting dynamics.
- `PctTotAcc` (Accruals Quality): Measures accrual intensity, a classic anomaly variable that is often related to earnings persistence and subsequent return variation.
- `Mom12mOffSeason` (Seasonality/Momentum Context): Encodes off-season momentum behavior and serves as a timing context variable.
- `Rank(...)` and `Interact(...)`: The nested ranking and interaction structure emphasizes stocks where accrual-related signals appear more informative under specific seasonality regimes.
- `Delay(...,1)`: Enforces implementability and strict T+1 execution discipline.

**Interpretation**:
The formula illustrates the framework's hybridization principle: low-frequency balance-sheet effects (`PctTotAcc`) are used conditionally with seasonality context (`Mom12mOffSeason`) and combined with a dispersion-related fundamental channel (`RIO_Disp`). The final one-day delay aligns alpha formation with realistic trading constraints while preserving monotonic cross-sectional sorting behavior in the backtest setting.

---

# Modelling Methodology Deep Dive

## EDA Findings

### (i) Data Quality

All 27 factors pass the data quality screening with zero missing values and no factor exhibiting a zero-value rate exceeding 50%. Furthermore, no factor pair has an absolute pairwise correlation exceeding 0.8; the highest observed correlation is 0.55 between `alpha_020` and `alpha_075`. This indicates that the 27-factor universe is largely free of severe multicollinearity, with each factor capturing distinct dimensions of market information and minimal redundancy across the set.

### (ii) Factor Distribution

Among the 27 factors, 6 exhibit heavy skewness (|skewness| > 2) and 6 display fat-tailed distributions (excess kurtosis > 10), indicating that these factors are prone to extreme values during market stress and do not conform to normality assumptions. This motivates the choice of LightGBM as the base learner, given that tree-based
models impose no distributional assumptions on input features. In addition, all factors are preprocessed via Winsorization at the 1st and 99th percentiles, followed by z-score standardization with clipping at $\pm 8\sigma$, to prevent extreme observations from distorting the model's split decisions.

### (iii) Signal Decay and Half-Life

IC autocorrelation analysis reveals a median half-life of 1 trading day and a mean half-life of 1.5 trading days across all 27 factors, with every factor exhibiting a half-life within 5 trading days. This uniformly short signal persistence confirms that all factors in the universe are short-horizon in nature, supporting the adoption of a daily rebalancing frequency and the selection of the 1-day forward return as the prediction target in preference to the 5-day or 10-day alternatives.

### (iv) Implications for Modeling Design

The three EDA findings jointly justify the specific design choices made in the modeling framework:

| EDA Finding                                                                          | Modeling Response                                                                                                                                                  |
| ------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Low inter-factor correlation (max 0.55); 27 factors each capture distinct dimensions | All 27 factors retained as inputs; row-level statistics (`row_std`, `row_positive_share`, …) added to capture distributional shape across the full factor set |
| Non-normal distributions: 6 factors with heavy skew, 6 with excess kurtosis > 10     | LightGBM (tree-based, distribution-free) chosen as base learner; Winsorization at 1%/99% + z-score clipping at$\pm 8\sigma$ applied before training              |
| Uniformly short signal half-life (median 1 day, all$\le$ 5 days)                   | 1-day forward return selected as prediction target; daily cross-sectional ranking with LambdaRank@NDCG20; daily portfolio rebalancing in the QP/LP optimization    |

---

## Model Highlights

### (i) Target Innovation: LambdaRank for Cross-Sectional Stock Selection

A naive ranking approach (e.g., rank stocks by a composite factor score) treats all pairwise swaps as equally important. LambdaRank (Burges et al., 2010) improves on this by weighting each pairwise gradient by the NDCG gain the swap would produce: correcting a misordering near the top of the list — where portfolio weights are concentrated — receives a proportionally larger gradient update than correcting one near the bottom. The model therefore devotes its capacity to **the part of the ranking that matters most** for portfolio construction.

**NDCG@20 =** $\frac{1}{Z_k}\sum^{20}_{i=1}\frac{2^{r_i}-1}{\log_2{i+1}}$  is used as both training objective and evaluation metric. The truncation at $k=20$ ($\approx$ top 20% of approx. 100 S&P 500 stocks per day) reflects the portfolio concentration in the downstream QP optimization and weights misrankings at the top of the list more heavily than those lower down — consistent with the asymmetric value of identifying the top decile.

### (ii) Signal Design: Exponential Gradient Concentration on the Top Decile

Standard LambdaRank already weights pairwise gradients by NDCG improvement, but the magnitude of that weighting depends critically on how relevance labels are mapped to DCG gains. LightGBM's LambdaRank uses the NDCG formula's $2^r - 1$ mapping by default: for a 10-bin discretization (`N_BINS=10`, labels 0–9), the gain assigned to each label is:

| Label | Decile     | Default gain$2^r - 1$ | Ratio vs. label 8 | Portfolio relevance |
| ----- | ---------- | ----------------------- | ----------------- | ------------------- |
| 9     | Top 10%    | 511                     | 2.0×             | Long candidates     |
| 8     | 80–90%    | 255                     | 1.0× (reference) | Long candidates     |
| 5     | 40–50%    | 31                      | 0.12×            | Not held            |
| 1     | 10–20%    | 1                       | 0.004×           | Not held            |
| 0     | Bottom 10% | 0                       | —                | Not held (no short) |

The gradient for a pairwise swap involving a label-9 stock is **511× larger** than for a label-0 stock, and more than **16× larger** than for a label-5 stock. This exponential scaling is not a custom modification — it is the inherent consequence of using the NDCG objective with a 10-bin label scheme, and is a deliberate design choice: by discretizing into exactly 10 bins, label 9 receives the maximum representable gain under the $2^r - 1$ mapping.

Crucially, the strategy is **long-only**: the QP optimization never takes short positions, so mispredictions in the bottom half of the cross-section have no practical consequence for portfolio returns. The $2^r - 1$ gain schedule naturally reflects this: label 0 carries a gain of exactly zero, and labels 1–4 carry gains between 1 and 15 — collectively negligible relative to label 9's gain of 511. The loss function therefore almost entirely ignores ranking errors in the lower deciles, which is precisely what a long-only strategy requires.

Combined with `lambdarank_truncation_level=20` — which restricts gradient computation entirely to pairwise comparisons within the top-20 ranked positions — the model concentrates virtually all of its learning capacity on correctly identifying and ordering the top-decile stocks. Misrankings outside the top 20 generate zero gradient regardless of label. This dual mechanism (exponential label gains + position truncation) ensures that the training objective is tightly aligned with the long-only portfolio construction logic downstream.

### (iii) Feature Engineering: Industry and FF4 Neutralization

Each of the 27 alpha factors is orthogonalized against industry membership and FF4 style exposures in a single joint cross-sectional OLS on each trading day:

$$
\alpha^k_i = \gamma_0 + \sum_j \gamma_j \cdot \mathbf{1}[\text{ind}_i = j] + \beta_1 \beta^{\text{mkt}}_i + \beta_2 \beta^{\text{smb}}_i + \beta_3 \beta^{\text{hml}}_i + \beta_4 \beta^{\text{mom}}_i + \varepsilon^k_i
$$

The residual $\varepsilon^k_i$ is taken as the neutralized factor value, then rank-normalized to $(0, 1)$ within the day's cross-section. Running both neutralizations in one regression (rather than sequentially) ensures that the orthogonalization is exact and that no multicollinearity between industry dummies and style betas contaminates the residuals.

**Why industry neutralization.** In the 2015–2020 training window, certain industries (e.g., technology, consumer discretionary) had persistently elevated cross-sectional returns. Without neutralization the model could achieve strong CV NDCG simply by loading on industry membership rather than stock-specific signals — a regime-dependent strategy prone to out-of-sample reversal. Removing industry variation forces the model to learn within-industry stock selection.

**Why FF4 neutralization.** The downstream QP/LP optimization imposes explicit factor exposure constraints (portfolio FF4 exposures must remain within ±0.1 of the benchmark). If the model's input features carry embedded style tilts, the model will assign high predicted scores to stocks with extreme style exposures; the optimizer then has to fight against the model's signal when enforcing the constraints, distorting the final portfolio away from the model's intended ranking. Pre-neutralizing the features at the factor level ensures the model's learned signal is already orthogonal to style factors, so the constraints are naturally non-binding and the optimized portfolio preserves the model's cross-sectional ranking.

### (iv) Feature Engineering: Row-Level Statistics on Neutralized Factors

After industry and FF4 neutralization, each of the 27 factors captures a distinct dimension of idiosyncratic alpha — the residual stock-level signal orthogonal to sector rotation and style tilts. Treating these 27 values as a cross-sectional vector for each stock on each day, we compute 15 horizontal summary statistics (`row_mean`, `row_std`, `row_median`, `row_Q10/Q25/Q75/Q90`, `row_min`, `row_max`, `row_iqr`, `row_range`, `row_abs_mean`, `row_positive_share`, `row_negative_share`, `row_missing_ratio`), yielding 42 model features in total.

The key contribution of row stats is that they encode **distributional shape** — information that the 27 individual factor values cannot provide on their own without many high-order interaction trees. For instance, a stock with uniformly elevated neutralized factor scores across all 27 dimensions (high `row_mean`, low `row_std`) carries broad multi-factor conviction — many independent idiosyncratic signals simultaneously pointing in the same direction. And a stock with high `row_std` and moderate `row_mean` has concentrated alpha, that is, one or two factors are dominant while others are neutral or conflicting. This is structurally different from the first case even if the simple average is similar.

For LambdaRank in particular, this matters because the gradient weighting concentrates on the top of the cross-sectional ranking. A stock that scores consistently across many factors is a qualitatively more reliable top-decile candidate than one driven by a single factor spike. Row stats give the model an explicit handle on this distinction without requiring it to learn all pairwise factor interactions through deeper trees, which would risk overfitting on a universe of only 100 stocks.

*This approach is directly inspired by Davide Stenner, the 2nd winner of [the Kaggle Competition—Ubiquant Market Prediction](https://www.kaggle.com/competitions/ubiquant-market-prediction). He explained his Macro Aggregation technique in detail in [the interview from Kaggle](https://www.youtube.com/watch?v=7ZDdwiBRgT4).*

### (v) Modelling Innovation: Global Iteration Selection via Aggregated OOF

Per-fold early stopping is commonly used but is problematic under non-stationarity: each walk-forward validation window spans a different market regime, producing inconsistent optimal iteration counts and models that each overfit to their own temporal slice.

```ini
Example of a Normal Ensemble

Fold 1: Train → early stop in fold 1 → best_iter = 230 → prediction 1
Fold 2: Train → early stop in fold 2 → best_iter = 180 → prediction 2
Fold 3: Train → early stop in fold 3 → best_iter = 310 → prediction 3
Fold 4: Train → early stop in fold 4 → best_iter = 150 → prediction 4
Fold 5: Train → early stop in fold 5 → best_iter = 270 → prediction 5
                                                   	      ↓
                                              	      Average 5 predictions
```

Instead, all 5 fold models in our framework train for the full 500 rounds. At every 10th round, OOF predictions are pooled across all folds into a single ranking over the full 2015–2020 period, and the iteration maximizing this global NDCG@20 (round 330) is used as the shared truncation point for all models. This grounds the complexity decision in aggregate performance across regimes rather than any individual validation slice.

```ini
Our Methodology

Fold 1: Train 500 iterations in fold 1 & Take OOF predctions every 10 its ─┐
Fold 2: Train 500 iterations in fold 2 & Take OOF predctions every 10 its ─┤
Fold 3: Train 500 iterations in fold 3 & Take OOF predctions every 10 its ─┼→ Summarize global OOF
Fold 4: Train 500 iterations in fold 4 & Take OOF predctions every 10 its ─┤
Fold 5: Train 500 iterations in fold 5 & Take OOF predctions every 10 its ─┘
                    ↓
        Calculate the global NDCG@20 curve for each iteration
                    ↓
        Find the peak of the curve → best_iteration = 330 (globally unified)
                    ↓
      	Truncate all 5 models' 330th iteration
                    ↓
        Arithmetic mean
```

*This advanced modelling methodology was also inspired by Davide Stenner.*

---

## 1. Parameter Summary

### 1.1 LightGBM Parameters

| Parameter                             | Value               | Description                                                              |
| ------------------------------------- | ------------------- | ------------------------------------------------------------------------ |
| **Model type**                  | LightGBM LambdaRank | Learning-to-Rank; optimizes cross-sectional ranking quality              |
| **Ensemble size**               | 5 models            | One model per CV fold; test-period predictions averaged across all 5     |
| **Boosting rounds**             | 500 (fixed)         | No per-fold early stopping; global best iteration selected post-training |
| **Best iteration**              | 330 (learned)       | Selected from the global OOF NDCG@20 curve                               |
| **Learning rate**               | 0.03                |                                                                          |
| **Number of leaves**            | 31                  | $\approx$5 layers of feature interactions                                |
| **Min data in leaf**            | 8                   |                                                                          |
| **Feature fraction**            | 0.8                 | 80% of features randomly sampled per tree                                |
| **Bagging fraction**            | 0.8 (freq = 1)      | 80% of samples bagged every round                                        |
| **L1 regularization**           | 0.0                 |                                                                          |
| **L2 regularization**           | 1.0                 |                                                                          |
| **Max bin**                     | 255                 | Histogram bin count for feature discretization                           |
| **LambdaRank truncation level** | 20                  | NDCG computed over top-20 positions only                                 |
| **Evaluation stride**           | Every 10 rounds     | Global OOF metrics recorded at each checkpoint                           |
| **Random seed**                 | 42                  |                                                                          |

### 1.2 Cross-Validation Parameters & Detailed Time Windows

| Parameter                   | Value                            | Description                                                           |
| --------------------------- | -------------------------------- | --------------------------------------------------------------------- |
| **CV strategy**       | Purged K-Fold + Embargo          | Time-series-aware CV that prevents information leakage                |
| **Number of folds**   | 5                                |                                                                       |
| **Embargo days**      | 20 trading days                  | Training data within ±20 days of each validation boundary is removed |
| **CV data range**     | `2015-01-02` to `2020-12-31` |                                                                       |
| **Train cutoff date** | `2020-12-31`                   | Hard-coded temporal firewall                                          |

| Fold | Validation Window                | Embargo                                | Effective Training Window                                                 | Val rows |
| ---- | -------------------------------- | -------------------------------------- | ------------------------------------------------------------------------- | -------: |
| 1    | `2015-01-02` to `2016-03-16` | `2015-01-02` to                      | `2016-04-15` to `2020-12-31`                                          |   30,199 |
| 2    | `2016-03-17` to `2017-05-26` | `2016-02-18` to                      | `2015-01-02` to `2016-02-17` &<br /> `2017-06-27` to `2020-12-31` |   30,199 |
| 3    | `2017-05-30` to `2018-08-08` | `2017-05-01` to                      | `2015-01-02` to `2017-04-30` &<br /> `2018-09-07` to `2020-12-31` |   30,200 |
| 4    | `2018-08-09` to `2019-10-21` | `2018-07-12` to<br />`2019-11-18`  | `2015-01-02` to `2018-07-11` & `2019-11-19` to `2020-12-31`       |   30,200 |
| 5    | `2019-10-22` to `2020-12-31` | `2019-09-24` to<br /> `2020-12-31` | `2015-01-02` to `2019-09-23`                                          |   30,300 |

Folds 2–4 have two disjoint training segments (before and after the embargo window). Fold 1 has no pre-validation training data, and Fold 5 has no post-validation training data. Total OOF observations: **151,098** rows across 2015–2020.

### 1.3 Feature Engineering Parameters

#### Neutralization (applied before model training)

| Parameter                             | Value                                                  | Description                                                                                                          |
| ------------------------------------- | ------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------- |
| **Neutralization method**       | Industry + FF4 joint OLS residuals                     | Cross-sectional OLS of each factor on industry dummies + 4 FF4 style betas; residuals taken as the neutralized value |
| **Industry definition**         | 2-digit SIC code (`CRSP HSICCD ÷ 100`)              | `pd.get_dummies(drop_first=True)` per trading day                                                                  |
| **Style factors (FF4)**         | `beta_mkt`, `beta_smb`, `beta_hml`, `beta_mom` | Pre-estimated time-series rolling betas from `stock_exposures.parquet`                                             |
| **Post-neutralization scaling** | Cross-sectional rank percentile in (0, 1)              | Each factor's residuals are rank-normalized within the day's cross-section                                           |
| **Output cache**                | `neutral_factors_27.parquet`                         | Cached neutralized factor matrix; replaces raw `FACTOR_PATH` for all downstream training                           |

#### Feature scaling (applied after neutralization)

| Parameter                         | Value    | Description                                                                                   |
| --------------------------------- | -------- | --------------------------------------------------------------------------------------------- |
| **Base factors**            | 27       | Neutralized rank-percentile residuals (industry and FF4 style effects removed)                |
| **Total model features**    | 42       | 27 neutralized base + 15 row-level statistics (`row_mean`, `row_std`, `row_median`, …) |
| **Winsorization quantiles** | 1% / 99% | Cross-sectional tail trimming per trading day                                                 |
| **Z-score clipping**        | ±8.0    | Hard clip after standardization                                                               |
| **Relevance label bins**    | 10       | Continuous returns discretized into labels 0–9                                               |

### 1.4 Quantitative Finance Parameters

| Parameter                     | Value                                            | Description                                      |
| ----------------------------- | ------------------------------------------------ | ------------------------------------------------ |
| **Prediction target**   | 1-day forward return                             | `target = '1d'`                                |
| **Universe**            | S&P 500 constituents                             | ~100 active stocks per trading day               |
| **Training period**     | 2015–2020 (6 years)                             | 1,511 trading days                               |
| **Test period**         | 2021–2024 (4 years)                             | 1,005 trading days, strictly out-of-sample       |
| **Benchmark portfolio** | Market-cap weighted (lagged)                     | Constructed from prior-day market capitalization |
| **Risk-free rate**      | Fama-French daily RF                             | Scale factor 0.01                                |
| **Evaluation metrics**  | NDCG@20 / Spearman Rank IC / Top-10% mean return |                                                  |

---

## 2. Modeling Pipeline

### 2.1 Data Preparation

The raw factor matrix contains daily cross-sectional observations of S&P 500 constituents over 2015–2024. Each row represents one stock on one trading day, comprising 27 stable factor values and a 1-day forward return as the target variable.

**Feature engineering** proceeds in three steps:

1. **Joint Industry + FF4 Neutralization**: For each trading day, industry dummy variables are constructed from 2-digit SIC codes (`CRSP HSICCD ÷ 100`), and each of the 27 alpha factors is regressed cross-sectionally on these dummies plus four FF4 style betas (`beta_mkt`, `beta_smb`, `beta_hml`, `beta_mom`) via OLS (`np.linalg.pinv(X) @ Y`). The residuals — which represent the idiosyncratic component of each factor after removing industry and style exposures — are then rank-normalized to the (0, 1) interval within the day's cross-section. This step ensures that the model learns **stock-specific idiosyncratic signal** rather than capitalizing on industry rotation or systematic style tilts, which are more appropriately managed at the portfolio construction layer.
2. **Cross-sectional standardization**: On each trading day, all neutralized factor values are winsorized at the 1st and 99th percentiles, then Z-score normalized and clipped to ±8.0. This removes cross-sectional scale differences and suppresses extreme outliers.
3. **Row-level statistics (Row Stats)**: For each observation, summary statistics are computed horizontally across its 27 neutralized factor values — including mean, standard deviation, and selected quantiles — yielding 15 additional features. This idea is directly inspired by the **Macro Aggregation** technique from Stenner's solution, where he computed row-level mean, standard deviation, Q10, Q50, and Q90 across all 300 anonymous features and found that the standard deviation feature ranked third in overall feature importance. The core intuition is that **row-level statistics capture the distributional shape of a stock's factor profile on a given day** — for example, a stock whose factor values are uniformly elevated or unusually dispersed may exhibit distinct return characteristics.

The final model input dimensionality is 42 (27 neutralized base + 15 row stats).

### 2.2 Target Variable Construction

Continuous 1-day forward returns are discretized into 10 equal-frequency bins within each trading day's cross-section, producing relevance labels from 0 to 9. This is required by the LambdaRank objective — the model does not predict return magnitudes directly but instead learns **relative cross-sectional rankings**: label 9 corresponds to the top-decile stocks by return on that day, and label 0 to the bottom decile.

### 2.3 Cross-Validation Strategy: Purged K-Fold with Embargo

This is the single most critical design choice in the entire pipeline, and the aspect that Stenner emphasized most heavily in his winner interview.

**The problem**: Financial time series exhibit serial autocorrelation. If the training set includes observations temporally adjacent to the validation set, the model gains an unfair advantage by memorizing patterns from nearby time points, inflating validation metrics and producing unreliable iteration selection.

**The solution**:

```ini
Timeline →
│ Train │ ██ Embargo ██ │ Validation │ ██ Embargo ██ │ Train │
│       │  remove 20d   │            │  remove 20d   │       │
```

- **Purge**: The entire training period (2015–2020, 1,511 trading days) is partitioned chronologically into 5 contiguous blocks. In each fold, one block serves as the validation set and the remaining four as training data.
- **Embargo**: Training observations within 20 trading days of each validation boundary are removed, preventing information leakage through any rolling-window features that may be embedded in the factor construction.

In the original Ubiquant competition, Stenner chose an embargo of 50 days because he assumed the anonymous features might contain monthly rolling calculations. In our setting, the 27 factors are known and non-rolling in construction, so a 20-day embargo provides sufficient protection with less data loss.

**Critical constraint**: `train_cutoff_date = '2020-12-31'`. The entire CV procedure is strictly confined to 2015–2020. No observation from 2021–2024 participates in any fold's training or validation.

### 2.4 Global Iteration Selection (Global Early Stopping)

```
Folds 1–5: All train for the full 500 rounds
           At every 10th round, record OOF predictions for each fold's validation set
                              ↓
Aggregate all folds' OOF predictions → compute global NDCG@20 at each checkpoint
                              ↓
Select the checkpoint with the highest global NDCG@20 → best_iteration = 330
                              ↓
All 5 models use round-330 weights for inference
```

The advantage is that **the iteration count is chosen based on the aggregate OOF performance across the entire training period, rather than on any single fold's validation set**, significantly reducing the risk of overfitting to local temporal patterns.

### 2.5 Test-Period Inference: 5-Model Ensemble

For the 2021–2024 test period, all 5 fold models (each truncated to round 330) score every observation independently. The final prediction is the simple average:

$$
\hat{s}_i = \frac{1}{5} \sum_{k=1}^{5} f_k(\mathbf{x}_i)
$$

where $f_k$ denotes the LambdaRank model trained on fold $k$. Test-period predictions are tagged with `fold_index = -1` in the output, clearly distinguishing them from training-period OOF predictions (`fold_index` $\ge$ 0).

---

## 3. Key Design Principles

### 3.1 Learning-to-Rank vs. Regression

This pipeline does not use conventional MSE or MAE regression objectives. Instead, it employs **LambdaRank** — a learning-to-rank algorithm that directly optimizes NDCG, a ranking quality metric. In cross-sectional stock selection, the goal is not to predict the precise magnitude of future returns but rather to **correctly distinguish high-return stocks from low-return stocks in relative terms**. LambdaRank is naturally aligned with this objective, as it focuses gradient updates on swaps between items that would most improve the ranking.

### 3.2 No Feature Selection

Stenner explicitly reported in his interview that training a simplified model on only the top-10 features by gain importance reduced the CV score from 0.133 to 0.086. His explanation was that **factor importance in financial data shifts dramatically over time** — certain factors dominate in specific market regimes and become irrelevant in others. Aggressive feature selection discards factors that are "occasionally important," degrading robustness.

This pipeline follows the same philosophy: all 27 base factors and 15 row-level statistics are retained, and the model is allowed to learn regime-dependent factor weightings through its tree structure.

### 3.3 Strict Data Isolation

| Level                                   | Measure                                                                                           |
| --------------------------------------- | ------------------------------------------------------------------------------------------------- |
| **Temporal isolation**            | CV is conducted exclusively within 2015–2020; 2021–2024 is fully held out                       |
| **Embargo isolation**             | Training data within ±20 days of each validation boundary is purged                              |
| **Iteration selection isolation** | Best iteration is chosen solely from the 2015–2020 OOF curve; no test-period information is used |
| **Inference isolation**           | Test-period predictions are generated by a 5-model ensemble and labeled `fold_index = -1`       |

### 3.4 Model Performance

| Metric                              | Training-Period OOF (2015–2020) |
| ----------------------------------- | -------------------------------- |
| **NDCG@20**                   | 0.2790                           |
| **Spearman Rank IC**          | +0.0051                          |
| **Top-10% mean daily return** | +0.00105                         |
| **Cross-fold NDCG std. dev.** | 0.006                            |

The per-fold NDCG@20 values range from 0.267 to 0.284, indicating consistent performance across different temporal windows. NDCG values are lower compared to the previous trial of non-neutralized run (0.3386) probably because the neutralization step removes industry and FF4 style information — the most predictable components of the raw factors — leaving a harder-to-rank idiosyncratic residual signal. The downstream portfolio evaluation demonstrates that this idiosyncratic signal produces superior risk-adjusted returns relative to factor ensembles without neutralization.

| Fold | NDCG@20 | Spearman IC |
| ---- | ------- | ----------- |
| 1    | 0.2811  | +0.0104     |
| 2    | 0.2817  | +0.0082     |
| 3    | 0.2672  | +0.0040     |
| 4    | 0.2812  | −0.0015    |
| 5    | 0.2836  | +0.0044     |

---

# Out-Of-Sample Results and Performance Analysis

## 1. Final Results

### 1.1 Excess Return & Sharpe Ratio

Leveraging outstanding factors and targeted modeling methods, we significantly outperformed the benchmark in terms of both returns and the Sharpe ratio while meeting three constraints.

|        Period        | BM Cum Ret | QS Cum Ret | QS Cum Excess | BM Ann Ret | QS Ann Ret | Ann. Excess | BM Cum SR | QS Cum SR | BM Year SR | QS Year SR |
| :-------------------: | :--------: | :--------: | :-----------: | :--------: | :---------: | :---------: | :-------: | :-------: | :--------: | :--------: |
|    **2021**    |  +41.78%  |  +48.99%  |    +7.21%    |  +41.78%  |   +48.99%   |   +7.21%   |   2.137   |   2.246   |   2.137   |   2.246   |
|    **2022**    |   -0.77%   |   +6.53%   |    +7.30%    |  -30.11%  |   -28.59%   |   +1.52%   |   0.080   |   0.227   |   -1.090   |   -0.955   |
|    **2023**    |  +45.16%  |  +64.54%  |    +19.38%    |  +46.73%  |   +54.98%   |   +8.26%   |   0.579   |   0.735   |   2.070   |   2.229   |
|    **2024**    |  +113.95%  |  +186.72%  |    +72.78%    |  +47.39%  |   +74.26%   |   +26.87%   |   0.873   |   1.142   |   1.992   |   2.515   |
| **All 4 Years** |  +113.95%  |  +186.72%  |    +72.78%    |  +21.01%  |   +30.23%   |   +9.22%   |   0.873   |   1.142   |   0.873   |   1.142   |

![1774986867505](image/model_technical_report/1774986867505.png)

![1774986738379](image/model_technical_report/1774986738379.png)

### 1.2 Constraint: FF4 Exposure Drift

**Test-set FF4 Exposure Drift vs Benchmark (required to be within ±0.1)**

| factor   | mean_delta | max_abs_delta | breach_days (\|Δ\|>0.1) | breach_ratio |
| -------- | ---------- | ------------- | ------------------------ | ------------ |
| beta_mkt | 0.054674   | 0.100039      | 0                        | 0.0          |
| beta_smb | -0.029608  | 0.100023      | 0                        | 0.0          |
| beta_hml | -0.041276  | 0.100031      | 0                        | 0.0          |
| beta_mom | 0.043291   | 0.100060      | 0                        | 0.0          |

The feature engineering combined with the QP optimizer set the final QS' exposure deviation from the FF4 factors to 0.

### 1.3 Constraint: Drawdown Control

*See details in the following performance analysis.*

## 2. Performance Analysis

### 2.1 Comparison Among Strategies from Raw Factors to Final QS

![1774992545421](image/model_technical_report/1774992545421.png)

**Validation Period (2018–2020) — 756 trading days**

| Strategy                           | Sharpe (vs RF) | Ann. Gross Return | Ann. RF Excess Return | Ann. BM Relative Return | IR vs Benchmark |
| ---------------------------------- | -------------: | ----------------: | --------------------: | ----------------------: | --------------: |
| Cap-weight benchmark               |       0.742115 |          0.210128 |              0.191294 |                0.000000 |             N/A |
| Alpha27 Decile L/O                 |       1.119448 |          0.465311 |              0.446477 |                0.255183 |        0.991842 |
| Alpha27 Ind+FF4 Neutral Decile L/O |       0.605102 |          0.215696 |              0.196863 |                0.005569 |        0.032324 |
| 5×LGBM Decile L/O                 |       0.885123 |          0.352703 |              0.333870 |                0.142576 |        0.610867 |
| 5×LGBM Exp-stretch QP             |       0.784817 |          0.229446 |              0.210613 |                0.019319 |        0.590495 |
| 5×LGBM Exp-stretch QP (+DD ctrl)  |       0.784713 |          0.229503 |              0.210670 |                0.019375 |        0.596541 |

**Test Period (2021–2024) — 1,005 trading days**

| Strategy                           | Sharpe (vs RF) | Ann. Gross Return | Ann. RF Excess Return | Ann. BM Relative Return | IR vs Benchmark |
| ---------------------------------- | -------------: | ----------------: | --------------------: | ----------------------: | --------------: |
| Cap-weight benchmark               |       0.873480 |          0.213157 |              0.184772 |                0.000000 |             N/A |
| Alpha27 Decile L/O                 |       1.307562 |          0.497164 |              0.468780 |                0.284007 |        1.044466 |
| Alpha27 Ind+FF4 Neutral Decile L/O |       1.201514 |          0.323449 |              0.295065 |                0.110292 |        0.668773 |
| 5×LGBM Decile L/O                 |       0.851632 |          0.271844 |              0.243460 |                0.058688 |        0.276969 |
| 5×LGBM Exp-stretch QP             |       1.141813 |          0.291143 |              0.262758 |                0.077986 |        1.650292 |
| 5×LGBM Exp-stretch QP (+DD ctrl)  |       1.141573 |          0.290632 |              0.262247 |                0.077475 |        1.679410 |

**Full Sample (2015–2024) — 2,516 trading days**

| Strategy                           | Sharpe (vs RF) | Ann. Gross Return | Ann. RF Excess Return | Ann. BM Relative Return | IR vs Benchmark |
| ---------------------------------- | -------------: | ----------------: | --------------------: | ----------------------: | --------------: |
| Cap-weight benchmark               |       0.826358 |          0.189037 |              0.172040 |                0.000000 |             N/A |
| Alpha27 Decile L/O                 |       1.149575 |          0.402566 |              0.385569 |                0.213530 |        0.908554 |
| Alpha27 Ind+FF4 Neutral Decile L/O |       0.850058 |          0.234739 |              0.217742 |                0.045702 |        0.297700 |
| 5×LGBM Decile L/O                 |       0.847092 |          0.268798 |              0.251801 |                0.079761 |        0.397443 |
| 5×LGBM Exp-stretch QP             |       0.967489 |          0.230691 |              0.213694 |                0.041654 |        1.134730 |
| 5×LGBM Exp-stretch QP (+DD ctrl)  |       0.966887 |          0.230439 |              0.213442 |                0.041402 |        1.147980 |

| Strategy                                                                            | Signal Source                                                                    | Portfolio Construction        | Color       |
| ----------------------------------------------------------------------------------- | -------------------------------------------------------------------------------- | ----------------------------- | ----------- |
| Cap-weight benchmark                                                                | —                                                                               | 100 stock market-cap weighted | Dark grey   |
| Alpha27 Decile L/O                                                                  | Same equal-weighted signal, top-10% equal-weight                                 | Long-only decile              | Light Blue  |
| Alpha27 Ind+FF4 Neutral Decile L/O                                                  | 27 neutralized average-rank signal, top-10% equal-weight                         | Long-only decile              | Medium blue |
| 5×LGBM Decile L/O                                                                  | Model prediction score, top-10% equal-weight, no QP optimizer                   | Long-only decile              | Light gold  |
| 5×LGBM Exp-stretch QP                                                              | Top-20% exp-stretched signal + FF4 neutralization constraint + L2 regularization | OSQP (from czy_14)            | Crimson     |
| ***[The Final QS Result]***<br />5×LGBM Exp-stretch QP + Drawdown Control | Model prediction score                                                           | QP + monthly drawdown control | Red         |

In `5×LGBM Exp-stretch QP` strategy (the 2nd last), 5 calendar months on the test set still breach the drawdown constraint. Therefore, a drawdown control rule is introduced to meet the remaining requirement.

![1774984200626](image/model_technical_report/1774984200626.png)

> **Drawdown Control Rule:** In each calendar month, compare the cumulative drawdown of the strategy as of day `t-1` with the cumulative drawdown of the cap-weighted benchmark as of day `t-1`. If the strategy’s drawdown exceeds the benchmark by `1 percentage`, the strategy’s position is forced to revert to the benchmark on day `t` and remains so until the end of the month. The strategy’s position is resumed at the beginning of the next month.
>
> E.g., the position on the last 6% trading days of June 2023 is reverted to BM and the QS position is resumed at the beginning of July 2023.

### 2.2 Ablation Study: From Raw Factors to Final QS

The following traces each design decision in sequence — what was changed, why, and what the out-of-sample results reveal.

- **Step 0 — Alpha27 Decile L/O** (raw factor signal, simple top-decile allocation)
  Average-ranks the 27 raw alpha factors cross-sectionally each day; go long the top-10% stocks in equal weight. Purpose: establish a floor — do the GP-discovered factors carry any predictive power at all before neutralisation or ML? This is also to set a rough view of the original factor set's capability.

  Return turns out to be dominated by a small cluster of AI/mega-cap tech stocks; annualised volatility is roughly 1.7× that of the benchmark. The strategy violates the FF4 exposure constraint and the concentration is unsuitable for risk-managed deployment.
- **Step 1 — Alpha27 Ind+FF4 Neutral Decile L/O** *(medium blue line vs. light blue line)*
  This strategy uses the same neutralized factor dataset as the main model's input and serves as the primary baseline for assessing the model's incremental contribution. Before averaging ranks, each factor is residualized against industry dummies and the four FF4 betas. The same top-10% decile allocation is then applied to the residualised ranks.

  The shrinkage of return is within expectation and reveals that most of the raw-factor alpha came from systematic style exposures (especially market-beta and size), not from pure stock selection. Once those exposures are neutralised, the residual idiosyncratic signal is weaker and noisier. This motivates the introduction of ML to extract the non-linear cross-factor interactions that survive neutralisation.
- **Step 2 — 5×LGBM Decile L/O** *(light gold line vs medium blue line)*

  Trains a 5-fold purged LambdaRank ensemble on the neutralised 27-factor features; rank stocks by ensemble prediction score; go long the top-10% in equal weight — identical portfolio construction to Steps 0–1. Purpose: test whether a non-linear model improves signal quality over the plain rank-average.

  The model captures meaningful cross-factor interactions (IR improves over the neutral rank-average on validation), but a simple decile-long construction with no portfolio optimization allows residual factor exposures and idiosyncratic concentration to accumulate. The validation-to-test gap suggests the raw model signal needs risk-aware portfolio construction to become deployable.

  > Worth noting: the same modeling methodology performs very well on raw (non-neutralized) factors, but feeding those raw-factor predictions into the QP optimizer does not yield significantly better returns. This motivated the current framework of applying neutralization upstream, before the model.
  > ![1774990606582](image/model_technical_report/1774990606582.png)
  >
- **Step 3 — 5×LGBM Exp-stretch QP** *(crimson line vs black line)*

  Replaces the equal-weight top-decile with a quadratic programme (OSQP): exponentially stretch the model scores for the top-20% stocks, then solve

  $$
  \max_w\; w^\top \mathrm{sig} - 0.2\,\|w - w^{\mathrm{bm}}\|^2 \quad\text{s.t.}\quad \sum w_i=1,\; 0 \le w_i \le 2w_i^{\mathrm{bm}}+\tfrac{\varepsilon}{n},\; |F^\top(w-w^{\mathrm{bm}})| \le 0.1
  $$

  The FF4 exposure constraint is embedded directly in the optimiser. The L2 penalty on active weights limits tracking error. Purpose: turn the model's ordinal ranking into a risk-controlled, constraint-satisfying portfolio.
  The QP disciplines *how* that signal is translated into weights at the cost of failing to capture the surge in early 2021, which was probably driven by smaller-cap stocks.
  The dramatic IR improvement shows the optimiser eliminates the noise that plagued the naive decile construction, producing much more consistent alpha. The remaining unmet constraint: 1 calendar month on the test set records a monthly excess return below −2%.
- **Step 4 — 5×LGBM Exp-stretch QP (+DD ctrl)** *\[Final QS\] (red line vs. crimson line — nearly identical)*

  This step overlays the drawdown control rule on top of Step 3.

  The drawdown control is a low-cost safety valve: it has negligible impact on annual returns and Sharpe (the affected months are already underperforming), while reliably capping downside relative to the benchmark. The IR improves slightly because switching to the benchmark during the worst days of a bad month mechanically removes the largest negative outliers from the return series.

---

# References

- Stenner, D. (2025). *Kaggle Ubiquant Market Prediction — 2nd Place Solution*. Kaggle Winners Walkthrough. [https://www.youtube.com/watch?v=7ZDdwiBRgT4](https://www.youtube.com/watch?v=7ZDdwiBRgT4)
- de Prado, M. L. (2018). *Advances in Financial Machine Learning*. Wiley. — Chapter 7: Cross-Validation in Finance (Purged K-Fold).
- Burges, C. J. C. (2010). From RankNet to LambdaRank to LambdaMART: An Overview. *Microsoft Research Technical Report*.
- Ke, G., et al. (2017). LightGBM: A Highly Efficient Gradient Boosting Decision Tree. *Advances in Neural Information Processing Systems (NeurIPS)*.
