# Credit-Card-Approval-Prediction

Banks receive a large number of credit card applications. Manually analyzing application information can be time-consuming, which makes machine learning an interesting area of research for credit risk.

This project revisits the original Credit Card Approval Prediction notebook to develop an **explainable historical credit-risk classification system**. The upgraded implementation uses grouped validation, class imbalance handling, model comparison, probability calibration, threshold analysis, feature importance and a local research dashboard. A second study evaluates forecasting from earlier monthly repayment history using a later, group-separated holdout.

The dataset does not contain actual approval decisions or application dates. The two studies examine observed historical delinquency and subsequent recorded delinquency within retrospective monthly history. It is an educational research project and must not be used to make lending decisions.

![Credit Risk Research Dashboard](screenshots/overview.png)

# Consider the data present in the Credit Card Approval dataset file.

The two original CSV files are used in the upgraded project.

| Dataset | Records |
|---|---:|
| Application records | 438,557 |
| Monthly credit records | 1,048,575 |
| Initially matched customer IDs | 36,457 |
| Original notebook matched IDs after profile deduplication | 9,709 |
| Upgraded eligible historical customer IDs | 33,110 |
| Unique normalized model input groups | 8,387 |
| Positive-class customer IDs | 4,291 (12.96%) |

Following is the application attribute-related information:

| Attribute | Description |
|---|---|
| ID | Customer identifier, used only for joining the source files |
| CODE_GENDER | Gender, used only in the subgroup audit |
| FLAG_OWN_CAR | Whether an applicant owns a car |
| FLAG_OWN_REALTY | Whether an applicant owns property |
| CNT_CHILDREN | Number of children |
| AMT_INCOME_TOTAL | Annual income in the dataset's original units |
| NAME_INCOME_TYPE | Income category |
| NAME_EDUCATION_TYPE | Education category |
| NAME_FAMILY_STATUS | Family status |
| NAME_HOUSING_TYPE | Housing category |
| DAYS_BIRTH | Days from birth; converted to age bands for auditing only |
| DAYS_EMPLOYED | Days from employment; converted to nonnegative employment years (positive sentinel values treated as zero recorded tenure) |
| FLAG_MOBIL, FLAG_WORK_PHONE, FLAG_PHONE, FLAG_EMAIL | Contact flags, excluded from predictors |
| OCCUPATION_TYPE | Occupation category; missing values represented as Unknown |
| CNT_FAM_MEMBERS | Number of family members |

The credit record file contains the monthly credit status for a subset of customer IDs.

- ID: Customer identifier.
- MONTHS_BALANCE: Relative month of the credit record.
- STATUS: Credit status for that month.

| Status | Meaning |
|---|---|
| X | No loan for the month |
| C | Paid off that month |
| 0 | 1–29 days past due |
| 1 | 30–59 days past due |
| 2 | 60–89 days past due |
| 3 | 90–119 days past due |
| 4 | 120–149 days past due |
| 5 | 150+ days overdue or bad debt |

The target is class 1 when a customer has at least one observed status from 1 through 5, and class 0 otherwise. Customers whose history contains only X are excluded rather than treated as demonstrated low risk.

# Problem Statement

To evaluate whether the available applicant features contain generalizable information about historical payment delinquency while avoiding overlap between identical profiles in the model's training, validation and test partitions.

## Objective

- Prepare the original credit datasets and construct a transparent historical delinquency target.
- Prevent profile overlap and keep preprocessing inside training folds.
- Compare several machine learning classifiers against a no-skill baseline.
- Evaluate the positive class with precision, recall, F1, average precision and ROC-AUC.
- Explore probability calibration, feature importance and subgroup-level performance.
- Develop a local interactive interface for synthetic profile experiments.

## Project Workflow

```mermaid
flowchart LR
    A[Application CSV] --> C[Validated join and target]
    B[Credit history CSV] --> C
    C --> D[Group identical model profiles]
    D --> E[Train / validation / test]
    E --> F[Grouped CV and tuning]
    F --> G[OOF sigmoid calibration]
    G --> H[Validation threshold]
    H --> I[Independent holdout]
    I --> J[Local research dashboard]
```

## Technologies Used

| Technology | Purpose |
|---|---|
| Python | Model development, evaluation and local application |
| Pandas and NumPy | Data preparation and numerical analysis |
| Scikit-learn | Preprocessing, grouped validation, classifiers, metrics and calibration |
| XGBoost | Gradient boosted tree classifier |
| Joblib | Serialization of the trained model and calibrator |
| HTML, CSS and JavaScript | Custom local research dashboard |
| Jupyter Notebook | Step-by-step analysis and reproducibility |
| unittest | Automated validation |

# Steps Followed for the Project

### 1. Loading and Viewing the Dataset

Loaded the application and monthly credit records and checked the data types, status distribution, missing values, customer identifiers and matching records.

### 2. Data Preparation and Target Engineering

Excluded ambiguous duplicate application identifiers, required at least one observed credit status other than X and joined eligible customers with a binary delinquency label. The upgraded cohort contains 33,110 customer IDs, including 4,291 positive examples.

Unlike the original notebook, identical application profiles are not arbitrarily collapsed into one customer. Instead, identical normalized model features are grouped so that these profiles cannot appear in more than one data partition.

### 3. Feature Engineering and Missing Values

Converted employment days into employment tenure, filled missing occupations with Unknown and selected 11 model inputs. Gender and age are audit-only attributes; customer identifiers, credit outcomes, account length and credit-history information are excluded from the scoring features.

Numerical imputation and scaling, as well as categorical imputation and one-hot encoding, are implemented using scikit-learn pipelines and fitted only on the appropriate training data.

### 4. Grouped Splitting and Model Comparison

Used a seeded stratified group split to reserve an independent test set and a separate validation set. There is no overlap in model-input groups across partitions. Models are tuned through three-fold grouped cross-validation on the training partition.

| Data Partition | Customer IDs | Positive IDs | Unique Groups |
|---|---:|---:|---:|
| Training | 19,867 | 2,576 | 5,024 |
| Validation | 6,622 | 858 | 1,689 |
| Test | 6,621 | 857 | 1,674 |

Class weighting is used with logistic regression, random forest and XGBoost. KNN is retained as an unweighted distance-based comparison. Average precision (AP) is the model-selection metric because the positive class is imbalanced.

| Model | Grouped CV AP | Test AP | Test ROC-AUC |
|---|---:|---:|---:|
| Dummy classifier | 0.1297 | 0.1294 | 0.5000 |
| Logistic regression | 0.1373 | 0.1374 | 0.5118 |
| K-nearest neighbors | 0.1280 | 0.1313 | 0.5091 |
| Random forest | 0.1340 | 0.1295 | 0.4975 |
| XGBoost | **0.1398** | 0.1307 | 0.5004 |

XGBoost was selected using CV AP, not test performance. The test AP and ROC-AUC in this table describe the raw candidate model predictions. Although logistic regression has higher holdout AP, the champion is not changed after viewing test results.

### 5. Probability Calibration and Threshold Analysis

Fitted a sigmoid calibrator on out-of-fold training predictions, using the log-odds of the raw model probability. Chose the classification threshold by maximizing positive-class F1 on the separate validation partition.

| Metric | Result |
|---|---:|
| Selected threshold | 0.1279 |
| Validation F1 | 0.2337 |
| Test average precision | 0.1307 |
| Test ROC-AUC | 0.5004 |
| Test precision | 12.45% |
| Test recall | 66.28% |
| Test F1 | 0.2097 |
| Test accuracy | 35.33% |
| Balanced accuracy | 48.50% |
| Raw test Brier score | 0.2422 |
| Calibrated test Brier score | 0.1127 |

| Confusion Matrix | Predicted Negative | Predicted Positive |
|---|---:|---:|
| Actual Negative | 1,771 | 3,993 |
| Actual Positive | 289 | 568 |

The selected threshold identifies 568 of 857 positive records but incorrectly flags 3,993 negative records. Higher recall alone does not make the classifier useful.

![Model Performance](screenshots/performance.png)

### 6. Model Explainability

Implemented global permutation importance on the held-out set using three repeats and average precision as the scoring metric.

Occupation and employment tenure have the largest positive permutation importances, but the changes are small in absolute terms. The local profile lab also shows score differences when each input is replaced individually with its training median or mode. These are sensitivity experiments, not SHAP values or causal effects.

![Global Feature Importance](screenshots/explainability.png)

### 7. Fairness Audit

Calculated subgroup sample counts, positive counts, recall, false-positive rates and flag rates by gender and age band using the held-out test data. Small groups are marked when fewer than 30 positives or negatives are observed.

The audit shows substantial differences in subgroup error rates even though gender and age are excluded from the model. The results are descriptive; they do not establish fairness, legal compliance or discrimination.

![Fairness Audit](screenshots/fairness.png)

### 8. Local Research Dashboard

Developed creditrisk., a custom blue financial research interface with a geometric credit-card logo and text-only navigation, an overview, repayment forecast study, synthetic applicant lab, performance charts, explanation view and fairness audit. The application loads saved model and evaluation artifacts and runs only on a local loopback address.

The following screenshot shows a synthetic profile analyzed by the actual trained model. The example score is a historical-label proxy, not an individual eligibility determination.

![Local Profile Lab](screenshots/profile_lab.png)

### 9. Repayment History Forecasting

The applicant-only study established weak discrimination. To investigate whether prior behavior provides more information, a second prediction task uses six consecutive earlier monthly credit statuses to forecast whether a 30+ day delinquency is recorded during the following six months.

The original profile-group partitions are reused to keep customer groups separate. Training histories cover months −18 through −13, with training outcomes during −12 through −7. Validation and test histories cover −12 through −7, with subsequent outcomes during −6 through −1. Only complete 12-month records with at least one observed credit status in the history period are included. Months with no recorded loan remain valid observations; the target captures recorded delinquency rather than an unobserved latent risk. Age and gender are audit-only. No application attributes enter the forecasting model.

| Partition | Customers | Positive |
|---|---:|---:|
| Training | 7,770 | 274 |
| Validation | 2,914 | 111 |
| Independent test | 2,901 | 109 |

Engineered features include status counts, prior 30+ and 60+ day delinquency counts, maximum severity and the ordered sequence of six monthly statuses. Three-fold grouped training cross-validation compares a dummy baseline, Logistic Regression, Random Forest and XGBoost. XGBoost achieved the highest CV AP (0.4594), so its calibrated score and validation-selected threshold were frozen before evaluating the later test set.

| Model | CV AP | Test AP | Test ROC-AUC |
|---|---:|---:|---:|
| Dummy classifier | 0.0353 | 0.0376 | 0.5000 |
| Previous 30+ day count rule | — | 0.3384 | 0.7454 |
| Logistic regression | 0.4498 | 0.4714 | 0.9194 |
| Random forest | 0.4577 | 0.4390 | 0.9240 |
| XGBoost | 0.4594 | 0.4547 | 0.9242 |

| Independent XGBoost metric | Result |
|---|---:|
| ROC-AUC | 0.9242 |
| Average precision | 0.4547 |
| Precision | 58.33% |
| Recall | 44.95% |
| F1 score | 0.5078 |
| Balanced accuracy | 71.85% |
| Accuracy | 96.73% |
| Calibrated Brier score | 0.02523 |
| Raw Brier score | 0.02523 |
| Training-prevalence constant Brier score | 0.03617 |
| Validation-selected threshold | 28.27% |

The model achieves approximately 12.1 times the dummy baseline average precision and 34.4% higher average precision than the prior-delinquency-count rule on the same holdout. It detected 49 of 109 positive cases, produced 35 false positives and missed 60 positive cases. Accuracy alone is misleading because only 3.76% of test customers have a positive outcome. Calibration changed Brier score only slightly; the model's calibrated Brier score is lower than the training-prevalence constant baseline.

Training search durations and a 30-call synthetic inference benchmark are recorded in `artifacts/forecast_evaluation.json`. Timing is hardware-dependent. Permutation importance and subgroup metrics are also recorded, with small groups flagged. Logistic Regression has higher test AP, but the champion remains the model selected before observing test outcomes.

The forecast study provides a separate six-month synthetic history simulator and evaluation charts. This retrospective complete-history cohort cannot establish that the method is appropriate for new applicants, future unseen calendar periods, or real lending decisions.

![Repayment History Forecasting](screenshots/forecast.png)

# Conclusion

Performed and compared five machine learning classification algorithms with leakage-controlled, grouped evaluation.

XGBoost achieved the highest grouped cross-validation average precision (0.1398), but the independent test ROC-AUC of 0.5004 is approximately random discrimination. The test average precision of 0.1307 is also close to the test positive-class prevalence of 0.1294. Calibration reduced the Brier score, but it did not establish reliable ranking ability; the calibrated Brier score is close to that of a constant-prevalence predictor.

The upgraded project demonstrates reproducible data preparation, realistic model validation, calibration, explainability and transparent reporting of limitations rather than claiming that the dataset supports a successful credit approval model. Actual approval labels and application dates are unavailable. The second study provides evidence of forecasting within the recorded repayment history, with ROC-AUC 0.9242 and AP 0.4547 on the separate later-period holdout. The two tasks use different targets and should not be compared as a direct model-performance improvement.

## Run the Project Locally

Python 3.12 is recommended. From the repository root:

```bash
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows PowerShell
.venv\Scripts\Activate.ps1
```

```bash
# macOS / Linux
source .venv/bin/activate
```

Use Python 3.12. Install dependencies and run the existing artifacts:

```bash
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python app.py
```

Open [http://127.0.0.1:8000](http://127.0.0.1:8000). The provided artifacts can be used directly with the pinned package versions without retraining. XGBoost trees are stored in its portable UBJSON format inside the Joblib bundle to avoid platform-specific memory snapshots. To regenerate the artifacts, run `python -m creditrisk.train` and `python -m creditrisk.forecast`. Only load the trusted artifact included in this repository.

To run the notebook interactively, install JupyterLab (`python -m pip install jupyterlab`) and open `CreditRiskResearch.ipynb` or `CreditRiskForecasting.ipynb` from the repository root.

## Files for GitHub

| File or Folder | Purpose |
|---|---|
| CreditCardApprovalPredictor.ipynb | Original notebook (preserved) |
| CreditRiskResearch.ipynb | Upgraded step-by-step research notebook with executed code-cell outputs |
| CreditRiskForecasting.ipynb | Executed repayment-history forecasting notebook |
| application_record.csv | Original application dataset |
| credit_record.csv | Original monthly credit history dataset |
| creditrisk/data.py | Data preparation, target construction and grouping |
| creditrisk/train.py | Grouped model training, calibration and evaluation |
| creditrisk/forecast.py | Six-month chronological forecasting, calibration and evaluation |
| creditrisk/model_io.py | Portable serialization of the trained XGBoost model |
| app.py | Local-only inference and report HTTP server |
| static/ | Custom dashboard interface |
| artifacts/evaluation.json | Actual generated evaluation and input schema |
| artifacts/model.joblib | Applicant-only trained model, calibration and threshold |
| artifacts/forecast_model.joblib | Trained repayment-history model |
| artifacts/forecast_evaluation.json | Forecast evaluation results and timing |
| tests/test_creditrisk.py | Data, split, report and prediction unit tests |
| tests/test_forecast.py | Chronological separation, feature and inference tests |
| screenshots/ | Actual local browser screenshots |
| requirements.txt | Pinned runtime dependencies |
| README.md | Project documentation |

## Verification

- Original data counts and eligibility rules verified against both CSV files.
- Seven original research and six forecasting notebook code cells executed sequentially and outputs saved.
- Ten automated tests passed, including group overlap, chronology, independent report reproduction and prediction validation.
- Local HTTP endpoints verified with valid and invalid synthetic profiles.
- All six dashboard views tested in Chromium, including both synthetic simulations, invalid input rejection, reset and mobile viewport; no JavaScript errors detected.
- Screenshots captured from the running local application, not generated design previews.

No live deployment has been made.
