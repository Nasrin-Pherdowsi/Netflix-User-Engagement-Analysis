# 🎬 Netflix User Engagement & Churn Analysis

## 📌 Overview

This project is an end-to-end analytics case study focused on understanding user engagement and customer churn for a subscription-based streaming platform. It combines data analysis, product analytics, business intelligence, and data science concepts to transform raw user data into actionable business insights.

The project follows a business-first approach where every analysis begins with a product question, is supported by statistical reasoning, implemented using NumPy, and concludes with data-driven recommendations.

---

## 🎯 Business Problem

This project investigates user engagement and churn by addressing real-world business problems commonly faced by streaming platforms such as Netflix.

### 📈 Product Analytics

- Which factors increase or decrease user engagement?
- Which user segments spend the most time watching content?
- Does recommendation click rate translate into higher watch time?
- Which subscription plans drive stronger engagement?
- How do viewing habits differ across devices, regions, genders, and time of day?
- Which user behaviors indicate an increased risk of churn?
- What product improvements can improve user retention?

### 📊 Data Analytics

- Measure key engagement KPIs such as average watch time, session count, watch frequency, and recommendation click rate.
- Identify trends and patterns across customer demographics.
- Compare user behavior across regions, subscription plans, genres, and devices.
- Perform exploratory data analysis (EDA) to uncover hidden insights.
- Validate data quality through missing value detection, duplicate identification, and consistency checks.

### 🤖 Data Science

- Identify the variables most strongly associated with user engagement.
- Discover behavioral patterns that distinguish churned and retained users.
- Engineer meaningful analytical features for predictive modeling.
- Prepare clean, validated data suitable for machine learning workflows.
- Build a foundation for churn prediction and customer segmentation models.

> 🌟 The objective of this project is to transform raw user activity data into actionable business insights that support product decisions, customer retention strategies, and data-driven decision making.

---

## 🚀 Key Objectives

* **Analyze** user engagement across different customer segments.
* **Identify** behavioral patterns associated with customer churn.
* **Evaluate** the impact of recommendations, subscriptions, devices, and demographics on user engagement.
* **Generate** business insights and actionable recommendations.
* **Build** a professional analytics workflow using NumPy from data ingestion to business interpretation.

---

## 🔍 Methodology - The Science behind the Analysis
This analysis is built on a structured dataset containing user demographics, subscription information, viewing behavior, recommendation interactions, account activity, and churn status. These attributes provide a comprehensive view of how users engage with the platform and enable the exploration of factors that influence customer retention.

The project follows a systematic analytics workflow beginning with data ingestion and validation to ensure data quality before any analysis is performed. The dataset is then prepared for exploration, where user behavior, engagement patterns, subscription trends, and churn indicators are examined using statistical analysis and business-driven KPIs.

All data manipulation and numerical computation are performed using **NumPy**, emphasizing efficient vectorized operations and a strong understanding of analytical fundamentals. **Matplotlib** is used to create visualizations that communicate trends and insights effectively. As the project progresses, statistical techniques and machine learning models will be implemented to explain user behavior, predict churn, and generate actionable business recommendations.

---

## 🛠️ Tech Stack

* **Core Language:** Python
* **Data Manipulation:** NumPy
* **Data Visualization:** Matplotlib (upcoming)

> 💡 **Project Philosophy:** This project is built primarily using **NumPy** to develop a strong understanding of efficient numerical computing, vectorized operations, and the analytical foundations that underpin modern data science libraries. Higher-level libraries will be introduced only when they provide clear advantages for specific analytical tasks.

---

## Dataset

This project uses the **Netflix User Behavioral Churn Dataset**, a synthetic dataset designed for product analytics, customer engagement analysis, churn prediction, and business intelligence.

- **Dataset Name:** Netflix User Behavioral Churn Dataset
- **Records:** 50,000
- **Features:** 20
- **Source:** [Kaggle - Netflix User Behavioral Churn Dataset](https://www.kaggle.com/datasets/husainsaeed/netflix-user-behavioral-churn-dataset)

> **Note:** This is a synthetic dataset created for educational and portfolio purposes. The project includes data validation, preprocessing, exploratory data analysis, product analytics, statistical analysis, and machine learning workflows.

---

## 📊 Current Progress

* ✅ Project Architecture
* ✅ Data Ingestion
* ✅ Data Validation
* ✅ Data Preprocessing
* ✅ Churn Association Analysis

---

## 🧹 Data Preprocessing

Implemented in `src/preprocessing/preprocess.py` using NumPy only:

* **Data types:** string columns are Unicode arrays, numeric columns are `int64`, and `churned` is `int8`.
* **Missing values:** numeric columns are imputed with the median; categorical columns with the mode; rows missing the churn target are dropped (none in this dataset).
* **Duplicates:** duplicate `user_id` rows are removed, keeping the first occurrence. One duplicated ID (`N00007`, two conflicting records) was dropped, leaving **49,999 users**.
* **Target encoding:** `churned` is encoded as `0` (retained) and `1` (churned).
* **Result:** no missing values needed imputation; churn is already balanced around 21% overall.

---

## 🔬 Churn Association Analysis

Three questions were fixed before looking at results:

1. Does churn differ by **subscription plan**?
2. Does churn differ by **primary device**?
3. Does churn differ by **recommendation click rate band**? (Low 0–24, Medium 25–49, High 50–74, Very high 75–100)

**Decision rules fixed before looking at results:**

* Smallest difference worth acting on: **2 percentage points**
* Minimum group size: **1,000 users**
* Significance level: **α = 0.05**, after **Holm correction** across all 11 one-vs-rest tests

**Methods (NumPy only, `src/analysis/stats.py`):**

* Each group is compared with all other users (group churn rate minus rest).
* **95% bootstrap interval:** resample each group with replacement 10,000 times and take the middle 95%.
* **Permutation test:** shuffle group labels 10,000 times and count two-sided gaps at least as large as observed (p = (extreme + 1) / (10,001)).
* **Holm correction:** step-down adjustment of raw p-values across the 11 tests.
* **Function checks:** synthetic tests in `tests/test_stats.py` cover no-difference data, a known large difference, both directions, and Holm adjustment. Run with `python -m unittest discover -s tests -t .`.

### Summary table

| Question | Group | Users | Churned | Churn rate | Diff vs rest (pp) | 95% CI (pp) | Holm p | Decision |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Plan | Basic | 18,999 | 6,529 | 34.36% | +21.56 | [+20.78, +22.33] | 0.0011 | Act: higher churn |
| Plan | Standard | 18,000 | 3,097 | 17.21% | −5.93 | [−6.64, −5.22] | 0.0011 | Act: lower churn |
| Plan | Premium | 13,000 | 874 | 6.72% | −19.29 | [−19.91, −18.67] | 0.0011 | Act: lower churn |
| Device | Laptop | 7,000 | 1,871 | 26.73% | +6.66 | [+5.56, +7.76] | 0.0011 | Act: higher churn |
| Device | Mobile | 15,000 | 4,502 | 30.01% | +12.88 | [+12.06, +13.71] | 0.0011 | Act: higher churn |
| Device | Smart TV | 23,999 | 3,066 | 12.78% | −15.82 | [−16.52, −15.11] | 0.0011 | Act: lower churn |
| Device | Tablet | 4,000 | 1,061 | 26.52% | +6.00 | [+4.62, +7.45] | 0.0011 | Act: higher churn |
| Click rate | Low (0–24) | 12,536 | 4,789 | 38.20% | +22.96 | [+22.02, +23.89] | 0.0011 | Act: higher churn |
| Click rate | Medium (25–49) | 23,402 | 4,331 | 18.51% | −4.69 | [−5.42, −3.98] | 0.0011 | Act: lower churn |
| Click rate | High (50–74) | 11,908 | 1,266 | 10.63% | −13.61 | [−14.30, −12.91] | 0.0011 | Act: lower churn |
| Click rate | Very high (75–100) | 2,153 | 114 | 5.29% | −16.41 | [−17.42, −15.38] | 0.0011 | Act: lower churn |

*Note: with 10,000 permutations the smallest possible raw p-value is 0.0001, giving a Holm-adjusted floor of 0.0011. All tests sit at this floor.*

### Differences with 95% bootstrap intervals

![Churn differences by group with 95% bootstrap intervals](figures/churn_differences.png)

### Conclusions

* **Subscription plan:** Churn differs sharply by plan. Basic churns at **34.4%** (+21.6 pp vs rest), Standard at **17.2%** (−5.9 pp), and Premium at **6.7%** (−19.3 pp). All differences are significant, exceed the 2 pp threshold, and have intervals far from zero. Plain decision: prioritise retention offers around the Basic plan and study what drives the plan gap.
* **Primary device:** Churn differs by primary device. Mobile (**30.0%**, +12.9 pp vs rest) and Laptop (**26.7%**, +6.7 pp) and Tablet (**26.5%**, +6.0 pp) run above the rest, while Smart TV (**12.8%**, −15.8 pp) runs well below. All differences pass both the significance and 2 pp thresholds. Plain decision: investigate mobile/laptop onboarding and engagement, and learn from Smart TV behaviour.
* **Recommendation click rate:** Churn falls steadily as the click-rate band rises, from **38.2%** in Low (+23.0 pp vs rest) to **5.3%** in Very high (−16.4 pp). Every band's difference is significant, well above 2 pp, and the intervals exclude zero. Plain decision: low recommendation click rate is a strong churn-risk marker and a sensible target for recommender experiments, though it may also reflect broader disengagement.

**These findings show association, not cause.** Plan, device, and click-rate band are observational and likely entangled with each other and with unmeasured user behaviour; they do not prove that changing a plan or device would change churn.

---

## 🎯 Purpose

This repository is designed as a portfolio project demonstrating practical skills in **Data Analysis, Product Analytics, Business Intelligence, and Data Science** through an end-to-end business case study.
