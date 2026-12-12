# Employee Sentiment Analysis & Engagement Modeling

## Project Overview
An end-to-end NLP and statistical analysis pipeline evaluating employee sentiment, monthly engagement scores, employee rankings, rolling 30-day flight risk, and linear regression trend forecasting across **2,191 employee emails** (`2010-01` to `2011-12`).

## Summary of Key Findings

### 1. Sentiment Distribution (Tasks 1 & 2)
* **Neutral:** 1,648 emails (**75.22%**) — score `0`
* **Positive:** 446 emails (**20.36%**) — score `+1`
* **Negative:** 97 emails (**4.43%**) — score `-1`

### 2. Top Three Positive & Negative Employees (Tasks 3 & 4)
*(Full month-by-month rankings for all 24 months are stored in `data/monthly_rankings.csv` and `sentiment_analysis.ipynb`.)*

**Top Three Positive Employees (Cumulative 24-Month Score):**
1. **johnny.palmer@enron.com** — Cumulative Score: **+49** (Avg: +2.04/mo)
2. **lydia.delgado@enron.com** — Cumulative Score: **+49** (Avg: +2.04/mo)
3. **sally.beck@enron.com** — Cumulative Score: **+46** (Avg: +1.92/mo)

**Lowest Three Employees (Lowest Cumulative 24-Month Score):**
1. **rhonda.denton@enron.com** — Cumulative Score: **+17** (Avg: +0.71/mo)
2. **kayne.coulter@enron.com** — Cumulative Score: **+22** (Avg: +0.92/mo)
3. **john.arnold@enron.com** — Cumulative Score: **+23** (Avg: +0.96/mo)

### 3. Flight Risk Employees (Task 5)
* **Flagged Flight Risk Employees (>= 4 negative emails in any rolling 30-day window):** **None (0 employees)**.
* Across all 97 negative messages, negative communications are dispersed across the 24-month timeline rather than clustered into acute 30-day spikes.

### 4. Predictive Modeling & Recommendations (Task 6)
* **Model Performance (Temporal Split — Train: 2010, Test: 2011):** Test **MAE = 1.121**, **RMSE = 1.491**, **R2 = 0.301**.
* **Key Driver:** Monthly email frequency (`msg_count`) is the strongest positive driver of monthly sentiment scores.
* **Actionable Recommendations:**
  1. **Monitor Communication Drop-offs:** Use sudden drops in an employee's monthly email activity as an early check-in trigger.
  2. **Maintain Rolling 30-Day Alerts:** Keep automated rolling 30-day negative sentiment monitoring active in HR analytics.
  3. **Recognize High-Engagement Champions:** Leverage top positive communicators (`johnny.palmer@enron.com`, `lydia.delgado@enron.com`, `sally.beck@enron.com`) as peer mentors.

## How to Reproduce
```bash
pip install -r requirements.txt
python3 src/01_label_sentiment.py
python3 src/02_eda_scoring_ranking_risk.py
python3 src/03_modeling_and_deliverables.py
```
