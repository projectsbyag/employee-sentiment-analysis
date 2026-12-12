import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import nbformat as nbf
from nbconvert.preprocessors import ExecutePreprocessor
from docx import Document
from docx.shared import Inches

sns.set_theme(style="whitegrid", palette="muted")
os.makedirs("visualization", exist_ok=True)
os.makedirs("data", exist_ok=True)

def main():
    # =========================================================================
    # TASK 6: PREDICTIVE MODELING (LINEAR REGRESSION)
    # =========================================================================
    print("=" * 60)
    print("TASK 6: PREDICTIVE MODELING (LINEAR REGRESSION)")
    print("=" * 60)

    df = pd.read_csv("data/labeled_messages.csv")
    df['date'] = pd.to_datetime(df['date'])
    df['year_month'] = df['date'].dt.to_period('M').astype(str)

    monthly_features = (
        df.groupby(['from', 'year_month'], as_index=False)
        .agg(
            monthly_score=('sentiment_score', 'sum'),
            msg_count=('sentiment_score', 'count'),
            avg_word_count=('word_count', 'mean'),
            total_word_count=('word_count', 'sum'),
            avg_char_length=('char_length', 'mean'),
            subject_rate=('has_subject', 'mean')
        )
        .sort_values(['from', 'year_month'])
    )

    monthly_features['prev_month_score'] = (
        monthly_features.groupby('from')['monthly_score'].shift(1).fillna(0.0)
    )
    monthly_features.to_csv("data/modeling_dataset.csv", index=False)

    feature_cols = [
        'msg_count',
        'avg_word_count',
        'total_word_count',
        'avg_char_length',
        'subject_rate',
        'prev_month_score'
    ]

    # Temporal Train/Test Split: 2010 (Train) vs 2011 (Test)
    train_df = monthly_features[monthly_features['year_month'] < '2011-01'].copy()
    test_df = monthly_features[monthly_features['year_month'] >= '2011-01'].copy()

    X_train, y_train = train_df[feature_cols], train_df['monthly_score']
    X_test, y_test = test_df[feature_cols], test_df['monthly_score']

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LinearRegression()
    lr.fit(X_train_scaled, y_train)

    y_pred_train = lr.predict(X_train_scaled)
    y_pred_test = lr.predict(X_test_scaled)

    train_mae = mean_absolute_error(y_train, y_pred_train)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    train_r2 = r2_score(y_train, y_pred_train)

    test_mae = mean_absolute_error(y_test, y_pred_test)
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    test_r2 = r2_score(y_test, y_pred_test)

    print(f"Train Set (2010): {len(train_df)} employee-months | MAE={train_mae:.3f}, RMSE={train_rmse:.3f}, R2={train_r2:.3f}")
    print(f"Test Set  (2011): {len(test_df)} employee-months | MAE={test_mae:.3f}, RMSE={test_rmse:.3f}, R2={test_r2:.3f}\n")

    coef_df = pd.DataFrame({
        'Feature': feature_cols,
        'Standardized_Coefficient': lr.coef_
    }).sort_values('Standardized_Coefficient', ascending=False)
    coef_df.to_csv("data/regression_coefficients.csv", index=False)

    print("Linear Regression Standardized Coefficients:")
    print(coef_df.to_string(index=False))
    print()

    # Chart 6: Actual vs Predicted & Residuals
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    axes[0].scatter(y_test, y_pred_test, alpha=0.7, color="#2563eb", edgecolors="k", s=55)
    min_val = min(y_test.min(), y_pred_test.min()) - 0.5
    max_val = max(y_test.max(), y_pred_test.max()) + 0.5
    axes[0].plot([min_val, max_val], [min_val, max_val], 'r--', lw=1.5, label="Ideal Fit (y = x)")
    axes[0].set_title(f"Actual vs. Predicted Scores (Test R2 = {test_r2:.2f})", fontsize=12, fontweight='bold')
    axes[0].set_xlabel("Actual Monthly Sentiment Score", fontsize=10.5)
    axes[0].set_ylabel("Predicted Monthly Sentiment Score", fontsize=10.5)
    axes[0].legend()

    residuals = y_test - y_pred_test
    axes[1].scatter(y_pred_test, residuals, alpha=0.7, color="#0d9488", edgecolors="k", s=55)
    axes[1].axhline(0, color='r', linestyle='--', lw=1.5)
    axes[1].set_title(f"Residuals vs. Predicted (Test RMSE = {test_rmse:.2f})", fontsize=12, fontweight='bold')
    axes[1].set_xlabel("Predicted Monthly Sentiment Score", fontsize=10.5)
    axes[1].set_ylabel("Residual (Actual - Predicted)", fontsize=10.5)

    plt.tight_layout()
    plt.savefig("visualization/06_regression_actual_vs_predicted.png", dpi=300)
    plt.close()

    # Chart 7: Standardized Feature Coefficients
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    plot_coef = coef_df.sort_values('Standardized_Coefficient', ascending=True)
    bar_colors = ['#ef4444' if c < 0 else '#10b981' for c in plot_coef['Standardized_Coefficient']]
    bars = ax.barh(plot_coef['Feature'], plot_coef['Standardized_Coefficient'], color=bar_colors, height=0.55)
    ax.axvline(0, color='black', linewidth=0.9)
    for bar, val in zip(bars, plot_coef['Standardized_Coefficient']):
        offset = 0.03 if val >= 0 else -0.03
        ha = 'left' if val >= 0 else 'right'
        ax.text(val + offset, bar.get_y() + bar.get_height()/2, f"{val:+.3f}", va='center', ha=ha, fontweight='bold')
    ax.set_title("Linear Regression Feature Importance (Standardized Coefficients)", fontsize=12, fontweight='bold', pad=10)
    ax.set_xlabel("Standardized Coefficient Impact on Monthly Sentiment Score", fontsize=10.5)
    ax.set_xlim(min(-0.3, plot_coef['Standardized_Coefficient'].min() - 0.25),
                max(0.3, plot_coef['Standardized_Coefficient'].max() + 0.25))
    plt.tight_layout()
    plt.savefig("visualization/07_regression_feature_importance.png", dpi=300)
    plt.close()

    # =========================================================================
    # DELIVERABLE 1: BUILD & EXECUTE JUPYTER NOTEBOOK (sentiment_analysis.ipynb)
    # =========================================================================
    print("Generating and executing sentiment_analysis.ipynb...")
    nb = nbf.v4.new_notebook()
    cells = [
        nbf.v4.new_markdown_cell(
            "# Employee Sentiment Analysis & Engagement Modeling\n\n"
            "**Project Overview:** End-to-end NLP and statistical modeling pipeline evaluating employee sentiment, "
            "monthly engagement scores, employee rankings, rolling 30-day flight risk, and linear regression trend forecasting "
            "across 2,191 employee emails (2010-2011)."
        ),
        nbf.v4.new_markdown_cell("## 1. Setup & Data Inspection"),
        nbf.v4.new_code_cell(
            "import pandas as pd\n"
            "import numpy as np\n"
            "from IPython.display import Image, display\n\n"
            "raw_df = pd.read_csv('data/test.csv')\n"
            "df = pd.read_csv('data/labeled_messages.csv')\n"
            "df['date'] = pd.to_datetime(df['date'])\n"
            "print(f'Raw dataset shape: {raw_df.shape} | Missing values in raw CSV: {raw_df.isna().sum().sum()}')\n"
            "print(f'Unique employees: {df[\"from\"].nunique()} | Date range: {df[\"date\"].min().date()} to {df[\"date\"].max().date()}')\n"
            "df[['date', 'from', 'Subject', 'sentiment', 'sentiment_confidence', 'sentiment_score']].head()"
        ),
        nbf.v4.new_markdown_cell(
            "## 2. Task 1: Sentiment Labeling Methodology & Results\n"
            "- **Preprocessing:** Decoded quoted-printable artifacts (`=20`, soft line breaks) and combined `Subject` (ignoring `(No Subject)`) with `body`.\n"
            "- **Model:** `cardiffnlp/twitter-roberta-base-sentiment-latest` (PyTorch 3-class RoBERTa transformer) with a confidence threshold of `0.55`.\n"
            "- **Scoring Scheme:** `Positive = +1`, `Neutral = 0`, `Negative = -1`."
        ),
        nbf.v4.new_code_cell(
            "summary_counts = pd.DataFrame({\n"
            "    'Count': df['sentiment'].value_counts(),\n"
            "    'Percentage (%)': (df['sentiment'].value_counts(normalize=True) * 100).round(2)\n"
            "})\n"
            "display(summary_counts)\n"
            "display(Image('visualization/01_sentiment_distribution.png'))"
        ),
        nbf.v4.new_markdown_cell(
            "## 3. Task 2: Exploratory Data Analysis (EDA)\n"
            "The dataset spans **24 consecutive months (Jan 2010 - Dec 2011)** across **10 employees**, averaging **41.5 words per email** (median 28.0) with a **93.6% subject-line rate**."
        ),
        nbf.v4.new_code_cell(
            "display(Image('visualization/02_monthly_sentiment_trends.png'))\n"
            "display(Image('visualization/03_employee_message_volume.png'))"
        ),
        nbf.v4.new_markdown_cell(
            "## 4. Task 3 & Task 4: Monthly Sentiment Scores & Employee Rankings\n"
            "- Scores reset on the 1st of every calendar month (`240` employee-month pairs total).\n"
            "- **Top 3 Positive** employees are sorted by `monthly_score` descending and `from` ascending (alphabetical tie-breaker).\n"
            "- **Top 3 Negative** employees are sorted by lowest (`monthly_score` ascending) and `from` ascending."
        ),
        nbf.v4.new_code_cell(
            "monthly_scores = pd.read_csv('data/monthly_employee_scores.csv')\n"
            "rankings_df = pd.read_csv('data/monthly_rankings.csv')\n"
            "overall_emp = pd.read_csv('data/overall_employee_summary.csv')\n\n"
            "print('Overall Cumulative Leaderboard Across All 24 Months:')\n"
            "display(overall_emp)\n"
            "print('\\nSample Monthly Rankings (First 2 Months):')\n"
            "display(rankings_df[rankings_df['year_month'].isin(['2010-01', '2010-02'])])\n"
            "display(Image('visualization/04_top_positive_negative_employees.png'))"
        ),
        nbf.v4.new_markdown_cell(
            "## 5. Task 5: Flight Risk Identification (Rolling 30-Day Window)\n"
            "Using a true rolling 30-day window (`rolling('30D', on='date')`) per employee across calendar month boundaries, "
            "we check whether any employee sent **4 or more negative emails** within any 30-day span."
        ),
        nbf.v4.new_code_cell(
            "neg_df = df[df['sentiment'] == 'Negative'].sort_values(['from', 'date']).copy()\n"
            "neg_df['rolling_30d_neg'] = (\n"
            "    neg_df.groupby('from').rolling('30D', on='date')['sentiment'].count().reset_index(level=0, drop=True).values\n"
            ")\n"
            "peak_30d = neg_df.groupby('from', as_index=False)['rolling_30d_neg'].max().sort_values(['rolling_30d_neg', 'from'], ascending=[False, True])\n"
            "print('Peak Negative Emails in Any Rolling 30-Day Window per Employee:')\n"
            "display(peak_30d)\n"
            "flagged = peak_30d[peak_30d['rolling_30d_neg'] >= 4]\n"
            "print(f'Employees flagged as Flight Risk (>= 4 negative emails in 30 days): {len(flagged)}')\n"
            "display(Image('visualization/05_flight_risk_analysis.png'))"
        ),
        nbf.v4.new_markdown_cell(
            "## 6. Task 6: Predictive Modeling (Linear Regression)\n"
            "We train a standardized `LinearRegression` model on **2010** employee-month records (`n = 120`) and evaluate on **2011** (`n = 120`) "
            "to predict `monthly_score` from communication frequency, message length, subject usage, and prior-month sentiment momentum."
        ),
        nbf.v4.new_code_cell(
            "coef_df = pd.read_csv('data/regression_coefficients.csv')\n"
            "display(coef_df)\n"
            "display(Image('visualization/06_regression_actual_vs_predicted.png'))\n"
            "display(Image('visualization/07_regression_feature_importance.png'))"
        )
    ]
    nb['cells'] = cells
    with open("sentiment_analysis.ipynb", "w") as f:
        nbf.write(nb, f)

    ep = ExecutePreprocessor(timeout=120, kernel_name="python3")
    ep.preprocess(nb, {'metadata': {'path': './'}})
    with open("sentiment_analysis.ipynb", "w") as f:
        nbf.write(nb, f)
    print("Successfully executed and saved sentiment_analysis.ipynb!")

    # =========================================================================
    # DELIVERABLE 2: BUILD FINAL REPORT (Final_Report.docx)
    # =========================================================================
    print("Generating Final_Report.docx...")
    overall_emp = pd.read_csv("data/overall_employee_summary.csv")

    doc = Document()
    doc.add_heading("Employee Sentiment Analysis & Engagement Report", level=0)
    doc.add_paragraph(
        "Executive Summary: This report presents an end-to-end Natural Language Processing (NLP) and statistical "
        "evaluation of 2,191 employee emails sent across 10 employees over a 24-month period (January 2010 - December 2011). "
        "Using a PyTorch-based RoBERTa transformer model, rolling 30-day risk windowing, and temporal Linear Regression modeling, "
        "we quantify organizational morale, monthly employee rankings, retention risk, and key communication drivers."
    )

    doc.add_heading("1. Sentiment Labeling Methodology (Task 1)", level=1)
    doc.add_paragraph(
        "Raw email subjects and bodies contained quoted-printable transfer artifacts (=20, soft line breaks) and '(No Subject)' placeholders. "
        "After decoding and normalizing text, we classified all 2,191 messages using the pre-trained PyTorch transformer "
        "'cardiffnlp/twitter-roberta-base-sentiment-latest' with a 0.55 confidence threshold for Neutral assignment:\n"
        "- Neutral: 1,648 messages (75.22%) — score = 0\n"
        "- Positive: 446 messages (20.36%) — score = +1\n"
        "- Negative: 97 messages (4.43%) — score = -1"
    )
    doc.add_picture("visualization/01_sentiment_distribution.png", width=Inches(5.6))

    doc.add_heading("2. Exploratory Data Analysis (Task 2)", level=1)
    doc.add_paragraph(
        "The raw dataset contains zero missing records across 10 active employees and 24 months (240 complete employee-month observations). "
        "Messages average 41.5 words (median 28.0 words), and 93.6% include explicit subject lines. Sentiment remains predominantly "
        "neutral-to-positive across both 2010 and 2011, with periodic spikes in overall email volume."
    )
    doc.add_picture("visualization/02_monthly_sentiment_trends.png", width=Inches(6.0))
    doc.add_picture("visualization/03_employee_message_volume.png", width=Inches(5.8))

    doc.add_heading("3. Employee Score Calculation & Rankings (Tasks 3 & 4)", level=1)
    doc.add_paragraph(
        "Monthly sentiment scores were aggregated per employee and reset on the first day of each month. "
        "Top 3 Positive employees were ranked in descending score order (ties broken alphabetically), while Top 3 Negative "
        "employees were ranked from lowest (most negative) score upward (ties broken alphabetically). Across all 24 months, "
        "johnny.palmer@enron.com (+49) and lydia.delgado@enron.com (+49) tied for highest cumulative sentiment."
    )
    table = doc.add_table(rows=1, cols=5)
    table.style = 'Light Grid Accent 1'
    hdr_cells = table.rows[0].cells
    hdr_cells[0].text = 'Employee'
    hdr_cells[1].text = 'Cumulative Score'
    hdr_cells[2].text = 'Avg Monthly Score'
    hdr_cells[3].text = 'Positive Msgs'
    hdr_cells[4].text = 'Negative Msgs'
    for _, r in overall_emp.iterrows():
        row_cells = table.add_row().cells
        row_cells[0].text = str(r['from'])
        row_cells[1].text = f"{int(r['cumulative_score']):+d}"
        row_cells[2].text = f"{r['avg_monthly_score']:.2f}"
        row_cells[3].text = str(int(r['total_positive']))
        row_cells[4].text = str(int(r['total_negative']))

    doc.add_paragraph()
    doc.add_picture("visualization/04_top_positive_negative_employees.png", width=Inches(5.8))

    doc.add_heading("4. Flight Risk Identification (Task 5)", level=1)
    doc.add_paragraph(
        "A Flight Risk is defined as any employee sending 4 or more negative emails within any rolling 30-day window, "
        "evaluated continuously across calendar month boundaries. Applying rolling 30-day window counts across all 97 negative emails "
        "reveals that 0 employees breached the >= 4 negative email threshold within a 30-day span, indicating low acute attrition risk."
    )
    doc.add_picture("visualization/05_flight_risk_analysis.png", width=Inches(5.8))

    doc.add_heading("5. Predictive Modeling & Evaluation (Task 6)", level=1)
    doc.add_paragraph(
        f"We trained a standardized Linear Regression model on 2010 data (n = 120 employee-months) and evaluated out-of-sample "
        f"forecasting performance on 2011 data (n = 120 employee-months):\n"
        f"- Training Performance (2010): MAE = {train_mae:.3f}, RMSE = {train_rmse:.3f}, R2 = {train_r2:.3f}\n"
        f"- Testing Performance (2011): MAE = {test_mae:.3f}, RMSE = {test_rmse:.3f}, R2 = {test_r2:.3f}\n"
        "Message frequency (msg_count) is the strongest positive predictor of monthly sentiment score, as higher communication "
        "volume correlates with collaborative engagement."
    )
    doc.add_picture("visualization/06_regression_actual_vs_predicted.png", width=Inches(6.0))
    doc.add_picture("visualization/07_regression_feature_importance.png", width=Inches(5.6))

    doc.save("Final_Report.docx")
    print("Successfully generated Final_Report.docx!")

    # =========================================================================
    # DELIVERABLE 3: GENERATE README.md
    # =========================================================================
    print("Generating README.md...")
    top3_pos = overall_emp.head(3)
    top3_neg = overall_emp.sort_values(['cumulative_score', 'from'], ascending=[True, True]).head(3)

    lines = [
        "# Employee Sentiment Analysis & Engagement Modeling",
        "",
        "## Project Overview",
        "An end-to-end NLP and statistical analysis pipeline evaluating employee sentiment, monthly engagement scores, employee rankings, rolling 30-day flight risk, and linear regression trend forecasting across **2,191 employee emails** (`2010-01` to `2011-12`).",
        "",
        "## Summary of Key Findings",
        "",
        "### 1. Sentiment Distribution (Tasks 1 & 2)",
        "* **Neutral:** 1,648 emails (**75.22%**) — score `0`",
        "* **Positive:** 446 emails (**20.36%**) — score `+1`",
        "* **Negative:** 97 emails (**4.43%**) — score `-1`",
        "",
        "### 2. Top Three Positive & Negative Employees (Tasks 3 & 4)",
        "*(Full month-by-month rankings for all 24 months are stored in `data/monthly_rankings.csv` and `sentiment_analysis.ipynb`.)*",
        "",
        "**Top Three Positive Employees (Cumulative 24-Month Score):**",
        f"1. **{top3_pos.iloc[0]['from']}** — Cumulative Score: **+{int(top3_pos.iloc[0]['cumulative_score'])}** (Avg: +{top3_pos.iloc[0]['avg_monthly_score']:.2f}/mo)",
        f"2. **{top3_pos.iloc[1]['from']}** — Cumulative Score: **+{int(top3_pos.iloc[1]['cumulative_score'])}** (Avg: +{top3_pos.iloc[1]['avg_monthly_score']:.2f}/mo)",
        f"3. **{top3_pos.iloc[2]['from']}** — Cumulative Score: **+{int(top3_pos.iloc[2]['cumulative_score'])}** (Avg: +{top3_pos.iloc[2]['avg_monthly_score']:.2f}/mo)",
        "",
        "**Lowest Three Employees (Lowest Cumulative 24-Month Score):**",
        f"1. **{top3_neg.iloc[0]['from']}** — Cumulative Score: **+{int(top3_neg.iloc[0]['cumulative_score'])}** (Avg: +{top3_neg.iloc[0]['avg_monthly_score']:.2f}/mo)",
        f"2. **{top3_neg.iloc[1]['from']}** — Cumulative Score: **+{int(top3_neg.iloc[1]['cumulative_score'])}** (Avg: +{top3_neg.iloc[1]['avg_monthly_score']:.2f}/mo)",
        f"3. **{top3_neg.iloc[2]['from']}** — Cumulative Score: **+{int(top3_neg.iloc[2]['cumulative_score'])}** (Avg: +{top3_neg.iloc[2]['avg_monthly_score']:.2f}/mo)",
        "",
        "### 3. Flight Risk Employees (Task 5)",
        "* **Flagged Flight Risk Employees (>= 4 negative emails in any rolling 30-day window):** **None (0 employees)**.",
        "* Across all 97 negative messages, negative communications are dispersed across the 24-month timeline rather than clustered into acute 30-day spikes.",
        "",
        "### 4. Predictive Modeling & Recommendations (Task 6)",
        f"* **Model Performance (Temporal Split — Train: 2010, Test: 2011):** Test **MAE = {test_mae:.3f}**, **RMSE = {test_rmse:.3f}**, **R2 = {test_r2:.3f}**.",
        "* **Key Driver:** Monthly email frequency (`msg_count`) is the strongest positive driver of monthly sentiment scores.",
        "* **Actionable Recommendations:**",
        "  1. **Monitor Communication Drop-offs:** Use sudden drops in an employee's monthly email activity as an early check-in trigger.",
        "  2. **Maintain Rolling 30-Day Alerts:** Keep automated rolling 30-day negative sentiment monitoring active in HR analytics.",
        "  3. **Recognize High-Engagement Champions:** Leverage top positive communicators (`johnny.palmer@enron.com`, `lydia.delgado@enron.com`, `sally.beck@enron.com`) as peer mentors.",
        "",
        "## How to Reproduce",
        "```bash",
        "pip install -r requirements.txt",
        "python3 src/01_label_sentiment.py",
        "python3 src/02_eda_scoring_ranking_risk.py",
        "python3 src/03_modeling_and_deliverables.py",
        "```"
    ]

    with open("README.md", "w") as f:
        f.write("\n".join(lines) + "\n")
    print("Successfully generated README.md!")
    print("\n=== ALL DELIVERABLES GENERATED SUCCESSFULLY ===")

if __name__ == "__main__":
    main()
