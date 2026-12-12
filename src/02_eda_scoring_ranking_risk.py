import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")
os.makedirs("visualization", exist_ok=True)
os.makedirs("data", exist_ok=True)

def main():
    df = pd.read_csv("data/labeled_messages.csv")
    df['date'] = pd.to_datetime(df['date'])
    df['year_month'] = df['date'].dt.to_period('M').astype(str)

    # =========================================================================
    # TASK 2: EXPLORATORY DATA ANALYSIS (EDA)
    # =========================================================================
    print("=" * 60)
    print("TASK 2: EXPLORATORY DATA ANALYSIS (EDA)")
    print("=" * 60)
    print(f"Total Records      : {len(df)}")
    print(f"Unique Employees   : {df['from'].nunique()}")
    print(f"Date Range         : {df['date'].min().date()} to {df['date'].max().date()}")
    print(f"Total Months       : {df['year_month'].nunique()}")
    print(f"Missing Values     : {df.isna().sum().sum()}")
    print(f"Avg Word Count     : {df['word_count'].mean():.1f} (Median: {df['word_count'].median():.1f})")
    print(f"With Subject Rate  : {df['has_subject'].mean()*100:.1f}%\n")

    # Chart 1: Overall Sentiment Distribution
    fig, ax = plt.subplots(figsize=(8, 5))
    order = ["Neutral", "Positive", "Negative"]
    palette = {"Neutral": "#64748b", "Positive": "#10b981", "Negative": "#ef4444"}
    counts = df['sentiment'].value_counts().reindex(order)
    bars = ax.bar(counts.index, counts.values, color=[palette[k] for k in counts.index], width=0.55)
    for bar, val in zip(bars, counts.values):
        pct = val / len(df) * 100
        ax.text(bar.get_x() + bar.get_width()/2, val + 25, f"{val}\n({pct:.1f}%)",
                ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_title("Overall Employee Email Sentiment Distribution (n = 2,191)", fontsize=13, fontweight='bold', pad=12)
    ax.set_ylabel("Number of Messages", fontsize=11)
    ax.set_ylim(0, counts.max() * 1.18)
    plt.tight_layout()
    plt.savefig("visualization/01_sentiment_distribution.png", dpi=300)
    plt.close()

    # Chart 2: Monthly Sentiment Trends Over Time
    monthly_counts = df.pivot_table(index='year_month', columns='sentiment', values='body', aggfunc='count', fill_value=0)
    for col in order:
        if col not in monthly_counts.columns:
            monthly_counts[col] = 0
    monthly_counts = monthly_counts[order]

    fig, ax = plt.subplots(figsize=(13, 5.5))
    monthly_counts.plot(kind='bar', stacked=True, color=[palette[c] for c in order], ax=ax, width=0.75)
    ax.set_title("Monthly Email Volume & Sentiment Breakdown Over Time", fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel("Year-Month", fontsize=11)
    ax.set_ylabel("Number of Messages", fontsize=11)
    ax.legend(title="Sentiment", frameon=True)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig("visualization/02_monthly_sentiment_trends.png", dpi=300)
    plt.close()

    # Chart 3: Employee Message Volume Breakdown
    emp_vol = df.pivot_table(index='from', columns='sentiment', values='body', aggfunc='count', fill_value=0)
    for col in order:
        if col not in emp_vol.columns:
            emp_vol[col] = 0
    emp_vol['Total'] = emp_vol.sum(axis=1)
    emp_vol = emp_vol.sort_values('Total', ascending=True)

    fig, ax = plt.subplots(figsize=(10, 6))
    emp_vol[order].plot(kind='barh', stacked=True, color=[palette[c] for c in order], ax=ax, width=0.7)
    ax.set_title("Total Email Volume & Sentiment Breakdown by Employee", fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel("Total Messages Sent", fontsize=11)
    ax.set_ylabel("Employee", fontsize=11)
    ax.legend(title="Sentiment", loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig("visualization/03_employee_message_volume.png", dpi=300)
    plt.close()

    # =========================================================================
    # TASK 3: EMPLOYEE SCORE CALCULATION
    # =========================================================================
    print("=" * 60)
    print("TASK 3: MONTHLY EMPLOYEE SENTIMENT SCORE CALCULATION")
    print("=" * 60)
    monthly_scores = (
        df.groupby(['year_month', 'from'], as_index=False)
        .agg(
            total_messages=('sentiment_score', 'count'),
            positive_msgs=('sentiment', lambda s: (s == 'Positive').sum()),
            neutral_msgs=('sentiment', lambda s: (s == 'Neutral').sum()),
            negative_msgs=('sentiment', lambda s: (s == 'Negative').sum()),
            monthly_score=('sentiment_score', 'sum')
        )
        .sort_values(['year_month', 'monthly_score', 'from'], ascending=[True, False, True])
    )
    monthly_scores.to_csv("data/monthly_employee_scores.csv", index=False)
    print(f"Computed {len(monthly_scores)} employee-month score records -> data/monthly_employee_scores.csv")
    print(monthly_scores.head(10).to_string(index=False))
    print()

    # =========================================================================
    # TASK 4: EMPLOYEE RANKING (TOP 3 POSITIVE & TOP 3 NEGATIVE PER MONTH)
    # =========================================================================
    print("=" * 60)
    print("TASK 4: MONTHLY EMPLOYEE RANKINGS")
    print("=" * 60)
    rankings_list = []
    for ym, group in monthly_scores.groupby('year_month'):
        # Top 3 Positive: highest scores first (descending), ties broken alphabetically (ascending)
        top_pos = group.sort_values(['monthly_score', 'from'], ascending=[False, True]).head(3)
        for rank, (_, row) in enumerate(top_pos.iterrows(), start=1):
            rankings_list.append({
                'year_month': ym,
                'category': 'Top Positive',
                'rank': rank,
                'employee': row['from'],
                'monthly_score': row['monthly_score'],
                'total_messages': row['total_messages']
            })

        # Top 3 Negative: lowest (most negative) scores first, ties broken alphabetically
        top_neg = group.sort_values(['monthly_score', 'from'], ascending=[True, True]).head(3)
        for rank, (_, row) in enumerate(top_neg.iterrows(), start=1):
            rankings_list.append({
                'year_month': ym,
                'category': 'Top Negative',
                'rank': rank,
                'employee': row['from'],
                'monthly_score': row['monthly_score'],
                'total_messages': row['total_messages']
            })

    rankings_df = pd.DataFrame(rankings_list)
    rankings_df.to_csv("data/monthly_rankings.csv", index=False)

    # Overall cumulative leaderboard across the full dataset for summary & plotting
    overall_emp = (
        monthly_scores.groupby('from', as_index=False)
        .agg(
            cumulative_score=('monthly_score', 'sum'),
            avg_monthly_score=('monthly_score', 'mean'),
            total_negative=('negative_msgs', 'sum'),
            total_positive=('positive_msgs', 'sum'),
            active_months=('year_month', 'count')
        )
        .sort_values(['cumulative_score', 'from'], ascending=[False, True])
    )
    overall_emp.to_csv("data/overall_employee_summary.csv", index=False)

    print("Overall Cumulative Employee Sentiment Leaderboard:")
    print(overall_emp.to_string(index=False))
    print()

    # Chart 4: Cumulative Sentiment Score by Employee
    fig, ax = plt.subplots(figsize=(10, 6))
    plot_emp = overall_emp.sort_values('cumulative_score', ascending=True)
    colors = ['#ef4444' if x < 0 else '#10b981' for x in plot_emp['cumulative_score']]
    bars = ax.barh(plot_emp['from'], plot_emp['cumulative_score'], color=colors, height=0.65)
    for bar, val in zip(bars, plot_emp['cumulative_score']):
        offset = 0.8 if val >= 0 else -0.8
        ha = 'left' if val >= 0 else 'right'
        ax.text(val + offset, bar.get_y() + bar.get_height()/2, f"{val:+d}", va='center', ha=ha, fontweight='bold')
    ax.axvline(0, color='black', linewidth=0.9)
    ax.set_title("Cumulative Sentiment Score by Employee (Across All Months)", fontsize=13, fontweight='bold', pad=12)
    ax.set_xlabel("Cumulative Sentiment Score", fontsize=11)
    ax.set_xlim(min(0, plot_emp['cumulative_score'].min() - 6), plot_emp['cumulative_score'].max() + 6)
    plt.tight_layout()
    plt.savefig("visualization/04_top_positive_negative_employees.png", dpi=300)
    plt.close()

    # =========================================================================
    # TASK 5: FLIGHT RISK IDENTIFICATION (ROLLING 30-DAY WINDOW >= 4 NEGATIVE)
    # =========================================================================
    print("=" * 60)
    print("TASK 5: FLIGHT RISK IDENTIFICATION (ROLLING 30-DAY WINDOW)")
    print("=" * 60)
    neg_df = df[df['sentiment'] == 'Negative'].sort_values(['from', 'date']).copy()

    # Rolling 30-day count per employee
    rolling_counts = (
        neg_df.groupby('from')
        .rolling('30D', on='date')['sentiment']
        .count()
        .reset_index(level=0, drop=True)
    )
    neg_df['rolling_30d_neg_count'] = rolling_counts.values

    breaches = neg_df[neg_df['rolling_30d_neg_count'] >= 4].copy()
    flight_risk_summary = (
        breaches.groupby('from', as_index=False)
        .agg(
            max_30d_negative_emails=('rolling_30d_neg_count', 'max'),
            breach_events=('date', 'count'),
            first_breach_date=('date', 'min'),
            last_breach_date=('date', 'max')
        )
        .sort_values(['max_30d_negative_emails', 'from'], ascending=[False, True])
    )
    # Also include total negative emails across dataset
    total_neg_map = neg_df.groupby('from').size().to_dict()
    flight_risk_summary['total_negative_emails'] = flight_risk_summary['from'].map(total_neg_map)
    flight_risk_summary.to_csv("data/flight_risk_employees.csv", index=False)

    if len(flight_risk_summary) > 0:
        print(f"Flagged {len(flight_risk_summary)} Flight Risk Employee(s):")
        print(flight_risk_summary.to_string(index=False))
    else:
        print("No employees breached >= 4 negative emails in a rolling 30-day window.")
    print()

    # Chart 5: Max Rolling 30-Day Negative Emails per Employee vs Threshold (4)
    max_rolling_all = (
        neg_df.groupby('from', as_index=False)['rolling_30d_neg_count']
        .max()
        .rename(columns={'rolling_30d_neg_count': 'max_30d_neg'})
    )
    # Include employees with 0 negative emails
    all_emps = pd.DataFrame({'from': sorted(df['from'].unique())})
    risk_plot_df = all_emps.merge(max_rolling_all, on='from', how='left').fillna({'max_30d_neg': 0})
    risk_plot_df = risk_plot_df.sort_values(['max_30d_neg', 'from'], ascending=[True, False])

    fig, ax = plt.subplots(figsize=(10, 6))
    bar_colors = ['#ef4444' if v >= 4 else '#94a3b8' for v in risk_plot_df['max_30d_neg']]
    bars = ax.barh(risk_plot_df['from'], risk_plot_df['max_30d_neg'], color=bar_colors, height=0.65)
    ax.axvline(4, color='#b91c1c', linestyle='--', linewidth=1.5, label='Flight Risk Threshold (4 Negative Emails / 30 Days)')
    for bar, val in zip(bars, risk_plot_df['max_30d_neg']):
        ax.text(val + 0.12, bar.get_y() + bar.get_height()/2, f"{int(val)}", va='center', fontweight='bold')
    ax.set_title("Flight Risk Analysis: Peak Negative Emails in Any Rolling 30-Day Window", fontsize=12.5, fontweight='bold', pad=12)
    ax.set_xlabel("Max Negative Emails Within Any 30-Day Window", fontsize=11)
    ax.set_xlim(0, max(5.5, risk_plot_df['max_30d_neg'].max() + 1.2))
    ax.legend(loc='lower right', frameon=True)
    plt.tight_layout()
    plt.savefig("visualization/05_flight_risk_analysis.png", dpi=300)
    plt.close()

    print("--- Tasks 2, 3, 4, and 5 Complete! Charts saved in visualization/ ---")

if __name__ == "__main__":
    main()
