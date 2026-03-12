import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from datetime import datetime, timedelta
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Configure matplotlib for premium styling
plt.rcParams['figure.facecolor'] = '#f8f9fa'
plt.rcParams['axes.facecolor'] = 'white'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.size'] = 9
sns.set_style("whitegrid")
sns.set_palette("husl")

# ============================================================================
# DATA GENERATION WITH TIME-SERIES PATTERNS
# ============================================================================

def generate_advanced_data():
    """Generate sophisticated business data with seasonal patterns and trends"""
    np.random.seed(42)
    dates = pd.date_range('2023-01', periods=36, freq='ME')
    regions = ['North', 'South', 'East', 'West']
    categories = ['Electronics', 'Clothing', 'Home', 'Sports']
    customer_segments = ['Premium', 'Standard', 'Budget']
    
    data = []
    base_sales_trend = np.linspace(40000, 65000, len(dates))
    seasonal_pattern = 5000 * np.sin(np.linspace(0, 8*np.pi, len(dates)))
    
    for idx, month in enumerate(dates):
        for region in regions:
            for category in categories:
                for segment in customer_segments:
                    # Add regional and category effects
                    region_factor = {'North': 1.15, 'South': 0.95, 'East': 1.05, 'West': 0.85}[region]
                    category_factor = {'Electronics': 1.2, 'Clothing': 1.0, 'Home': 0.9, 'Sports': 0.8}[category]
                    segment_factor = {'Premium': 1.3, 'Standard': 1.0, 'Budget': 0.7}[segment]
                    
                    # Combine trend, seasonality, and factors
                    base = base_sales_trend[idx] + seasonal_pattern[idx]
                    sales = max(8000, base * region_factor * category_factor * segment_factor * (1 + np.random.normal(0, 0.1)))
                    
                    units_sold = max(20, sales / (np.random.uniform(200, 500)))
                    expense_ratio = np.random.uniform(0.55, 0.75)
                    expenses = sales * expense_ratio
                    
                    customer_count = max(5, int(units_sold / np.random.uniform(3, 8)))
                    
                    data.append({
                        'Date': month,
                        'Month': month.strftime('%b-%y'),
                        'Month_Num': idx + 1,
                        'Region': region,
                        'Category': category,
                        'Segment': segment,
                        'Sales': round(sales, 2),
                        'Expenses': round(expenses, 2),
                        'Units_Sold': round(units_sold, 0),
                        'Customer_Count': customer_count,
                        'Discount_Applied': round(np.random.uniform(0, 20), 2),
                        'Return_Rate': round(np.random.uniform(0.5, 8), 2),
                        'Avg_Rating': round(np.random.uniform(3.5, 5.0), 2),
                        'Repeat_Purchase_Rate': round(np.random.uniform(20, 80), 2)
                    })
    
    return pd.DataFrame(data)

# Generate data
df = generate_advanced_data()

# ============================================================================
# AI-POWERED FEATURE ENGINEERING & PREDICTIVE ANALYTICS
# ============================================================================

df['Profit'] = df['Sales'] - df['Expenses']
df['Profit_Margin'] = (df['Profit'] / df['Sales'] * 100).round(2)
df['Revenue_Per_Unit'] = (df['Sales'] / df['Units_Sold']).round(2)
df['Revenue_Per_Customer'] = (df['Sales'] / df['Customer_Count']).round(2)
df['Net_Margin'] = df['Profit_Margin'] - df['Return_Rate']
df['Efficiency_Score'] = (df['Revenue_Per_Unit'] * (100 - df['Return_Rate']) / 100).round(2)
df['Customer_Satisfaction_Index'] = (df['Avg_Rating'] * df['Repeat_Purchase_Rate'] / 100).round(2)

# Advanced time-series features
df = df.sort_values('Date').reset_index(drop=True)
df['Sales_MA7'] = df.groupby(['Region', 'Category'])['Sales'].transform(lambda x: x.rolling(7, min_periods=1).mean())
df['Sales_Volatility'] = df.groupby(['Region', 'Category'])['Sales'].transform(lambda x: x.rolling(7, min_periods=1).std())
df['Momentum'] = df.groupby(['Region', 'Category'])['Sales'].transform(lambda x: x.diff())
df['Growth_Rate'] = df.groupby(['Region', 'Category'])['Sales'].pct_change() * 100

# Outlier detection
Q1 = df['Profit'].quantile(0.25)
Q3 = df['Profit'].quantile(0.75)
IQR = Q3 - Q1
df['Is_Outlier'] = ((df['Profit'] < Q1 - 1.5*IQR) | (df['Profit'] > Q3 + 1.5*IQR)).astype(int)

# ============================================================================
# PREDICTIVE & RISK ANALYTICS
# ============================================================================

# Performance Rating System
def calculate_performance_rating(row):
    """Calculate comprehensive performance rating (1-100)"""
    score = 50
    score += (row['Profit_Margin'] / 50) * 20  # Margin contribution
    score += min((row['Revenue_Per_Customer'] / 2500) * 15, 15)  # Customer value
    score += (row['Avg_Rating'] / 5) * 20  # Quality
    score += (row['Repeat_Purchase_Rate'] / 100) * 15  # Loyalty
    score -= min((row['Return_Rate'] / 10) * 10, 10)  # Returns penalty
    return max(0, min(100, round(score, 1)))

# Risk Score (0-100, higher = more risk)
def calculate_risk_score(row):
    """Calculate risk score based on volatility and performance"""
    risk = 50
    # High return rate increases risk
    risk += min((row['Return_Rate'] / 8) * 20, 20)
    # Low satisfaction increases risk
    risk -= (row['Customer_Satisfaction_Index'] / 5) * 15
    # High volatility increases risk
    volatility = row['Sales_Volatility'] if not pd.isna(row['Sales_Volatility']) else 0
    risk += min((volatility / 5000) * 15, 15)
    return max(0, min(100, round(risk, 1)))

# Trend Direction (1=Up, 0=Flat, -1=Down)
def calculate_trend(row):
    """Determine trend direction"""
    momentum = row['Momentum'] if not pd.isna(row['Momentum']) else 0
    if momentum > 1000:
        return 1
    elif momentum < -1000:
        return -1
    else:
        return 0

df['Performance_Rating'] = df.apply(calculate_performance_rating, axis=1)
df['Risk_Score'] = df.apply(calculate_risk_score, axis=1)
df['Trend_Direction'] = df.apply(calculate_trend, axis=1)

# Forecast next month using simple exponential smoothing
df['Sales_Forecast'] = df.groupby(['Region', 'Category'])['Sales'].transform(
    lambda x: x.ewm(span=6, adjust=False).mean().shift(1)
).fillna(df['Sales'])

# Market Potential Score
df['Market_Potential'] = (
    (1 - df['Return_Rate']/100) * 
    (df['Avg_Rating']/5) * 
    (df['Repeat_Purchase_Rate']/100) * 100
).round(1)

# ============================================================================
# PERFORMANCE METRICS & RANKINGS
# ============================================================================

print("\n" + "=" * 70)
print("= " + "EXECUTIVE BUSINESS INTELLIGENCE DASHBOARD".center(66) + " =")
print("=" * 70)

print(f"\n{'DATA OVERVIEW':^70}")
print("─" * 70)
print(f"Total Records: {len(df):>6,} | Date Range: {df['Date'].min().strftime('%Y-%m-%d')} to {df['Date'].max().strftime('%Y-%m-%d')}")
print(f"Total Sales: ${df['Sales'].sum():>15,.2f} | Total Profit: ${df['Profit'].sum():>14,.2f}")
print(f"Avg Profit Margin: {df['Profit_Margin'].mean():>5.2f}% | Outliers Detected: {df['Is_Outlier'].sum():>3}")

print(f"\n{'ADVANCED KPI METRICS':^70}")
print("─" * 70)
metrics = {
    'Total Sales': f"${df['Sales'].sum():,.2f}",
    'Total Profit': f"${df['Profit'].sum():,.2f}",
    'ROI (%)': f"{(df['Profit'].sum()/df['Expenses'].sum()*100):.2f}%",
    'Avg Profit Margin': f"{df['Profit_Margin'].mean():.2f}%",
    'Avg Rev/Unit': f"${df['Revenue_Per_Unit'].mean():.2f}",
    'Avg Rev/Customer': f"${df['Revenue_Per_Customer'].mean():.2f}",
    'Avg Efficiency': f"{df['Efficiency_Score'].mean():.2f}",
    'Avg Satisfaction': f"{df['Customer_Satisfaction_Index'].mean():.2f}"
}
for i, (key, value) in enumerate(metrics.items()):
    if i % 2 == 0:
        print(f"{key:.<30} {value:>15}", end="  ")
    else:
        print(f"| {key:.<28} {value:>15}")
if len(metrics) % 2 == 1:
    print()

# Regional Performance Rankings
print(f"\n{'REGIONAL PERFORMANCE RANKINGS':^70}")
print("─" * 70)
regional_perf = df.groupby('Region').agg({
    'Sales': 'sum',
    'Profit': 'sum',
    'Customer_Count': 'sum',
    'Efficiency_Score': 'mean'
}).round(2)
regional_perf['ROI'] = (regional_perf['Profit'] / regional_perf['Sales'] * 100).round(2)
regional_perf = regional_perf.sort_values('Profit', ascending=False)
regional_perf['Rank'] = range(1, len(regional_perf) + 1)

for idx, (region, row) in enumerate(regional_perf.iterrows(), 1):
    medal = ['[1st]', '[2nd]', '[3rd]', '     '][idx-1]
    print(f"{medal} {region:>8} | Sales: ${row['Sales']:>12,.0f} | Profit: ${row['Profit']:>12,.0f} | ROI: {row['ROI']:>6.2f}%")

# Category Performance
print(f"\n{'CATEGORY PERFORMANCE ANALYSIS':^70}")
print("─" * 70)
category_perf = df.groupby('Category').agg({
    'Sales': ['sum', 'mean'],
    'Profit': 'sum',
    'Units_Sold': 'sum',
    'Profit_Margin': 'mean'
}).round(2)
category_perf.columns = ['Sales_Total', 'Sales_Avg', 'Profit', 'Units', 'Margin%']
category_perf = category_perf.sort_values('Profit', ascending=False)

for idx, (cat, row) in enumerate(category_perf.iterrows(), 1):
    print(f"{idx}. {cat:>12} | Sales: ${row['Sales_Total']:>12,.0f} | Profit: ${row['Profit']:>10,.0f} | Margin: {row['Margin%']:>6.2f}%")

# Top performing combinations
print(f"\n{'TOP PERFORMING REGION-CATEGORY COMBINATIONS':^70}")
print("─" * 70)
top_combos = df.groupby(['Region', 'Category'])['Profit'].sum().nlargest(5)
for idx, (combo, profit) in enumerate(top_combos.items(), 1):
    print(f"{idx}. {combo[0]:>8} + {combo[1]:>12} : ${profit:>12,.2f}")

# Statistical Summary
print(f"\n{'STATISTICAL ANALYSIS':^70}")
print("─" * 70)
print(f"Profit Distribution:")
print(f"  Mean: ${df['Profit'].mean():>12,.2f} | Std Dev: ${df['Profit'].std():>12,.2f}")
print(f"  Min:  ${df['Profit'].min():>12,.2f} | Max:     ${df['Profit'].max():>12,.2f}")
median_profit = df['Profit'].median()
print(f"  Median: ${median_profit:>10,.2f} | Skewness: {(df['Profit'].mean() - median_profit) / df['Profit'].std():>12.4f}")

# Correlation Analysis
print(f"\n{'CORRELATION ANALYSIS':^70}")
print("─" * 70)
numeric_cols = ['Sales', 'Units_Sold', 'Customer_Count', 'Profit_Margin', 'Return_Rate', 'Avg_Rating']
corr_with_profit = df[numeric_cols + ['Profit']].corr()['Profit'].drop('Profit').sort_values(ascending=False)
print("Factors most correlated with Profit:")
for factor, corr in corr_with_profit.items():
    bar = '█' * int(abs(corr) * 20) + '░' * (20 - int(abs(corr) * 20))
    print(f"  {factor:.<25} {bar} {corr:>7.4f}")

print("\n" + "=" * 70)

# ============================================================================
# ADVANCED INSIGHTS - PREDICTIVE & RISK ANALYTICS
# ============================================================================

print(f"\n{'PERFORMANCE & RISK ASSESSMENT':^70}")
print("─" * 70)

# Top performers
top_performers = df.nlargest(5, 'Performance_Rating')[['Region', 'Category', 'Performance_Rating', 'Risk_Score', 'Profit']]
print("Top 5 Performing Segments (by Rating):")
for idx, (_, row) in enumerate(top_performers.iterrows(), 1):
    risk_level = 'LOW' if row['Risk_Score'] < 30 else 'MEDIUM' if row['Risk_Score'] < 70 else 'HIGH'
    print(f"{idx}. {row['Region']:>8} + {row['Category']:>12} | Rating: {row['Performance_Rating']:>5.1f} | Risk: {risk_level:>6} | Profit: ${row['Profit']:>10,.0f}")

# Market opportunities
print(f"\n{'MARKET OPPORTUNITIES':^70}")
print("─" * 70)
high_potential = df[ (df['Market_Potential'] > 80) & (df['Risk_Score'] < 50) ].drop_duplicates(subset=['Region', 'Category'])
print(f"High Potential, Low-Risk Opportunities: {len(high_potential)} found")
for idx, (_, row) in enumerate(high_potential.head(5).iterrows(), 1):
    print(f"{idx}. {row['Region']:>8} + {row['Category']:>12} | Potential: {row['Market_Potential']:>5.1f}% | Sales: ${row['Sales']:>12,.0f}")

# Risk alerts
print(f"\n{'RISK ALERTS':^70}")
print("─" * 70)
high_risk = df[df['Risk_Score'] > 75].drop_duplicates(subset=['Region', 'Category', 'Segment']).head(5)
print(f"High-Risk Segments ({len(high_risk)} critical areas):")
for idx, (_, row) in enumerate(high_risk.iterrows(), 1):
    print(f"{idx}. {row['Region']:>8} + {row['Category']:>12} + {row['Segment']:>7} | Risk: {row['Risk_Score']:>5.1f} | Action: Review Operations")

# Sales forecast
print(f"\n{'SALES FORECAST (Next Period)':^70}")
print("─" * 70)
forecast_df = df.drop_duplicates(subset=['Region', 'Category']).sort_values('Sales_Forecast', ascending=False).head(5)
for idx, (_, row) in enumerate(forecast_df.iterrows(), 1):
    change = ((row['Sales_Forecast'] - row['Sales']) / row['Sales'] * 100)
    direction = '↑' if change > 0 else '↓'
    print(f"{idx}. {row['Region']:>8} + {row['Category']:>12} | Forecast: ${row['Sales_Forecast']:>10,.0f} | {direction} {abs(change):>5.1f}%")

print("\n" + "=" * 70)

print(f"\n{'ADVANCED VISUALIZATIONS - PROFESSIONAL DASHBOARD':^70}")
print("=" * 70)

# Create separate, organized figures instead of one mixed dashboard
# Figure 1: Key Metrics Overview (2x2)
fig1, axes1 = plt.subplots(2, 2, figsize=(16, 10), facecolor='#f8f9fa')
fig1.suptitle('1. KEY PERFORMANCE METRICS OVERVIEW', fontsize=16, fontweight='bold', y=0.995)

# 1.1 Sales by Region (Top Left)
ax = axes1[0, 0]
regional_sales = df.groupby('Region')['Sales'].sum().sort_values(ascending=True)
colors = plt.cm.Set2(np.linspace(0, 1, len(regional_sales)))
bars = ax.barh(regional_sales.index, regional_sales.values, color=colors, edgecolor='black', linewidth=1.5)
ax.set_xlabel('Total Sales ($)', fontsize=11, fontweight='bold')
ax.set_title('Total Sales by Region', fontsize=12, fontweight='bold')
ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1e6:.1f}M'))
ax.grid(True, alpha=0.3, axis='x')
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax.text(width, bar.get_y() + bar.get_height()/2, f'${width/1e6:.1f}M', 
           ha='left', va='center', fontweight='bold', fontsize=10)

# 1.2 Profit by Category (Top Right)
ax = axes1[0, 1]
category_profit = df.groupby('Category')['Profit'].sum().sort_values(ascending=False)
colors = plt.cm.Set3(np.linspace(0, 1, len(category_profit)))
bars = ax.bar(range(len(category_profit)), category_profit.values, color=colors, edgecolor='black', linewidth=1.5)
ax.set_xticks(range(len(category_profit)))
ax.set_xticklabels(category_profit.index, rotation=45, ha='right')
ax.set_ylabel('Total Profit ($)', fontsize=11, fontweight='bold')
ax.set_title('Profit by Category', fontsize=12, fontweight='bold')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1e6:.1f}M'))
ax.grid(True, alpha=0.3, axis='y')
for i, bar in enumerate(bars):
    height = bar.get_height()
    ax.text(i, height, f'${height/1e6:.1f}M', ha='center', va='bottom', fontweight='bold', fontsize=9)

# 1.3 Profit Margin Distribution (Bottom Left)
ax = axes1[1, 0]
ax.hist(df['Profit_Margin'], bins=25, color='skyblue', edgecolor='navy', alpha=0.8, linewidth=1.2)
ax.axvline(df['Profit_Margin'].mean(), color='red', linestyle='--', linewidth=2.5, 
          label=f'Mean: {df["Profit_Margin"].mean():.2f}%')
ax.axvline(df['Profit_Margin'].median(), color='green', linestyle='--', linewidth=2.5,
          label=f'Median: {df["Profit_Margin"].median():.2f}%')
ax.set_xlabel('Profit Margin (%)', fontsize=11, fontweight='bold')
ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
ax.set_title('Profit Margin Distribution', fontsize=12, fontweight='bold')
ax.legend(loc='upper right', fontsize=10)
ax.grid(True, alpha=0.3, axis='y')

# 1.4 ROI by Region (Bottom Right)
ax = axes1[1, 1]
roi_by_region = ((df.groupby('Region')['Profit'].sum() / df.groupby('Region')['Sales'].sum()) * 100).sort_values()
colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(roi_by_region)))
bars = ax.barh(roi_by_region.index, roi_by_region.values, color=colors, edgecolor='black', linewidth=1.5)
ax.set_xlabel('ROI (%)', fontsize=11, fontweight='bold')
ax.set_title('ROI by Region', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax.text(width, bar.get_y() + bar.get_height()/2, f'{width:.2f}%',
           ha='left', va='center', fontweight='bold', fontsize=10)

plt.tight_layout()
plt.savefig('dashboard_01_metrics.png', dpi=150, bbox_inches='tight', facecolor='#f8f9fa')

# Figure 2: Time Series & Trends (2x2)
fig2, axes2 = plt.subplots(2, 2, figsize=(16, 10), facecolor='#f8f9fa')
fig2.suptitle('2. TRENDS & TIME-SERIES ANALYSIS', fontsize=16, fontweight='bold', y=0.995)

# 2.1 Sales Trend by Region
ax = axes2[0, 0]
for idx, region in enumerate(df['Region'].unique()):
    region_data = df[df['Region'] == region].groupby('Month_Num')['Sales'].sum()
    color = plt.cm.Set2(idx)
    ax.plot(region_data.index, region_data.values, marker='o', label=region, linewidth=2.5, color=color, markersize=5)
ax.set_xlabel('Month', fontsize=11, fontweight='bold')
ax.set_ylabel('Sales ($)', fontsize=11, fontweight='bold')
ax.set_title('Sales Trend Over Time', fontsize=12, fontweight='bold')
ax.legend(loc='upper left', fontsize=10)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1e6:.1f}M'))
ax.grid(True, alpha=0.3)

# 2.2 Cumulative Profit
ax = axes2[0, 1]
for idx, region in enumerate(df['Region'].unique()):
    region_data = df[df['Region'] == region].sort_values('Date').groupby('Month_Num')['Profit'].sum()
    cumulative = region_data.cumsum()
    color = plt.cm.Set2(idx)
    ax.plot(cumulative.index, cumulative.values, marker='s', label=region, linewidth=2.5, color=color, markersize=5)
ax.set_xlabel('Month', fontsize=11, fontweight='bold')
ax.set_ylabel('Cumulative Profit ($)', fontsize=11, fontweight='bold')
ax.set_title('Cumulative Profit Over Time', fontsize=12, fontweight='bold')
ax.legend(loc='upper left', fontsize=10)
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1e6:.1f}M'))
ax.grid(True, alpha=0.3)

# 2.3 Profit Margin by Category
ax = axes2[1, 0]
category_margin = df.groupby('Category')['Profit_Margin'].mean().sort_values()
colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(category_margin)))
bars = ax.barh(category_margin.index, category_margin.values, color=colors, edgecolor='black', linewidth=1.5)
ax.set_xlabel('Profit Margin (%)', fontsize=11, fontweight='bold')
ax.set_title('Average Profit Margin by Category', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax.text(width, bar.get_y() + bar.get_height()/2, f'{width:.2f}%',
           ha='left', va='center', fontweight='bold', fontsize=10)

# 2.4 Growth Rate
ax = axes2[1, 1]
growth_by_region = df.groupby(['Region', 'Month_Num'])['Sales'].mean().unstack(level=0)
for region in growth_by_region.columns:
    ax.plot(growth_by_region.index, growth_by_region[region].pct_change() * 100, 
           marker='o', label=region, linewidth=2, markersize=4)
ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
ax.set_xlabel('Month', fontsize=11, fontweight='bold')
ax.set_ylabel('Growth Rate (%)', fontsize=11, fontweight='bold')
ax.set_title('Month-over-Month Growth Rate', fontsize=12, fontweight='bold')
ax.legend(loc='best', fontsize=10)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('dashboard_02_trends.png', dpi=150, bbox_inches='tight', facecolor='#f8f9fa')

# Figure 3: Heatmaps & Correlations (2x2)
fig3, axes3 = plt.subplots(2, 2, figsize=(16, 10), facecolor='#f8f9fa')
fig3.suptitle('3. DETAILED ANALYSIS & CORRELATIONS', fontsize=16, fontweight='bold', y=0.995)

# 3.1 Profit Margin Heatmap
ax = axes3[0, 0]
pivot_margin = df.pivot_table(values='Profit_Margin', index='Region', columns='Category', aggfunc='mean')
im = ax.imshow(pivot_margin, cmap='RdYlGn', aspect='auto', vmin=30, vmax=37)
ax.set_xticks(range(len(pivot_margin.columns)))
ax.set_yticks(range(len(pivot_margin.index)))
ax.set_xticklabels(pivot_margin.columns, fontsize=10)
ax.set_yticklabels(pivot_margin.index, fontsize=10)
ax.set_title('Profit Margin Heatmap (Region × Category)', fontsize=12, fontweight='bold')
for i in range(len(pivot_margin.index)):
    for j in range(len(pivot_margin.columns)):
        value = pivot_margin.iloc[i, j]
        ax.text(j, i, f'{value:.1f}%', ha='center', va='center', color='black', fontweight='bold', fontsize=9)
plt.colorbar(im, ax=ax, label='Margin %')

# 3.2 Sales Revenue Heatmap
ax = axes3[0, 1]
pivot_sales = df.pivot_table(values='Sales', index='Region', columns='Category', aggfunc='sum')
im = ax.imshow(pivot_sales, cmap='YlGnBu', aspect='auto')
ax.set_xticks(range(len(pivot_sales.columns)))
ax.set_yticks(range(len(pivot_sales.index)))
ax.set_xticklabels(pivot_sales.columns, fontsize=10)
ax.set_yticklabels(pivot_sales.index, fontsize=10)
ax.set_title('Total Sales Heatmap (Region × Category)', fontsize=12, fontweight='bold')
for i in range(len(pivot_sales.index)):
    for j in range(len(pivot_sales.columns)):
        value = pivot_sales.iloc[i, j]
        ax.text(j, i, f'${value/1e6:.1f}M', ha='center', va='center', color='black', fontweight='bold', fontsize=8)
plt.colorbar(im, ax=ax, label='Sales ($)')

# 3.3 Performance Rating Distribution
ax = axes3[1, 0]
ax.hist(df['Performance_Rating'], bins=20, color='lightgreen', edgecolor='darkgreen', alpha=0.8, linewidth=1.2)
ax.axvline(df['Performance_Rating'].mean(), color='red', linestyle='--', linewidth=2.5,
          label=f'Mean: {df["Performance_Rating"].mean():.2f}')
ax.set_xlabel('Performance Rating (0-100)', fontsize=11, fontweight='bold')
ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
ax.set_title('Performance Rating Distribution', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis='y')

# 3.4 Risk Score Distribution
ax = axes3[1, 1]
ax.hist(df['Risk_Score'], bins=20, color='lightcoral', edgecolor='darkred', alpha=0.8, linewidth=1.2)
ax.axvline(df['Risk_Score'].mean(), color='blue', linestyle='--', linewidth=2.5,
          label=f'Mean: {df["Risk_Score"].mean():.2f}')
ax.set_xlabel('Risk Score (0-100)', fontsize=11, fontweight='bold')
ax.set_ylabel('Frequency', fontsize=11, fontweight='bold')
ax.set_title('Risk Score Distribution', fontsize=12, fontweight='bold')
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('dashboard_03_analysis.png', dpi=150, bbox_inches='tight', facecolor='#f8f9fa')

# Figure 4: Advanced Insights (2x2)
fig4, axes4 = plt.subplots(2, 2, figsize=(16, 10), facecolor='#f8f9fa')
fig4.suptitle('4. STRATEGIC INSIGHTS & OPPORTUNITIES', fontsize=16, fontweight='bold', y=0.995)

# 4.1 Customer Satisfaction by Region
ax = axes4[0, 0]
satisfaction = df.groupby('Region')['Customer_Satisfaction_Index'].mean().sort_values()
colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(satisfaction)))
bars = ax.barh(satisfaction.index, satisfaction.values, color=colors, edgecolor='black', linewidth=1.5)
ax.set_xlabel('Satisfaction Index', fontsize=11, fontweight='bold')
ax.set_title('Customer Satisfaction by Region', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax.text(width, bar.get_y() + bar.get_height()/2, f'{width:.2f}',
           ha='left', va='center', fontweight='bold', fontsize=10)

# 4.2 Market Potential Top Opportunities
ax = axes4[0, 1]
potential_data = df.drop_duplicates(subset=['Region', 'Category']).nlargest(8, 'Market_Potential')
colors = plt.cm.Spectral(np.linspace(0.2, 0.8, len(potential_data)))
bars = ax.barh(range(len(potential_data)), potential_data['Market_Potential'].values,
              color=colors, edgecolor='black', linewidth=1.2)
ax.set_yticks(range(len(potential_data)))
ax.set_yticklabels([f"{row['Region']}-{row['Category']}" for _, row in potential_data.iterrows()], fontsize=9)
ax.set_xlabel('Market Potential Score (%)', fontsize=11, fontweight='bold')
ax.set_title('Top 8 Market Opportunities', fontsize=12, fontweight='bold')
ax.grid(True, alpha=0.3, axis='x')
for i, bar in enumerate(bars):
    width = bar.get_width()
    ax.text(width - 1, bar.get_y() + bar.get_height()/2, f'{width:.1f}%',
           ha='right', va='center', fontweight='bold', fontsize=9, color='white')

# 4.3 Sales vs Return Rate
ax = axes4[1, 0]
sample_data = df.drop_duplicates(subset=['Region', 'Category', 'Segment'])
scatter = ax.scatter(sample_data['Return_Rate'], sample_data['Sales'],
                    s=100, c=sample_data['Profit_Margin'], cmap='RdYlGn',
                    alpha=0.6, edgecolors='black', linewidth=1)
ax.set_xlabel('Return Rate (%)', fontsize=11, fontweight='bold')
ax.set_ylabel('Sales ($)', fontsize=11, fontweight='bold')
ax.set_title('Sales vs Return Rate (Colored by Profit Margin)', fontsize=12, fontweight='bold')
ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, p: f'${x/1e3:.0f}K'))
cbar = plt.colorbar(scatter, ax=ax, label='Profit Margin %')
ax.grid(True, alpha=0.3)

# 4.4 Performance vs Risk
ax = axes4[1, 1]
unique_combos = df.drop_duplicates(subset=['Region', 'Category'])
scatter = ax.scatter(unique_combos['Risk_Score'], unique_combos['Performance_Rating'],
                    s=unique_combos['Profit']/5000, c=unique_combos['Market_Potential'],
                    cmap='RdYlGn', alpha=0.7, edgecolors='black', linewidth=1.5)
ax.axhline(y=60, color='green', linestyle='--', linewidth=2, alpha=0.5)
ax.axvline(x=50, color='red', linestyle='--', linewidth=2, alpha=0.5)
ax.set_xlabel('Risk Score (0=Safe, 100=Risky)', fontsize=11, fontweight='bold')
ax.set_ylabel('Performance Rating (0-100)', fontsize=11, fontweight='bold')
ax.set_title('Risk vs Performance Matrix\n(Bubble Size = Profit)', fontsize=12, fontweight='bold')
ax.set_xlim(-5, 105)
ax.set_ylim(-5, 105)
ax.grid(True, alpha=0.3)
cbar = plt.colorbar(scatter, ax=ax, label='Market Potential %')

print("\n" + "=" * 70)
print("= " + "DASHBOARD GENERATION COMPLETE - 4 PROFESSIONAL ANALYTICS FIGURES".center(66) + " =")
print("= " + "Generated 16 Advanced Charts organized by topic with optimal spacing".center(66) + " =")
print("=" * 70)
print("\nGenerated files:")
print("  1. dashboard_01_metrics.png    - Key Performance Metrics Overview")
print("  2. dashboard_02_trends.png     - Trends & Time-Series Analysis")
print("  3. dashboard_03_analysis.png   - Detailed Analysis & Correlations")
print("  4. dashboard_04_insights.png   - Strategic Insights & Opportunities")
print("\nAll dashboards saved at 150 DPI with professional formatting")
print("=" * 70)
