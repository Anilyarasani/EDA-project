import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from scipy import stats

sns.set_style("whitegrid")

# -------------------------------
# Step 1: Load dataset
# -------------------------------
dataset_path = "C:\Users\harsh\OneDrive\Documents\eda\dataset\covid-19-all.csv"
df = pd.read_csv(dataset_path)

# -------------------------------
# Step 2: Basic info
# -------------------------------
print("----- Dataset Info -----")
print(df.info())
print("\n----- Missing Values -----")
print(df.isnull().sum())

df_cleaned = df.dropna()
print(f"\nRows after dropping missing values: {df_cleaned.shape[0]}")

# -------------------------------
# Step 3: Numeric columns
# -------------------------------
numeric_cols = df_cleaned.select_dtypes(include=np.number).columns.tolist()

# Skewness & Kurtosis
for col in numeric_cols:
    print(f"{col}: Skewness = {df_cleaned[col].skew():.2f}, Kurtosis = {df_cleaned[col].kurtosis():.2f}")

# -------------------------------
# Step 4: Correlations
# -------------------------------
pearson_corr = df_cleaned[numeric_cols].corr(method='pearson')
spearman_corr = df_cleaned[numeric_cols].corr(method='spearman')

print("\nPearson Correlation:\n", pearson_corr)
print("\nSpearman Correlation:\n", spearman_corr)

# -------------------------------
# Step 5: Anomaly Detection
# -------------------------------
# Z-score
z_scores = np.abs(stats.zscore(df_cleaned[numeric_cols]))
outliers_z = (z_scores > 3).sum(axis=0)
print("\nOutliers detected using Z-score:\n", outliers_z)

# IQR
Q1 = df_cleaned[numeric_cols].quantile(0.25)
Q3 = df_cleaned[numeric_cols].quantile(0.75)
IQR = Q3 - Q1
outliers_iqr = ((df_cleaned[numeric_cols] < (Q1 - 1.5*IQR)) | (df_cleaned[numeric_cols] > (Q3 + 1.5*IQR))).sum()
print("\nOutliers detected using IQR:\n", outliers_iqr)

# -------------------------------
# Step 6: Visualizations
# -------------------------------

# 1. Correlation Heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df_cleaned[numeric_cols].corr(), annot=True, cmap='coolwarm', fmt=".2f")
plt.title("Correlation Heatmap")
plt.savefig("C:/Users/harsh/OneDrive/Documents/eda/dataset/correlation_heatmap.png")
plt.show()

# 2. Pairplot
sns.pairplot(df_cleaned[numeric_cols].sample(min(500, len(df_cleaned))))
plt.savefig("C:/Users/harsh/OneDrive/Documents/eda/dataset/pairplot.png")
plt.show()

# 3. FacetGrid for top 10 countries
if 'Country/Region' in df_cleaned.columns and 'Confirmed' in df_cleaned.columns:
    top_countries = df_cleaned.groupby('Country/Region')['Confirmed'].sum().sort_values(ascending=False).head(10).index
    g = sns.FacetGrid(df_cleaned[df_cleaned['Country/Region'].isin(top_countries)],
                      col='Country/Region', col_wrap=4, height=3, sharey=False)
    g.map_dataframe(sns.lineplot, x='Date', y='Confirmed')
    g.set_xticklabels(rotation=45)
    plt.savefig("C:/Users/harsh/OneDrive/Documents/eda/dataset/facetgrid_confirmed.png")
    plt.show()

# 4. Boxplots
plt.figure(figsize=(12,6))
sns.boxplot(data=df_cleaned[numeric_cols])
plt.title("Boxplots of Numeric Columns")
plt.xticks(rotation=45)
plt.savefig("C:/Users/harsh/OneDrive/Documents/eda/dataset/boxplots.png")
plt.show()

# 5. Countplot top 10 countries
if 'Country/Region' in df_cleaned.columns:
    top_countries_count = df_cleaned['Country/Region'].value_counts().head(10)
    plt.figure(figsize=(10,6))
    sns.countplot(y='Country/Region',
                  data=df_cleaned[df_cleaned['Country/Region'].isin(top_countries_count.index)],
                  order=top_countries_count.index)
    plt.title("Top 10 Countries by Number of Records")
    plt.savefig("C:/Users/harsh/OneDrive/Documents/eda/dataset/countplot_countries.png")
    plt.show()

# -------------------------------
# Step 7: Insights
# -------------------------------
print("\n----- Sample Insights -----")
if 'Confirmed' in df_cleaned.columns:
    print(f"Average confirmed cases: {df_cleaned['Confirmed'].mean():.2f}")
    print(f"Maximum confirmed cases: {df_cleaned['Confirmed'].max():.0f}")
    print(f"Minimum confirmed cases: {df_cleaned['Confirmed'].min():.0f}")

# -------------------------------
# Step 8: Save cleaned dataset
# -------------------------------
df_cleaned.to_csv("C:/Users/harsh/OneDrive/Documents/eda/code/covid_cleaned_advanced.csv", index=False)
print("\nCleaned dataset saved as 'covid_cleaned_advanced.csv'")
