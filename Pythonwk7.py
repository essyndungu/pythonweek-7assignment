"""
Assignment: Data Loading, Analysis, and Visualization

Objective:
- Load and analyze a dataset using pandas.
- Create simple plots and charts with matplotlib for visualization.

This script performs:
1. Data loading and exploration
2. Basic data analysis
3. Data visualization (4 types)
4. Observations and findings

Customized by Essy: Added detailed comments, improved chart customization, and included clear explanations for teacher review.
"""

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_iris

# ==============================
# Task 1: Load and Explore Dataset
# ==============================

try:
    # Load Iris dataset (classic dataset for classification problems)
    iris = load_iris()
    df = pd.DataFrame(iris.data, columns=iris.feature_names)
    df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)
    print("✅ Dataset loaded successfully!\n")
except FileNotFoundError:
    print("❌ Error: Dataset not found. Please check the file path.")
    exit()
except Exception as e:
    print(f"❌ Unexpected error: {e}")
    exit()

# Display first few rows to inspect the data
print("📊 First 5 rows of the dataset:")
print(df.head())

# Dataset info (structure, data types)
print("\nℹ️ Dataset info:")
df.info()

# Check for missing values
print("\n🔎 Missing values per column:")
print(df.isnull().sum())

# Clean dataset (not needed here because Iris has no missing values)
# df = df.dropna()

# ==============================
# Task 2: Basic Data Analysis
# ==============================

print("\n📈 Descriptive statistics:")
print(df.describe())

print("\n📊 Mean values by species:")
print(df.groupby('species').mean())

print("\n💡 Observation: Setosa species has the smallest petal measurements on average, while Virginica has the largest. This is useful for classification.")

# ==============================
# Task 3: Data Visualization
# ==============================

# Use seaborn for a nicer visual style
sns.set(style="whitegrid")

# 1. Line chart: Show sepal length trend across samples
plt.figure(figsize=(8, 4))
plt.plot(df['sepal length (cm)'], color='purple', label='Sepal Length')
plt.title('Sepal Length Trend Across Samples', fontsize=14)
plt.xlabel('Sample Index')
plt.ylabel('Sepal Length (cm)')
plt.legend()
plt.tight_layout()
plt.show()

# 2. Bar chart: Average petal length per species
plt.figure(figsize=(6, 4))
df.groupby('species')['petal length (cm)'].mean().plot(kind='bar', color=['#66c2a5', '#fc8d62', '#8da0cb'])
plt.title('Average Petal Length by Species', fontsize=14)
plt.ylabel('Petal Length (cm)')
plt.xlabel('Species')
plt.tight_layout()
plt.show()

# 3. Histogram: Distribution of sepal width
plt.figure(figsize=(6, 4))
plt.hist(df['sepal width (cm)'], bins=15, color='skyblue', edgecolor='black')
plt.title('Distribution of Sepal Width', fontsize=14)
plt.xlabel('Sepal Width (cm)')
plt.ylabel('Frequency')
plt.tight_layout()
plt.show()

# 4. Scatter plot: Sepal length vs petal length with color coding by species
plt.figure(figsize=(6, 4))
sns.scatterplot(x='sepal length (cm)', y='petal length (cm)', hue='species', data=df, palette='Set2')
plt.title('Sepal Length vs Petal Length', fontsize=14)
plt.xlabel('Sepal Length (cm)')
plt.ylabel('Petal Length (cm)')
plt.legend(title='Species')
plt.tight_layout()
plt.show()

# ==============================
# Conclusion
# ==============================
print("✅ Analysis complete! The visualizations clearly show differences between species — especially in petal measurements, which separate the groups well.")