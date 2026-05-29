
# Libraries
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Load Dataset

df = sns.load_dataset('titanic')

# Dataset Overview

print("\n==============================")
print("DATASET PREVIEW")
print("==============================")
print(df.head())

print("\n==============================")
print("DATASET SHAPE")
print("==============================")
print(df.shape)

print("\n==============================")
print("COLUMN NAMES")
print("==============================")
print(df.columns)

print("\n==============================")
print("DATA TYPES")
print("==============================")
print(df.dtypes)

# Missing Values

print("\n==============================")
print("MISSING VALUES")
print("==============================")
print(df.isnull().sum())

# Statistical Summary

print("\n==============================")
print("STATISTICAL SUMMARY")
print("==============================")
print(df.describe())

# Data Cleaning

df['age'].fillna(df['age'].mean(), inplace=True)

df['embarked'].fillna(df['embarked'].mode()[0], inplace=True)

df.drop('deck', axis=1, inplace=True)

print("\nMissing values after cleaning:\n")
print(df.isnull().sum())

# Survival Count

plt.figure(figsize=(6,5))

sns.countplot(x='survived', data=df)

plt.title('Survival Count')
plt.xlabel('Survived (0 = No, 1 = Yes)')
plt.ylabel('Count')

plt.show()

# Gender Distribution

plt.figure(figsize=(6,5))

sns.countplot(x='sex', data=df)

plt.title('Gender Distribution')

plt.show()

# Survival Based on Gender

plt.figure(figsize=(7,5))

sns.countplot(x='sex', hue='survived', data=df)

plt.title('Survival Based on Gender')

plt.show()

# Age Distribution

plt.figure(figsize=(8,5))

sns.histplot(df['age'], bins=30, kde=True)

plt.title('Age Distribution')
plt.xlabel('Age')

plt.show()

# Fare Distribution

plt.figure(figsize=(8,5))

sns.histplot(df['fare'], bins=30, kde=True)

plt.title('Fare Distribution')
plt.xlabel('Fare')

plt.show()

# Fare Outliers

plt.figure(figsize=(8,5))

sns.boxplot(x=df['fare'])

plt.title('Boxplot of Fare')

plt.show()

# Correlation Matrix

numeric_df = df.select_dtypes(include=['number'])

correlation = numeric_df.corr()

print("\n==============================")
print("CORRELATION MATRIX")
print("==============================")
print(correlation)

# Heatmap

plt.figure(figsize=(10,8))

sns.heatmap(
    correlation,
    annot=True,
    cmap='coolwarm'
)

plt.title('Correlation Heatmap')

plt.show()

# Scatter Plot

plt.figure(figsize=(7,5))

sns.scatterplot(
    x='age',
    y='fare',
    hue='survived',
    data=df
)

plt.title('Age vs Fare')

plt.show()

# Pairplot

sns.pairplot(
    df,
    hue='survived'
)

plt.show()

# Insights

print("\n==============================")
print("KEY INSIGHTS")
print("==============================")

print("1. Female passengers had a higher survival rate.")
print("2. Higher class passengers were more likely to survive.")
print("3. Fare values contain outliers.")
print("4. Younger passengers had slightly better survival chances.")
print("5. Strong correlations exist between passenger class and fare.")


