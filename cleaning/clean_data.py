import pandas as pd
import numpy as np


def load_data(path):
    return pd.read_csv(path)


def explore_data(df):
    print("=== INFO ===")
    print(df.info())
    print("\n=== MISSING VALUES ===")
    print(df.isnull().sum())
    print("\n=== DESCRIPTION ===")
    print(df.describe())


# 🔹 Fix Data Types
def fix_data_types(df):
    df["Age"] = pd.to_numeric(df["Age"], errors="coerce")
    df["Salary"] = pd.to_numeric(df["Salary"], errors="coerce")
    return df


# 🔹 Handle Missing Values
def clean_missing_values(df):
    df["Age"] = df["Age"].fillna(df["Age"].median())
    df["Salary"] = df["Salary"].fillna(df["Salary"].median())
    df["Department"] = df["Department"].fillna("Unknown")
    return df


# 🔹 Remove Invalid Age Values
def remove_invalid_ages(df):
    df = df[(df["Age"] > 0) & (df["Age"] < 100)]
    return df


# 🔹 Remove Duplicates
def remove_duplicates(df):
    return df.drop_duplicates()


# 🔹 Detect and Remove Outliers (IQR Method)
def remove_salary_outliers(df):
    Q1 = df["Salary"].quantile(0.25)
    Q3 = df["Salary"].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    df = df[(df["Salary"] >= lower_bound) & (df["Salary"] <= upper_bound)]
    return df


def save_clean_data(df, path):
    df.to_csv(path, index=False)
