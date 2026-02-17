from cleaning.clean_data import (
    load_data,
    fix_data_types,
    clean_missing_values,
    remove_invalid_ages,
    remove_duplicates,
    remove_salary_outliers,
    save_clean_data
)

from ml.train_model import train_model


def main():
    # Clean data
    df = load_data("data/raw_data.csv")

    df = fix_data_types(df)
    df = clean_missing_values(df)
    df = remove_invalid_ages(df)
    df = remove_salary_outliers(df)
    df = remove_duplicates(df)

    save_clean_data(df, "data/cleaned_data.csv")

    # Train ML model
    model = train_model("data/cleaned_data.csv")


if __name__ == "__main__":
    main()
