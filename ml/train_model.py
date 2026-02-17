import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error


def train_model(data_path):
    df = pd.read_csv(data_path)

    # Predict Salary based on Age + Department
    X = df[["Age", "Department"]]
    y = df["Salary"]

    # Separate numerical and categorical columns
    numeric_features = ["Age"]
    categorical_features = ["Department"]

    # Preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features)

        ]
    )

    # Pipeline
    model = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("regressor", LinearRegression())
    ])

    # Train-test split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model.fit(X_train, y_train)

    # Predictions
    y_pred = model.predict(X_test)

    mse = mean_squared_error(y_test, y_pred)

    print("Model trained successfully!")
    print("Mean Squared Error:", mse)

    return model
