import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler

def preprocess_uploaded_csv(df, label_col="class"):
    # Select numeric columns + label if not numeric
    numeric_cols = [col for col in df.columns if pd.api.types.is_numeric_dtype(df[col])]
    if label_col not in numeric_cols and label_col in df.columns:
        numeric_cols.append(label_col)

    X = df[numeric_cols].copy()
    y = None; le = None
    if label_col in X.columns:
        y = X[label_col].astype(str)
        del X[label_col]
        le = LabelEncoder(); y = le.fit_transform(y)
    X = X.apply(pd.to_numeric, errors="coerce").fillna(0).astype("float32")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    return X_scaled, y, le, list(X.columns)
