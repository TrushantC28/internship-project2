# src/data_preprocessing.py
# Encodes categorical features and prepares train/test split

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

def load_and_preprocess(filepath):
    """
    Load car dataset, encode all categorical columns,
    and return train/test splits.
    """
    df = pd.read_csv(filepath)
    print(f"Loaded {len(df)} rows and {df.shape[1]} columns.")
    print(f"\nClass distribution:\n{df['evaluation'].value_counts()}")

    # ── Encode all categorical columns ─────────────────────
    # Cars dataset is fully categorical so every column needs encoding
    le = LabelEncoder()

    ordinal_maps = {
        'buying'     : {'low': 0, 'med': 1, 'high': 2, 'vhigh': 3},
        'maintenance': {'low': 0, 'med': 1, 'high': 2, 'vhigh': 3},
        'doors'      : {'2': 0, '3': 1, '4': 2, '5more': 3},
        'persons'    : {'2': 0, '4': 1, 'more': 2},
        'lug_boot'   : {'small': 0, 'med': 1, 'big': 2},
        'safety'     : {'low': 0, 'med': 1, 'high': 2},
    }

    # Apply ordinal encoding (preserves order meaning)
    for col, mapping in ordinal_maps.items():
        df[col] = df[col].map(mapping)

    # Encode target label
    df['evaluation'] = le.fit_transform(df['evaluation'])
    # acc=0, good=1, unacc=2, vgood=3

    print(f"\nEncoded class mapping: {dict(zip(le.classes_, le.transform(le.classes_)))}")

    # ── Split features and target ───────────────────────────
    X = df.drop(columns=['evaluation'])
    y = df['evaluation']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
        # stratify=y ensures equal class distribution in train and test
    )

    print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")
    return X_train, X_test, y_train, y_test, le