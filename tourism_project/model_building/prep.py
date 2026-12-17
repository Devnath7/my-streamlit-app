
import pandas as pd
import os

from sklearn.model_selection import train_test_split

DATA_PATH = "tourism_project/data/tourism.csv"

# Verify dataset exists
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")

# Load dataset
df = pd.read_csv(DATA_PATH)

print("Dataset loaded successfully.")

# Remove unnecessary columns
df = df.drop(
    columns=["Unnamed: 0", "CustomerID"],
    errors="ignore"
)

# Standardize values
df["Gender"] = df["Gender"].replace({
    "Fe Male": "Female"
})

df["MaritalStatus"] = df["MaritalStatus"].replace({
    "Unmarried": "Single"
})

# Define target
target = "ProdTaken"

# Features and target
X = df.drop(columns=[target])
y = df[target]

# Train-test split
Xtrain, Xtest, ytrain, ytest = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Save files
Xtrain.to_csv("Xtrain.csv", index=False)
Xtest.to_csv("Xtest.csv", index=False)
ytrain.to_csv("ytrain.csv", index=False)
ytest.to_csv("ytest.csv", index=False)

print("Data prepared: train/test splits written.")
