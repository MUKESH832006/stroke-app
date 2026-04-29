import pandas as pd
import pickle
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from imblearn.over_sampling import SMOTE

# Load dataset
data = pd.read_csv("healthcare-dataset-stroke-data.csv")

# Clean
data.drop("id", axis=1, inplace=True)
data["bmi"].fillna(data["bmi"].mean(), inplace=True)

# Encode
data = pd.get_dummies(data, drop_first=True)

# Split
X = data.drop("stroke", axis=1)
y = data["stroke"]

# Handle imbalance
smote = SMOTE()
X, y = smote.fit_resample(X, y)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

# Scale
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)

# Model
model = RandomForestClassifier(n_estimators=200)
model.fit(X_train, y_train)

# Save everything
pickle.dump(model, open("model.pkl", "wb"))
pickle.dump(scaler, open("scaler.pkl", "wb"))
pickle.dump(X.columns.tolist(), open("columns.pkl", "wb"))

print("Model saved successfully")
