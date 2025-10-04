import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns

# Define column names as per `crx.names`
columns = ['A1', 'A2', 'A3', 'A4', 'A5', 'A6', 'A7', 'A8',
           'A9', 'A10', 'A11', 'A12', 'A13', 'A14', 'A15', 'Class']

# Load the dataset
df = pd.read_csv("crx.data", names=columns, na_values='?')

# Drop missing values
df.dropna(inplace=True)

# Encode categorical variables
label_encoders = {}
for col in df.columns:
    if df[col].dtype == 'object':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le

# Separate features and target
X = df.drop("Class", axis=1)
y = df["Class"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print(" Data loaded and encoded.")

# Train a Random Forest model
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))


# Original vs Counterfactual Predictions
original_pred = model.predict(X_test)
X_cf = X_test.copy()
X_cf['A1'] = 1 - X_cf['A1']
cf_pred = model.predict(X_cf)

# Find where prediction changed
cf_flip = (original_pred != cf_pred)
flip_count = np.sum(cf_flip)
flip_percent = np.mean(cf_flip) * 100

print(f" Number of decisions flipped due to gender change: {flip_count}")
print(f" Percentage of counterfactual flips: {flip_percent:.2f}%")

sns.countplot(x=cf_flip)
plt.title("Did Prediction Change After Gender Flip?")
plt.xticks([0, 1], ['No', 'Yes'])
plt.xlabel("Prediction Flipped?")
plt.ylabel("Number of Cases")
plt.show()

from fairlearn.reductions import ExponentiatedGradient, DemographicParity
from sklearn.linear_model import LogisticRegression

# A1 is sensitive feature (gender)
sensitive_feature = X_train['A1']

# Train a fair classifier
mitigator = ExponentiatedGradient(
    LogisticRegression(solver='liblinear'),
    constraints=DemographicParity(),
    eps=0.1
)

mitigator.fit(X_train, y_train, sensitive_features=sensitive_feature)

# Evaluate fairness-aware model
fair_preds = mitigator.predict(X_test)

# New accuracy
print("Fair Model Accuracy:", accuracy_score(y_test, fair_preds))
print("Fair Model Report:\n", classification_report(y_test, fair_preds))

# Compare fairness
from fairlearn.metrics import MetricFrame, selection_rate
from sklearn.metrics import accuracy_score

metric_frame = MetricFrame(
    metrics={"accuracy": accuracy_score, "selection_rate": selection_rate},
    y_true=y_test,
    y_pred=fair_preds,
    sensitive_features=X_test['A1']
)

print("\n Fairness Metrics by Gender (A1):\n")
print(metric_frame.by_group)