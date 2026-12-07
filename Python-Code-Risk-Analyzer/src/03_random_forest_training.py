"""Source code exported from notebook cell 3. Run notebook cells in order."""

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import numpy as np

# ------------------------------
# Load AST feature dataset
# ------------------------------
df = pd.read_csv("python_ast_features.csv")
print("Loaded AST features:", df.shape)

# Split features and labels
X = df.drop("label", axis=1)
y = df["label"]

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=42
)

# ------------------------------
# Hyperparameter tuning (optional but recommended)
# ------------------------------
param_grid = {
    'n_estimators': [100, 200],
    'max_depth': [10, 15, 20],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}

rf = RandomForestClassifier(random_state=42)
grid_search = GridSearchCV(
    rf, param_grid, cv=3, scoring='f1', n_jobs=-1, verbose=1
)
grid_search.fit(X_train, y_train)
best_params = grid_search.best_params_
print("Best hyperparameters:", best_params)

# Train Random Forest with best parameters
clf = RandomForestClassifier(
    **best_params,
    random_state=42
)
clf.fit(X_train, y_train)

# Save the trained model
joblib.dump(clf, "python_risk_model.pkl")
print("Random Forest model trained and saved.")

# Cross-validation evaluation
cv_scores = cross_val_score(clf, X_train, y_train, cv=5, scoring='f1')
print(f"5-fold CV F1 scores: {cv_scores}")
print(f"Mean CV F1 score: {np.mean(cv_scores):.4f}")

# Evaluate on test set
y_pred = clf.predict(X_test)
y_proba = clf.predict_proba(X_test)[:, 1]  # probability of being vulnerable

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(cm)

# Visualize confusion matrix
plt.figure(figsize=(5,4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=[0,1], yticklabels=[0,1])
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# Feature importance visualization
importances = clf.feature_importances_
feat_names = X.columns
feat_imp_df = pd.DataFrame({"feature": feat_names, "importance": importances})
feat_imp_df = feat_imp_df.sort_values(by="importance", ascending=False).head(20)  # top 20 features

plt.figure(figsize=(8,6))
sns.barplot(x="importance", y="feature", data=feat_imp_df)
plt.title("Top 20 Feature Importances")
plt.tight_layout()
plt.show()


# Add risk score to test set
X_test_copy = X_test.copy()
X_test_copy["label"] = y_test
X_test_copy["risk_score"] = y_proba

print("\nSample predictions with risk scores:")
print(X_test_copy.head())
