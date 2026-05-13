# 📌 Import Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report
import pickle
import seaborn as sns
import matplotlib.pyplot as plt

# =========================
# 
#
# 📌 Load Dataset
data = pd.read_csv("Crop_recommendation.csv")

# =========================
# 📌 FEATURE SELECTION (ONLY 4 FEATURES)
# =========================
X = data[['N', 'temperature', 'ph', 'rainfall']]
y = data['label']

# =========================
# 📌 SPLIT DATA
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 📌 TRAIN MODEL
# =========================
model = RandomForestClassifier(
    n_estimators=100,
    max_depth=None,
    min_samples_split=10,
    min_samples_leaf=3,
    random_state=42
)

model.fit(X_train, y_train)

#AS📊 EVALUATION METRICS
# =========================

# 🔹 Training Metrics
train_pred = model.predict(X_train)
train_acc = accuracy_score(y_train, train_pred)
train_precision = precision_score(y_train, train_pred, average='weighted')
train_recall = recall_score(y_train, train_pred, average='weighted')

# 🔹 Testing Metrics
test_pred = model.predict(X_test)
test_acc = accuracy_score(y_test, test_pred)
test_precision = precision_score(y_test, test_pred, average='weighted')
test_recall = recall_score(y_test, test_pred, average='weighted')



# 📌 Print Results
print("\n📊 MODEL PERFORMANCE")
print("-----------------------------")

print("\n🔹 Training Metrics")
print(f"Accuracy  : {train_acc:.2f}")
print(f"Precision : {train_precision:.2f}")
print(f"Recall    : {train_recall:.2f}")

print("\n🔹 Testing Metrics")
print(f"Accuracy  : {test_acc:.2f}")
print(f"Precision : {test_precision:.2f}")
print(f"Recall    : {test_recall:.2f}")



# =========================
# 📊 CONFUSION MATRIX
# =========================

cm = confusion_matrix(y_test, test_pred)
labels = sorted(y.unique())

plt.figure(figsize=(12,10))
sns.heatmap(cm, annot=True, fmt='d',
            xticklabels=labels,
            yticklabels=labels)

plt.xlabel("Predicted Label")
plt.ylabel("True Label")
plt.title("Confusion Matrix")

plt.savefig("confusion_matrix.png")
plt.close()

print("✅ Confusion matrix saved as confusion_matrix.png")

# =========================
# 📊 FEATURE IMPORTANCE
# =========================

importance = model.feature_importances_
features = X.columns

plt.figure()
plt.bar(features, importance)
plt.title("Feature Importance")
plt.xticks(rotation=45)

plt.savefig("feature_importance.png")
plt.close()

print("✅ Feature importance graph saved!")

# =========================
# 📌 SAVE MODEL
# =========================

pickle.dump(model, open('model.pkl', 'wb'))
print("✅ Model saved successfully!")