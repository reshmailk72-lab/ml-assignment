import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

# 1. LOAD DATASET (Wine Quality - Red)
url = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
df = pd.read_csv(url, sep=';')

# 2. PREPROCESSING
# Binary Classification: Quality > 5 is 'Good' (1), else 'Poor' (0)
df['quality_bin'] = (df['quality'] > 5).astype(int)
X = df.drop(['quality', 'quality_bin'], axis=1)
y = df['quality_bin']

# Scaling (Standardization)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=7)

# 3. MODELS
models = {
    "Naive Bayes": GaussianNB(),
    "SVM (Poly)": SVC(kernel='poly', degree=3),
    "Decision Tree": DecisionTreeClassifier(criterion='entropy', max_depth=5),
    "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1)
}

# 4. EXECUTION & VISUALS
results_acc = {}

# Layout for Confusion Matrices
plt.figure(figsize=(14, 10))

for i, (name, model) in enumerate(models.items(), 1):
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    results_acc[name] = accuracy_score(y_test, y_pred)
    
    # Print Metrics
    print(f"\nReport for {name}:")
    print(classification_report(y_test, y_pred))
    
    # Visual: Confusion Matrix
    plt.subplot(2, 2, i)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='mako')
    plt.title(f'Confusion Matrix: {name}')

plt.tight_layout()
plt.show()

# 5. Visual: Model Comparison
plt.figure(figsize=(8, 5))
sns.lineplot(x=list(results_acc.keys()), y=list(results_acc.values()), marker='o', color='red')
plt.title('Model Accuracy Trend')
plt.grid(True)
plt.show()