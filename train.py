import pandas as pd, joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

df = pd.read_csv("data.csv", header=None)
X, y = df.iloc[:, 1:], df.iloc[:, 0]
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y)
clf = RandomForestClassifier(n_estimators=200).fit(Xtr, ytr)
print("acc:", clf.score(Xte, yte))
joblib.dump(clf, "sign_clf.joblib")