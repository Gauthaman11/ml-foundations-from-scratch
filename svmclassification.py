import pandas as pd
from sklearn.svm import SVC
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.preprocessing import StandardScaler

data={
    'Study Hours': [2.5, 5.1, 3.2, 8.5, 3.5, 1.5, 9.2, 5.5, 8.3, 2.7],
    'Test Score': [21, 47, 27, 75, 30, 20, 88, 60, 81, 25],
    'Pass': [0, 1, 0, 1, 0, 0, 1, 1, 1, 0]
}

df = pd.DataFrame(data)

X = df[['Study Hours', 'Test Score']]
y = df['Pass']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model=SVC(kernel='rbf', C=1.0)

predictor=model.fit(X_train, y_train)

y_pred = predictor.predict(X_test)

print("Actual values:", y_test.values)
print("Predicted values:", y_pred)
print("Accuracy:", predictor.score(X_test, y_test))
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))




