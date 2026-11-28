import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.preprocessing import StandardScaler

data={
    'StudyHours':[1,2,3,4,5,6,7,8,9,10],
    'SleepHours':[8,7,6,5,4,3,2,1,0,0],
    'Pass':[0,0,0,0,0,1,1,1,1,1]
}

df=pd.DataFrame(data)

X=df[['StudyHours','SleepHours']]
y=df['Pass']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

x_scaler=StandardScaler()
X_train=x_scaler.fit_transform(X_train)
x_test=x_scaler.transform(X_test)

model=KNeighborsClassifier(n_neighbors=3)
model.fit(X_train,y_train)
predictions=model.predict(x_test)

print("Predicted values:", predictions)
accuracy=accuracy_score(y_test,predictions)
print("Accuracy:", accuracy)