import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.preprocessing import StandardScaler

data={
    'StudyHours':[1,2,3,4,5,6,7,8,9,10],
    'SleepHours':[8,7,6,5,4,3,2,1,0,0],
    'Score':[50,55,60,65,70,75,80,85,90,95]
}
df=pd.DataFrame(data)
X=df[['StudyHours','SleepHours']]
y=df['Score']

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

scaler=StandardScaler()
X_train=scaler.fit_transform(X_train)
X_test=scaler.transform(X_test)
model=KNeighborsRegressor(n_neighbors=3)
model.fit(X_train,y_train)
predictions=model.predict(X_test)
mse=mean_squared_error(y_test,predictions)
print("Predicted values:", predictions)
print("Mean Squared Error:", mse)