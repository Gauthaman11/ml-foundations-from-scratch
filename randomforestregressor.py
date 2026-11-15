import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

X=np.array([[500],[600],[700],[800],[900],[1000],[1100],[1200],[1300],[1400]])
y=np.array([20,25,30,35,40,45,50,55,60,65])

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=RandomForestRegressor(n_estimators=100,max_depth=3,max_features=1,random_state=42)
model.fit(X_train,y_train)
y_pred=model.predict(X_test)
r2=r2_score(y_test,y_pred)
print("R2 Score",r2)

