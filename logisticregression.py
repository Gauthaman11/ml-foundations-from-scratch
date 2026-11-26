import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

X=np.array([[1],[2],[3],[4],[5],[6],[7],[8],[9],[10]])
y=np.array([0,0,0,0,0,1,1,1,1,1])

X_train,x_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)

model=LogisticRegression()
model.fit(X_train,y_train)
print("Model Coefficients:", model.coef_)
print("Model Intercept:", model.intercept_)

y_pred=model.predict(x_test)

print("Predicted values:", y_pred);