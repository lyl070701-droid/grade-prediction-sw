import joblib
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split

rng = np.random.default_rng(0)
study = rng.uniform(1, 10, 300).reshape(-1, 1)
score = (50 + 5 * study + rng.normal(0, 1.5, (300, 1))).ravel()

X_train, X_test, y_train, y_test = train_test_split(study, score, test_size=0.2, random_state=0)

model = LinearRegression()
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("정확도(R2):", round(r2_score(y_test, pred) * 100, 2), "%")

joblib.dump(model, "model.joblib")
print("저장 끝!")