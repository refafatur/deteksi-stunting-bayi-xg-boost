from sklearn.metrics import accuracy_score, classification_report
import joblib
import pandas as pd

df = pd.read_csv('data_balita.csv')
# lakukan preprocessing sama seperti training
X = df.drop(columns=[target_column])
y = df[target_column]

model = joblib.load('xgb_stunting_model.joblib')
preds = model.predict(X)

print("Akurasi:", accuracy_score(y, preds))
print(classification_report(y, preds))