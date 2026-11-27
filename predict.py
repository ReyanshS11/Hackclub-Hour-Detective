import pickle
import sklearn
import pandas as pd

model = pickle.load(open("model.sav", 'rb'))
test = pd.read_csv("test.csv")

data = test.drop(columns=["project_id"])

pred = model.predict(data)

submission = pd.DataFrame({
    "project_id": test["project_id"],
    "hours_spend": pred
})

submission.to_csv("predictions.csv")