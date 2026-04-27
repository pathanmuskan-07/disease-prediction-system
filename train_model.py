import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import pickle

# Simple dataset
data = {
    "fever": [1,0,1,0,1,0],
    "cough": [1,1,0,0,1,0],
    "headache": [1,0,1,0,1,0],
    "fatigue": [1,0,1,0,1,0],
    "disease": ["Flu","Cold","Flu","Cold","Flu","Cold"]
}

df = pd.DataFrame(data)

X = df.drop("disease", axis=1)
y = df["disease"]

model = RandomForestClassifier()
model.fit(X, y)

# Save model
pickle.dump(model, open("model.pkl", "wb"))

print("Model created successfully")