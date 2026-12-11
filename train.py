import pickle
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
import numpy as np

# Load REAL data (442 patients)
data = load_diabetes()
X = data.data[:, [0, 2, 6]] # We'll just use Age, BMI, and Blood Pressure to keep the UI simple
y = data.target

# Train a real model
model = LinearRegression()
model.fit(X, y)

# Save it
with open('model.pkl', 'wb') as file:
    pickle.dump(model, file)

print("SUCCESS: Real Diabetes model created!")
