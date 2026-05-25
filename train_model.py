import pandas as pd
import pickle

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_absolute_error, r2_score

# Load dataset
file_path = 'Iris.csv'
df = pd.read_csv(file_path)

# Features and target
X = df[['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm']]
y = df['PetalWidthCm']

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train model
model = DecisionTreeRegressor(random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print(f"Mean Absolute Error: {mae}")
print(f"R2 Score: {r2}")

# Save model
pickle.dump(model, open('model.pkl', 'wb'))

print("Model saved successfully!")
