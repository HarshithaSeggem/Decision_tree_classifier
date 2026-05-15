import pickle
from sklearn.datasets import load_iris
from sklearn.tree import DecisionTreeClassifier

# Load dataset
iris = load_iris()

X = iris.data
y = iris.target

# Create model
model = DecisionTreeClassifier()

# Train model
model.fit(X, y)

# Save model
with open("decision_tree_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("Model trained and saved successfully!")