import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestRegressor
import shap

# Simulate historical budget and outcome data
np.random.seed(42)
sectors = ['Primary Care', 'HIV', 'Maternal Health', 'Mental Health', 'NCDs']
data = []
for s in sectors:
    for year in range(2010, 2023):
        budget = np.random.uniform(50, 500)  # million USD
        coverage = budget * np.random.uniform(0.6, 1.2)
        mortality_reduction = np.log(budget + 1) * 0.05 - (budget * 0.001)
        data.append([s, year, budget, coverage, mortality_reduction])
df = pd.DataFrame(data, columns=['sector', 'year', 'budget', 'coverage', 'mortality_reduction'])

# Train AI model to predict outcome from budget
X = df[['budget']]
y = df['mortality_reduction']
model = RandomForestRegressor(n_estimators=100, random_state=42)
model.fit(X, y)

# Forecast impact under new scenarios
test_budgets = np.linspace(100, 600, 10).reshape(-1, 1)
predicted_impact = model.predict(test_budgets)

# Predict: "What happens if I increase NCDs budget to $350M?"
new_budget = np.array([[350]])
predicted_outcome = model.predict(new_budget)
print("Predicted Outcome:", predicted_outcome[0])

# Visualize trade-offs
plt.plot(test_budgets, predicted_impact, 'o-', label='Predicted mortality reduction')
plt.title("Health Impact vs. Budget Allocation")
plt.xlabel("Budget (Million USD)"); plt.ylabel("Mortality Reduction (%)")
plt.grid(True); plt.legend(); plt.show()

# Recommend sector priorities
df['predicted_roi'] = model.predict(X)
recommendations = df.groupby('sector')['predicted_roi'].mean().sort_values(ascending=False)
print("Budget Priority Recommendations (High ROI → Low):")
print(recommendations)

# Shap explainability
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X)
shap.summary_plot(shap_values, X, feature_names=['Budget Allocation'])
