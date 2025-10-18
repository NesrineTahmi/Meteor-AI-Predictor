import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
import numpy as np

df = pd.read_csv("data\Meteorite_Landings.csv")

df = df[["year", "mass (g)"]]
df = df.dropna(subset=["year", "mass (g)"])

df["year"] = df["year"].astype(int)
df = df[df["year"].between(1960, 2025)]

#get the number of meteorites per year
count_per_year = df.groupby("year")["mass (g)"].count().reset_index(name="Count")

print(count_per_year[count_per_year["Count"] > 100])


#linear regression

x = count_per_year["year"].values.reshape(-1, 1) 
y = count_per_year["Count"].values

modal = LinearRegression()
modal.fit(x, y)

print("Slope (coef):", modal.coef_[0])
print("Intercept:", modal.intercept_)

future_years = np.array([[2026], [2027], [2028], [2029], [2030]])
predictions = modal.predict(future_years)

for year, pred in zip(future_years.flatten(), predictions):
    print(f"{year}: {pred:.2f} meteorites (predicted)")


plt.figure(figsize=(10,5))
plt.scatter(x, y, color="blue", label="Real Data")
plt.plot(x, modal.predict(x), color="red", label="Regression Line")
plt.scatter(future_years, predictions, color="green", label="Predictions")
plt.legend()
plt.xlabel("Year")
plt.ylabel("Meteorite Count")
plt.title("Meteorite Counts + Future Predictions")
plt.show()

