import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

phones = pd.read_csv("phones.csv")
# print(phones.head(10))
# print("\nrows, columns:", phones.shape)
# print(phones.isna().sum().sum(), "missing values")
# print("\n", phones["brand"].value_counts(), sep="")
# print("\n", phones["price_rs"].describe().round(), sep="")


# phones["has_box"]   = phones["has_box"].map({"no": 0, "yes": 1})
# phones["has_bill"]  = phones["has_bill"].map({"no": 0, "yes": 1})
phones["condition"] = phones["condition"].map({"fair": 1, "good": 2, "like_new": 3})
phones["age_source"] = phones["age_source"].map({"seller":1,"launch":0})
phones["ram_source"] = phones["ram_source"].map({"seller":1,"spec":0})


phones["is_apple"] = (phones["brand"] == "apple").astype(int)

X = phones.drop(columns=["price_rs"])
y = np.log(phones["price_rs"])                                    # <- Fix 2
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

num    = ["age_months", "ram_gb", "storage_gb", "condition"]
binary = ["is_apple","ram_source","age_source"]                      # <- Fix 1

scaler = StandardScaler()
train = pd.concat([pd.DataFrame(scaler.fit_transform(X_train[num]), columns=num),
                   X_train[binary].reset_index(drop=True)], axis=1)
test  = pd.concat([pd.DataFrame(scaler.transform(X_test[num]), columns=num),
                   X_test[binary].reset_index(drop=True)], axis=1)

model = LinearRegression()
model.fit(train, y_train)

pred_rs = np.exp(model.predict(test))   # back to rupees
real_rs = np.exp(y_test)
print("\n===== PART B: test phones =====")
for real, p in zip(real_rs, pred_rs):
    print(f"real Rs {real:>6.0f}   model Rs {p:>7.0f}")
print("MAE:", round(mean_absolute_error(real_rs, pred_rs)))
print("R2 :", round(r2_score(real_rs, pred_rs), 3))
# R2 stays near 0 because all 7 test phones happen to be cheap (Rs 2,800-6,000):
# with so little spread, R2 can't tell much. Trust MAE in rupees here.

print("\n--- Part B weights (exp(weight) = 'times the price') ---")
for name, w in sorted(zip(train.columns, model.coef_), key=lambda t: -abs(t[1])):
    print(f"{name:<12} {w:>6.2f}   x{np.exp(w):.2f}")
print(f"{'intercept':<12} {model.intercept_:>6.2f}   = Rs {np.exp(model.intercept_):,.0f}")





# ------------------------------------------------ STEP 10: what is MY phone worth?
# change these values to your own phone
mine = pd.DataFrame({"age_months": [12],"age_source":[1], "ram_gb": [8],"ram_source":[1], "storage_gb": [128], "condition": [2],
                     "is_apple": [0]})
mine_ready = pd.concat([pd.DataFrame(scaler.transform(mine[num]), columns=num), mine[binary]], axis=1)
print("\nMy phone is worth about Rs", round(np.exp(model.predict(mine_ready)[0])))
