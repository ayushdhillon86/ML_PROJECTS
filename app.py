import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import LeaveOneOut, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

st.set_page_config(page_title="Used Phone Price Predictor", page_icon="📱")

COND = {"fair": 1, "good": 2, "like_new": 3}
FEATURES = ["age_months", "ram_gb", "storage_gb", "condition",
            "is_apple", "ram_source", "age_source"]


@st.cache_resource
def train():
    df = pd.read_csv("phones.csv")
    df["condition"] = df["condition"].map(COND)
    df["age_source"] = df["age_source"].map({"seller": 1, "launch": 0})
    df["ram_source"] = df["ram_source"].map({"seller": 1, "spec": 0})
    df["is_apple"] = (df["brand"] == "apple").astype(int)

    X, y = df[FEATURES], np.log(df["price_rs"])
    pipe = make_pipeline(StandardScaler(), LinearRegression())

    # Honest error estimate: every phone is predicted by a model that never saw it
    loo = np.exp(cross_val_predict(pipe, X, y, cv=LeaveOneOut()))
    pipe.fit(X, y)
    return pipe, df, loo


pipe, df, loo = train()

st.title("📱 Used Phone Price Predictor")
st.caption(f"Linear Regression trained on {len(df)} used phones I collected myself.")

c1, c2 = st.columns(2)
age = c1.slider("Age (months)", 0, 60, 12)
ram = c1.selectbox("RAM (GB)", [2, 3, 4, 6, 8, 12], index=4)
storage = c2.selectbox("Storage (GB)", [32, 64, 128, 256, 512], index=2)
cond = c2.selectbox("Condition", list(COND), index=1)
apple = st.checkbox("iPhone")

row = pd.DataFrame([{
    "age_months": age, "ram_gb": ram, "storage_gb": storage,
    "condition": COND[cond], "is_apple": int(apple),
    "ram_source": 1, "age_source": 1,   # seller-reported, same as in my script
}])[FEATURES]

price = float(np.exp(pipe.predict(row)[0]))
mae = mean_absolute_error(df["price_rs"], loo)

st.metric("Estimated price", f"Rs {price:,.0f}")
st.caption(f"Typical error (leave-one-out MAE): about Rs {mae:,.0f}")

# Warn when the input is outside what the model has seen
for col, val, label in [("age_months", age, "age"),
                        ("ram_gb", ram, "RAM"),
                        ("storage_gb", storage, "storage")]:
    lo, hi = df[col].min(), df[col].max()
    if not lo <= val <= hi:
        st.warning(f"Your {label} is outside the training data ({lo:g}-{hi:g}), "
                   "so this estimate may be unreliable.")

st.caption(f"Training prices range from Rs {df['price_rs'].min():,.0f} "
           f"to Rs {df['price_rs'].max():,.0f}.")

with st.expander("How good is the model?"):
    chart = pd.DataFrame({"real price": df["price_rs"], "predicted price": loo})
    st.scatter_chart(chart, x="real price", y="predicted price")
    st.caption("Each dot is one phone, predicted by a model that never saw it.")
