import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.ensemble import (
    RandomForestClassifier, GradientBoostingClassifier,
    RandomForestRegressor, GradientBoostingRegressor
)
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, mean_absolute_error,
    mean_squared_error, r2_score
)

st.set_page_config(page_title="Delivery Delay & Dynamic ETA", layout="wide")


@st.cache_data
def generate_logistics_data(n_orders=1800, seed=42):
    """Generates realistic e-commerce shipment data for both classification & regression."""
    rng = np.random.default_rng(seed)

    distance_km = rng.integers(15, 2200, size=n_orders)
    weight_kg = rng.uniform(0.3, 25.0, size=n_orders).round(2)
    shipping_mode = rng.choice(
        ["Standard", "Express", "Same-Day"], size=n_orders, p=[0.55, 0.35, 0.10]
    )
    carrier = rng.choice(
        ["BlueDart", "Delhivery", "EcomExpress", "XpressBees"],
        size=n_orders, p=[0.28, 0.30, 0.22, 0.20]
    )
    weather = rng.choice(
        ["Clear", "Rainy", "Storm", "Fog"], size=n_orders, p=[0.60, 0.22, 0.08, 0.10]
    )
    priority = rng.choice(["Low", "Medium", "High"], size=n_orders, p=[0.40, 0.40, 0.20])
    warehouse_load = rng.integers(35, 100, size=n_orders)  # % capacity

    # Promised SLA (hours) by shipping mode
    sla_map = {"Same-Day": 18, "Express": 48, "Standard": 96}
    promised_hours = np.array([sla_map[m] for m in shipping_mode], dtype=float)

    # Realistic actual delivery time (hours)
    carrier_penalty = np.select(
        [carrier == "BlueDart", carrier == "Delhivery", carrier == "EcomExpress"],
        [-4.0, 2.5, 6.0], default=4.5
    )
    weather_penalty = np.select(
        [weather == "Clear", weather == "Rainy", weather == "Fog", weather == "Storm"],
        [0.0, 9.0, 11.0, 24.0], default=0.0
    )
    mode_speed = np.select(
        [shipping_mode == "Same-Day", shipping_mode == "Express"],
        [0.012, 0.022], default=0.036
    )
    priority_bonus = np.select([priority == "High", priority == "Medium"], [-6.0, -2.0], default=0.0)

    actual_hours = (
        8.0
        + distance_km * mode_speed
        + weight_kg * 0.45
        + (warehouse_load - 50) * 0.35
        + carrier_penalty
        + weather_penalty
        + priority_bonus
        + rng.normal(0, 5.5, size=n_orders)
    )
    actual_hours = np.clip(actual_hours, 4.0, 240.0).round(1)
    is_delayed = (actual_hours > promised_hours).astype(int)

    return pd.DataFrame({
        "DistanceKm": distance_km,
        "WeightKg": weight_kg,
        "ShippingMode": shipping_mode,
        "Carrier": carrier,
        "Weather": weather,
        "Priority": priority,
        "WarehouseLoadPct": warehouse_load,
        "PromisedHours": promised_hours,
        "ActualDeliveryHours": actual_hours,
        "IsDelayed": is_delayed
    })


@st.cache_resource
def train_dual_pipelines(df):
    feature_cols = [
        "DistanceKm", "WeightKg", "ShippingMode",
        "Carrier", "Weather", "Priority", "WarehouseLoadPct"
    ]
    num_cols = ["DistanceKm", "WeightKg", "WarehouseLoadPct"]
    cat_cols = ["ShippingMode", "Carrier", "Weather", "Priority"]

    X = df[feature_cols]
    y_cls = df["IsDelayed"]
    y_reg = df["ActualDeliveryHours"]

    X_train, X_test, y_cls_train, y_cls_test, y_reg_train, y_reg_test = train_test_split(
        X, y_cls, y_reg, test_size=0.2, random_state=42, stratify=y_cls
    )

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), cat_cols)
    ])

    # --- 1. Classification Models (Delayed vs On-Time) ---
    classifiers = {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=140, max_depth=10, random_state=42),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=120, random_state=42)
    }

    cls_pipes, cls_rows = {}, []
    for name, clf in classifiers.items():
        pipe = Pipeline([("prep", preprocessor), ("model", clf)])
        pipe.fit(X_train, y_cls_train)
        preds = pipe.predict(X_test)
        probs = pipe.predict_proba(X_test)[:, 1]
        cls_pipes[name] = {"pipeline": pipe, "cm": confusion_matrix(y_cls_test, preds)}
        cls_rows.append({
            "Model": name,
            "Accuracy": round(accuracy_score(y_cls_test, preds), 3),
            "Precision": round(precision_score(y_cls_test, preds), 3),
            "Recall": round(recall_score(y_cls_test, preds), 3),
            "F1-Score": round(f1_score(y_cls_test, preds), 3),
            "ROC-AUC": round(roc_auc_score(y_cls_test, probs), 3)
        })
    cls_metrics = pd.DataFrame(cls_rows).sort_values("ROC-AUC", ascending=False)

    # --- 2. Regression Models (Dynamic ETA in Hours) ---
    regressors = {
        "Ridge Regression": Ridge(alpha=1.0),
        "Random Forest": RandomForestRegressor(n_estimators=140, max_depth=12, random_state=42),
        "Gradient Boosting": GradientBoostingRegressor(n_estimators=120, random_state=42)
    }

    reg_pipes, reg_rows = {}, []
    for name, reg in regressors.items():
        pipe = Pipeline([("prep", preprocessor), ("model", reg)])
        pipe.fit(X_train, y_reg_train)
        preds = pipe.predict(X_test)
        rmse = float(np.sqrt(mean_squared_error(y_reg_test, preds)))
        reg_pipes[name] = {"pipeline": pipe, "y_test": y_reg_test, "y_pred": preds}
        reg_rows.append({
            "Model": name,
            "MAE (Hours)": round(mean_absolute_error(y_reg_test, preds), 2),
            "RMSE (Hours)": round(rmse, 2),
            "R2 Score": round(r2_score(y_reg_test, preds), 3)
        })
    reg_metrics = pd.DataFrame(reg_rows).sort_values("RMSE (Hours)", ascending=True)

    return cls_pipes, cls_metrics, reg_pipes, reg_metrics


# --- Main Dashboard ---
st.title("E-Commerce Delivery Delay & Dynamic ETA Predictor")
st.caption("Dual Supervised ML System: Classification (Delay Risk) + Regression (Exact Delivery ETA)")

df = generate_logistics_data()
cls_pipes, cls_metrics, reg_pipes, reg_metrics = train_dual_pipelines(df)

best_cls = cls_metrics.iloc[0]["Model"]
best_reg = reg_metrics.iloc[0]["Model"]

# Top KPIs
k1, k2, k3, k4 = st.columns(4)
k1.metric("Total Shipments", f"{len(df):,}")
k2.metric("Overall Delay Rate", f"{df['IsDelayed'].mean() * 100:.1f}%")
k3.metric("Best Classifier (ROC-AUC)", f"{cls_metrics.iloc[0]['ROC-AUC']:.3f}")
k4.metric("Best Regressor (MAE)", f"{reg_metrics.iloc[0]['MAE (Hours)']:.1f} hrs")

tab1, tab2, tab3 = st.tabs([
    "Live Shipment Simulator",
    "Model Benchmarking",
    "Logistics Analytics & Data"
])

# --- TAB 1: LIVE DUAL SIMULATOR ---
with tab1:
    st.subheader("Predict Delay Risk & Dynamic ETA for a New Order")
    m1, m2 = st.columns(2)
    chosen_cls = m1.selectbox(
        "Classification Model (Delay Risk)",
        list(cls_pipes.keys()),
        index=list(cls_pipes.keys()).index(best_cls)
    )
    chosen_reg = m2.selectbox(
        "Regression Model (Exact ETA)",
        list(reg_pipes.keys()),
        index=list(reg_pipes.keys()).index(best_reg)
    )

    with st.form("shipment_form"):
        c1, c2, c3 = st.columns(3)
        dist = c1.slider("Shipping Distance (km)", 15, 2200, 650)
        weight = c2.slider("Package Weight (kg)", 0.5, 25.0, 3.5, 0.5)
        load = c3.slider("Warehouse Load (%)", 35, 100, 75)

        c4, c5, c6, c7 = st.columns(4)
        mode = c4.selectbox("Shipping Mode", ["Standard", "Express", "Same-Day"])
        carrier = c5.selectbox("Carrier", ["BlueDart", "Delhivery", "EcomExpress", "XpressBees"])
        weather = c6.selectbox("Weather Forecast", ["Clear", "Rainy", "Fog", "Storm"])
        priority = c7.selectbox("Order Priority", ["Low", "Medium", "High"])

        run_pred = st.form_submit_button("Predict Delay & ETA", type="primary")

    if run_pred:
        sample = pd.DataFrame([{
            "DistanceKm": dist,
            "WeightKg": weight,
            "ShippingMode": mode,
            "Carrier": carrier,
            "Weather": weather,
            "Priority": priority,
            "WarehouseLoadPct": load
        }])

        delay_prob = cls_pipes[chosen_cls]["pipeline"].predict_proba(sample)[0][1]
        eta_hours = float(reg_pipes[chosen_reg]["pipeline"].predict(sample)[0])
        sla_hours = {"Same-Day": 18, "Express": 48, "Standard": 96}[mode]

        st.divider()
        r1, r2, r3 = st.columns(3)
        r1.metric("Delay Probability", f"{delay_prob * 100:.1f}%")
        r2.metric("Predicted Dynamic ETA", f"{eta_hours:.1f} hrs ({eta_hours / 24:.1f} days)")
        r3.metric("Promised SLA", f"{sla_hours} hrs", delta=f"{eta_hours - sla_hours:+.1f} hrs vs SLA", delta_color="inverse")

        if delay_prob >= 0.60:
            st.error("**High Delay Risk:** Recommend upgrading carrier, rerouting from a lower-load hub, or sending a proactive ETA update.")
        elif delay_prob >= 0.35:
            st.warning("**Moderate Delay Risk:** Monitor transit checkpoints closely.")
        else:
            st.success("**On-Time Expected:** Shipment is projected to meet its delivery SLA.")

# --- TAB 2: MODEL BENCHMARKING ---
with tab2:
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("1. Classification Models (Delay Detection)")
        st.dataframe(cls_metrics, width="stretch", hide_index=True)

        cm = cls_pipes[best_cls]["cm"]
        fig1, ax1 = plt.subplots(figsize=(4.5, 3.5))
        ax1.imshow(cm, cmap="Blues")
        ax1.set_xticks([0, 1])
        ax1.set_yticks([0, 1])
        ax1.set_xticklabels(["Pred On-Time", "Pred Delayed"])
        ax1.set_yticklabels(["Actual On-Time", "Actual Delayed"])
        for i in range(2):
            for j in range(2):
                ax1.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=12)
        ax1.set_title(f"{best_cls} — Confusion Matrix")
        st.pyplot(fig1)

    with col_right:
        st.subheader("2. Regression Models (Dynamic ETA)")
        st.dataframe(reg_metrics, width="stretch", hide_index=True)

        y_t = reg_pipes[best_reg]["y_test"]
        y_p = reg_pipes[best_reg]["y_pred"]
        fig2, ax2 = plt.subplots(figsize=(4.8, 3.5))
        ax2.scatter(y_t, y_p, alpha=0.45, s=18, color="#2E86AB")
        lims = [min(y_t.min(), y_p.min()), max(y_t.max(), y_p.max())]
        ax2.plot(lims, lims, "r--", linewidth=1.5, label="Perfect Prediction")
        ax2.set_xlabel("Actual Delivery Hours")
        ax2.set_ylabel("Predicted Delivery Hours")
        ax2.set_title(f"{best_reg} — Actual vs. Predicted ETA")
        ax2.legend()
        st.pyplot(fig2)

# --- TAB 3: LOGISTICS ANALYTICS & DATA ---
with tab3:
    a1, a2 = st.columns(2)

    with a1:
        st.subheader("Delay Rate by Carrier (%)")
        carrier_delay = (df.groupby("Carrier")["IsDelayed"].mean() * 100).sort_values()
        fig3, ax3 = plt.subplots(figsize=(5.5, 3.5))
        carrier_delay.plot(kind="barh", ax=ax3, color="#E07A5F")
        ax3.set_xlabel("Delay Rate (%)")
        ax3.set_ylabel("")
        st.pyplot(fig3)

    with a2:
        st.subheader("Delay Rate by Weather (%)")
        weather_delay = (df.groupby("Weather")["IsDelayed"].mean() * 100).sort_values()
        fig4, ax4 = plt.subplots(figsize=(5.5, 3.5))
        weather_delay.plot(kind="barh", ax=ax4, color="#3D5A80")
        ax4.set_xlabel("Delay Rate (%)")
        ax4.set_ylabel("")
        st.pyplot(fig4)

    st.subheader("Top ETA Drivers (Random Forest Feature Importance)")
    rf_reg = reg_pipes["Random Forest"]["pipeline"]
    feat_names = [f.replace("num__", "").replace("cat__", "") for f in rf_reg.named_steps["prep"].get_feature_names_out()]
    imp_df = pd.DataFrame({
        "Feature": feat_names,
        "Importance": rf_reg.named_steps["model"].feature_importances_
    }).sort_values("Importance", ascending=True).tail(10)

    fig5, ax5 = plt.subplots(figsize=(7, 3.5))
    ax5.barh(imp_df["Feature"], imp_df["Importance"], color="#2A9D8F")
    ax5.set_xlabel("Importance Score")
    st.pyplot(fig5)

    st.subheader("Shipment Dataset Preview")
    st.dataframe(df.head(50), width="stretch", hide_index=True)
