import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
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

st.set_page_config(
    page_title="Delivery Delay & Dynamic ETA Dashboard",
    layout="wide"
)


@st.cache_data
def generate_logistics_data(n_orders=1800, seed=42):
    """Generates realistic e-commerce shipment data for classification & regression."""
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
    warehouse_load = rng.integers(35, 100, size=n_orders)

    sla_map = {"Same-Day": 18, "Express": 48, "Standard": 96}
    promised_hours = np.array([sla_map[m] for m in shipping_mode], dtype=float)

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
    priority_bonus = np.select(
        [priority == "High", priority == "Medium"], [-6.0, -2.0], default=0.0
    )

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
        "IsDelayed": is_delayed,
        "Status": np.where(is_delayed == 1, "Delayed", "On-Time")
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

    # 1. Classification Models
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

    # 2. Regression Models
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


# --- Load Data & Train Models ---
df = generate_logistics_data()
cls_pipes, cls_metrics, reg_pipes, reg_metrics = train_dual_pipelines(df)
best_cls = cls_metrics.iloc[0]["Model"]
best_reg = reg_metrics.iloc[0]["Model"]

# --- Interactive Sidebar Filters ---
with st.sidebar:
    st.header("Dashboard Filters")
    st.caption("Filter the Analytics Dashboard charts in real time.")

    sel_carriers = st.multiselect(
        "Carrier", options=sorted(df["Carrier"].unique()), default=sorted(df["Carrier"].unique())
    )
    sel_modes = st.multiselect(
        "Shipping Mode", options=sorted(df["ShippingMode"].unique()), default=sorted(df["ShippingMode"].unique())
    )
    sel_weather = st.multiselect(
        "Weather Condition", options=sorted(df["Weather"].unique()), default=sorted(df["Weather"].unique())
    )
    dist_range = st.slider(
        "Distance Range (km)",
        int(df["DistanceKm"].min()),
        int(df["DistanceKm"].max()),
        (int(df["DistanceKm"].min()), int(df["DistanceKm"].max()))
    )

filtered_df = df[
    (df["Carrier"].isin(sel_carriers)) &
    (df["ShippingMode"].isin(sel_modes)) &
    (df["Weather"].isin(sel_weather)) &
    (df["DistanceKm"].between(dist_range[0], dist_range[1]))
]

# --- Header ---
st.title("E-Commerce Delivery Delay & Dynamic ETA Dashboard")
st.caption("Interactive Logistics Analytics + Dual Supervised ML (Classification & Regression)")

tab1, tab2, tab3 = st.tabs([
    "Interactive Analytics Dashboard",
    "Live Prediction Simulator",
    "ML Model Performance"
])

# =========================================================
# TAB 1: INTERACTIVE ANALYTICS DASHBOARD
# =========================================================
with tab1:
    if filtered_df.empty:
        st.warning("No shipments match your current sidebar filters. Select at least one option per filter.")
    else:
        # Dynamic KPI Cards
        delay_rate = filtered_df["IsDelayed"].mean() * 100
        ontime_rate = 100 - delay_rate
        avg_eta = filtered_df["ActualDeliveryHours"].mean()

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Filtered Shipments", f"{len(filtered_df):,}")
        k2.metric("On-Time SLA Rate", f"{ontime_rate:.1f}%")
        k3.metric("Delay Rate", f"{delay_rate:.1f}%")
        k4.metric("Avg Delivery Time", f"{avg_eta:.1f} hrs")

        st.divider()

        # Row 1: Stacked Bar + Heatmap
        r1c1, r1c2 = st.columns(2)

        with r1c1:
            carrier_counts = (
                filtered_df.groupby(["Carrier", "Status"]).size().reset_index(name="Shipments")
            )
            fig_carrier = px.bar(
                carrier_counts,
                x="Carrier",
                y="Shipments",
                color="Status",
                barmode="group",
                color_discrete_map={"On-Time": "#2A9D8F", "Delayed": "#E76F51"},
                title="On-Time vs. Delayed Shipments by Carrier"
            )
            fig_carrier.update_layout(legend_title_text="Delivery Status")
            st.plotly_chart(fig_carrier, use_container_width=True)

        with r1c2:
            heat_df = (
                filtered_df.pivot_table(
                    index="Carrier", columns="Weather", values="IsDelayed", aggfunc="mean"
                ) * 100
            ).round(1)
            fig_heat = px.imshow(
                heat_df,
                text_auto=True,
                color_continuous_scale="RdYlGn_r",
                aspect="auto",
                labels=dict(x="Weather Condition", y="Carrier", color="Delay %"),
                title="Delay Rate (%) Heatmap: Carrier vs. Weather"
            )
            st.plotly_chart(fig_heat, use_container_width=True)

        # Row 2: Scatter Plot + Box Plot
        r2c1, r2c2 = st.columns(2)

        with r2c1:
            fig_scatter = px.scatter(
                filtered_df,
                x="DistanceKm",
                y="ActualDeliveryHours",
                color="Status",
                hover_data=["Carrier", "ShippingMode", "Weather", "WarehouseLoadPct"],
                color_discrete_map={"On-Time": "#2A9D8F", "Delayed": "#E76F51"},
                opacity=0.65,
                title="Distance vs. Actual Delivery Time (Hover for Order Details)"
            )
            fig_scatter.update_layout(
                xaxis_title="Shipping Distance (km)",
                yaxis_title="Actual Delivery Time (Hours)"
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        with r2c2:
            fig_box = px.box(
                filtered_df,
                x="ShippingMode",
                y="ActualDeliveryHours",
                color="Status",
                color_discrete_map={"On-Time": "#2A9D8F", "Delayed": "#E76F51"},
                title="Delivery Time Distribution by Shipping Mode"
            )
            fig_box.update_layout(
                xaxis_title="Shipping Mode",
                yaxis_title="Delivery Time (Hours)"
            )
            st.plotly_chart(fig_box, use_container_width=True)

        # Row 3: Warehouse Load Impact Trend
        load_df = filtered_df.copy()
        load_df["LoadBin"] = pd.cut(
            load_df["WarehouseLoadPct"],
            bins=[30, 50, 65, 80, 100],
            labels=["35–50%", "51–65%", "66–80%", "81–100%"]
        )
        load_summary = (
            load_df.groupby("LoadBin", observed=False)["IsDelayed"]
            .mean()
            .mul(100)
            .reset_index(name="DelayRatePct")
            .round(1)
        )
        fig_load = px.line(
            load_summary,
            x="LoadBin",
            y="DelayRatePct",
            markers=True,
            text="DelayRatePct",
            title="Impact of Warehouse Capacity Load on Delay Rate (%)"
        )
        fig_load.update_traces(textposition="top center", line=dict(width=3, color="#264653"))
        fig_load.update_layout(xaxis_title="Warehouse Load Bucket", yaxis_title="Delay Rate (%)")
        st.plotly_chart(fig_load, use_container_width=True)

# =========================================================
# TAB 2: LIVE PREDICTION SIMULATOR
# =========================================================
with tab2:
    st.subheader("Real-Time Shipment Delay Risk & Dynamic ETA Predictor")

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
        dist = c1.slider("Shipping Distance (km)", 15, 2200, 750)
        weight = c2.slider("Package Weight (kg)", 0.5, 25.0, 4.0, 0.5)
        load = c3.slider("Warehouse Load (%)", 35, 100, 82)

        c4, c5, c6, c7 = st.columns(4)
        mode = c4.selectbox("Shipping Mode", ["Standard", "Express", "Same-Day"])
        carrier = c5.selectbox("Carrier", ["BlueDart", "Delhivery", "EcomExpress", "XpressBees"])
        weather = c6.selectbox("Weather Forecast", ["Clear", "Rainy", "Fog", "Storm"])
        priority = c7.selectbox("Order Priority", ["Low", "Medium", "High"])

        run_pred = st.form_submit_button("Run Prediction", type="primary")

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

        delay_prob = cls_pipes[chosen_cls]["pipeline"].predict_proba(sample)[0][1] * 100
        eta_hours = float(reg_pipes[chosen_reg]["pipeline"].predict(sample)[0])
        sla_hours = {"Same-Day": 18, "Express": 48, "Standard": 96}[mode]

        st.divider()
        g1, g2 = st.columns(2)

        with g1:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=round(delay_prob, 1),
                number={"suffix": "%"},
                title={"text": "Predicted Delay Risk"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#264653"},
                    "steps": [
                        {"range": [0, 35], "color": "#A8DADC"},
                        {"range": [35, 65], "color": "#F4A261"},
                        {"range": [65, 100], "color": "#E76F51"}
                    ]
                }
            ))
            fig_gauge.update_layout(height=320)
            st.plotly_chart(fig_gauge, use_container_width=True)

        with g2:
            fig_sla = go.Figure(go.Bar(
                x=["Promised SLA", "Predicted Dynamic ETA"],
                y=[sla_hours, round(eta_hours, 1)],
                text=[f"{sla_hours} hrs", f"{eta_hours:.1f} hrs"],
                textposition="auto",
                marker_color=["#457B9D", "#E76F51" if eta_hours > sla_hours else "#2A9D8F"]
            ))
            fig_sla.update_layout(
                title=f"Promised SLA vs. Predicted ETA ({eta_hours / 24:.1f} days)",
                yaxis_title="Hours",
                height=320
            )
            st.plotly_chart(fig_sla, use_container_width=True)

        if delay_prob >= 60:
            st.error("**High Delay Risk:** Switch carrier, prioritize dispatch, or notify the customer proactively.")
        elif delay_prob >= 35:
            st.warning("**Moderate Delay Risk:** Monitor transit milestones closely.")
        else:
            st.success("**Low Delay Risk:** Shipment is on track to beat its promised SLA.")

# =========================================================
# TAB 3: ML MODEL PERFORMANCE & EXPLAINABILITY
# =========================================================
with tab3:
    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("Classification Benchmark (Delay Prediction)")
        st.dataframe(cls_metrics, width="stretch", hide_index=True)

        cm = cls_pipes[best_cls]["cm"]
        fig_cm = px.imshow(
            cm,
            text_auto=True,
            x=["Pred On-Time", "Pred Delayed"],
            y=["Actual On-Time", "Actual Delayed"],
            color_continuous_scale="Blues",
            title=f"{best_cls} — Confusion Matrix"
        )
        st.plotly_chart(fig_cm, use_container_width=True)

    with col_r:
        st.subheader("Regression Benchmark (Dynamic ETA)")
        st.dataframe(reg_metrics, width="stretch", hide_index=True)

        y_t = reg_pipes[best_reg]["y_test"]
        y_p = reg_pipes[best_reg]["y_pred"]
        fig_reg = px.scatter(
            x=y_t,
            y=y_p,
            opacity=0.55,
            labels={"x": "Actual Delivery Hours", "y": "Predicted Delivery Hours"},
            title=f"{best_reg} — Actual vs. Predicted ETA"
        )
        lims = [min(y_t.min(), y_p.min()), max(y_t.max(), y_p.max())]
        fig_reg.add_trace(go.Scatter(
            x=lims, y=lims, mode="lines",
            line=dict(color="red", dash="dash"), name="Perfect Fit"
        ))
        st.plotly_chart(fig_reg, use_container_width=True)

    st.subheader("Top ETA Drivers (Random Forest Feature Importance)")
    rf_reg = reg_pipes["Random Forest"]["pipeline"]
    feat_names = [
        f.replace("num__", "").replace("cat__", "")
        for f in rf_reg.named_steps["prep"].get_feature_names_out()
    ]
    imp_df = pd.DataFrame({
        "Feature": feat_names,
        "Importance": rf_reg.named_steps["model"].feature_importances_
    }).sort_values("Importance", ascending=True).tail(10)

    fig_imp = px.bar(
        imp_df,
        x="Importance",
        y="Feature",
        orientation="h",
        color="Importance",
        color_continuous_scale="Teal",
        title="Top 10 Features Driving Delivery Time"
    )
    st.plotly_chart(fig_imp, use_container_width=True)
