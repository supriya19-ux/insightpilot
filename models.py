"""RFM segmentation, churn prediction and revenue forecasting."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

FEATURES = ["recency", "frequency", "monetary", "avg_order", "tenure"]

def rfm(orders, as_of):
    past = orders[orders.order_date <= as_of]
    t = past.groupby("customer_id").agg(
        last=("order_date", "max"), first=("order_date", "min"),
        frequency=("order_id", "count"), monetary=("amount", "sum"),
        avg_order=("amount", "mean"))
    t["recency"] = (as_of - t["last"]).dt.days
    t["tenure"] = (as_of - t["first"]).dt.days
    return t[FEATURES]

def segment(table, k=4):
    x = StandardScaler().fit_transform(np.log1p(table[["recency", "frequency", "monetary"]]))
    out = table.copy()
    out["segment"] = KMeans(k, n_init=10, random_state=42).fit_predict(x).astype(str)
    return out

def churn(orders, horizon=90):
    """Features use data before the cutoff; labels use data after it (no leakage)."""
    end = orders.order_date.max()
    cutoff = end - pd.Timedelta(days=horizon)
    x = rfm(orders, cutoff)
    x = x[x.recency <= 120]   # only customers still active at the cutoff
    later = set(orders[orders.order_date > cutoff].customer_id)
    y = (~x.index.isin(later)).astype(int)
    xtr, xte, ytr, yte = train_test_split(x, y, test_size=0.25, stratify=y, random_state=42)
    model = RandomForestClassifier(n_estimators=200, min_samples_leaf=10, random_state=42)
    model.fit(xtr, ytr)
    auc = roc_auc_score(yte, model.predict_proba(xte)[:, 1])
    now = rfm(orders, end)
    now = now[now.recency <= 120].copy()
    now["churn_risk"] = model.predict_proba(now[FEATURES])[:, 1]
    importance = pd.Series(model.feature_importances_, index=FEATURES).sort_values()
    return now.sort_values("churn_risk", ascending=False), auc, importance

def forecast(orders, weeks=8):
    """Trend + yearly seasonality, checked against a naive baseline on a holdout."""
    s = orders.set_index("order_date").amount.resample("W").sum().iloc[1:-1]
    def features(dates):
        t = (dates - s.index[0]).days.values / 7
        w = 2 * np.pi * dates.dayofyear.values / 365.25
        return np.column_stack([t, np.sin(w), np.cos(w), np.sin(2*w), np.cos(2*w)])
    train, test = s[:-weeks], s[-weeks:]
    pred = Ridge().fit(features(train.index), train).predict(features(test.index))
    mape = float(np.mean(np.abs(pred - test) / test) * 100)
    naive = float(np.mean(np.abs(train.iloc[-1] - test) / test) * 100)
    future = pd.date_range(s.index[-1], periods=weeks + 1, freq="W")[1:]
    values = Ridge().fit(features(s.index), s).predict(features(future))
    return s, pd.Series(values, index=future), mape, naive
