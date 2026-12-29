import plotly.express as px
import streamlit as st
from src import ai, data, db, models

st.set_page_config(page_title="InsightPilot", layout="wide")

@st.cache_resource
def load():
    customers, orders = data.generate()
    return orders, db.connect(customers, orders)

orders, con = load()
st.title("InsightPilot: AI Customer Analytics")
overview, segments, risk, future, chat = st.tabs(
    ["Overview", "Segments", "Churn", "Forecast", "Ask AI"])

with overview:
    a, b, c = st.columns(3)
    a.metric("Revenue", f"₹{orders.amount.sum()/1e6:.1f}M")
    b.metric("Orders", f"{len(orders):,}")
    c.metric("Customers", f"{orders.customer_id.nunique():,}")
    monthly = db.query_df(con, "SELECT date_trunc('month', order_date) AS month, "
                          "SUM(amount) AS revenue FROM orders GROUP BY 1 ORDER BY 1")
    st.plotly_chart(px.line(monthly, x="month", y="revenue"))

with segments:
    seg = models.segment(models.rfm(orders, orders.order_date.max()))
    st.plotly_chart(px.scatter(seg, x="recency", y="monetary", color="segment", log_y=True))
    st.dataframe(seg.groupby("segment")[["recency", "frequency", "monetary"]].mean().round(1))

with risk:
    table, auc, importance = models.churn(orders)
    st.metric("Holdout ROC-AUC", f"{auc:.2f}")
    st.plotly_chart(px.bar(importance, orientation="h", title="What drives the prediction"))
    st.dataframe(table.head(50))
    st.download_button("Download at-risk list", table.head(200).to_csv(), "at_risk.csv")

with future:
    history, pred, mape, naive = models.forecast(orders)
    a, b = st.columns(2)
    a.metric("Model error (MAPE)", f"{mape:.1f}%")
    b.metric("Naive baseline error", f"{naive:.1f}%")
    fig = px.line(x=history.index, y=history.values, labels={"x": "week", "y": "revenue"})
    fig.add_scatter(x=pred.index, y=pred.values, name="forecast")
    st.plotly_chart(fig)

with chat:
    q = st.text_input("Ask about the data", placeholder="Which city has the highest revenue?")
    if st.button("Ask") and q:
        try:
            sql = ai.to_sql(q)
            st.code(sql, language="sql")
            result = db.query_df(con, sql)
            st.dataframe(result)
            st.write(ai.explain(q, result))
        except Exception as e:
            st.error(f"Could not answer: {e}")
