import plotly.express as px
import streamlit as st
from src import ai, data, db, models

st.set_page_config(page_title="InsightPilot", page_icon="📊", layout="wide")
px.defaults.color_discrete_sequence = ["#0F9D8A", "#F2A93B", "#5B7CFA", "#E5604D"]

@st.cache_resource
def load():
    customers, orders = data.generate()
    return orders, db.connect(customers, orders)

@st.cache_data
def churn_results():
    return models.churn(orders)

@st.cache_data
def forecast_results():
    return models.forecast(orders)

orders, con = load()

st.sidebar.title("📊 InsightPilot")
st.sidebar.caption("Customer analytics for online retail")
page = st.sidebar.radio("Menu", ["Overview", "Customer segments", "Churn risk",
                                 "Sales forecast", "Ask AI", "About"])
st.sidebar.divider()
st.sidebar.caption("Demo version using synthetic data")
st.title(page)

if page == "Overview":
    city = st.selectbox("City", ["All cities", "Bengaluru", "Mumbai", "Delhi",
                                 "Hyderabad", "Pune"])
    # city comes from the fixed list above, so it is safe to place in SQL
    where = "" if city == "All cities" else f"WHERE c.city = '{city}'"
    source = f"FROM orders o JOIN customers c USING (customer_id) {where}"
    k = db.query_df(con, "SELECT SUM(amount) AS revenue, COUNT(*) AS orders, "
                    f"COUNT(DISTINCT o.customer_id) AS customers, AVG(amount) AS aov {source}").iloc[0]
    cols = st.columns(4)
    cols[0].metric("Revenue", f"₹{k.revenue/1e6:.1f}M", border=True)
    cols[1].metric("Orders", f"{int(k.orders):,}", border=True)
    cols[2].metric("Customers", f"{int(k.customers):,}", border=True)
    cols[3].metric("Average order value", f"₹{k.aov:,.0f}", border=True)
    monthly = db.query_df(con, "SELECT date_trunc('month', order_date) AS month, "
                          f"SUM(amount) AS revenue {source} GROUP BY 1 ORDER BY 1")
    st.plotly_chart(px.area(monthly, x="month", y="revenue", title="Monthly revenue"))
    left, right = st.columns(2)
    for col, field, title in ((left, "category", "Revenue by category"),
                              (right, "channel", "Revenue by acquisition channel")):
        part = db.query_df(con, f"SELECT {field}, SUM(amount) AS revenue {source} "
                           "GROUP BY 1 ORDER BY 2 DESC")
        col.plotly_chart(px.bar(part, x=field, y="revenue", title=title))

elif page == "Customer segments":
    st.write("Customers grouped by how recently, how often and how much they buy.")
    seg = models.segment(models.rfm(orders, orders.order_date.max()))
    summary = seg.groupby("segment")[["recency", "frequency", "monetary"]].mean().round(1)
    summary["customers"] = seg.segment.value_counts()
    st.plotly_chart(px.scatter(seg, x="recency", y="monetary", color="segment", log_y=True))
    st.dataframe(summary)

elif page == "Churn risk":
    table, auc, importance = churn_results()
    a, b = st.columns(2)
    a.metric("Model quality (holdout ROC-AUC)", f"{auc:.2f}", border=True)
    b.metric("Customers above 50% risk", f"{(table.churn_risk > 0.5).sum():,}", border=True)
    st.plotly_chart(px.bar(importance, orientation="h", title="What drives the prediction"))
    level = st.slider("Show customers with risk of at least", 0.0, 1.0, 0.5)
    risky = table[table.churn_risk >= level]
    st.dataframe(risky)
    st.download_button("Download this list", risky.to_csv(), "at_risk.csv")

elif page == "Sales forecast":
    history, pred, mape, naive = forecast_results()
    a, b = st.columns(2)
    a.metric("Model error (MAPE)", f"{mape:.1f}%", border=True)
    b.metric("Naive baseline error", f"{naive:.1f}%", border=True)
    fig = px.line(x=history.index, y=history.values, labels={"x": "week", "y": "revenue"})
    fig.add_scatter(x=pred.index, y=pred.values, name="forecast")
    st.plotly_chart(fig)

elif page == "Ask AI":
    q = st.text_input("Ask about the data", placeholder="Which city has the highest revenue?")
    if st.button("Ask") and q:
        try:
            with st.spinner("Analysing"):
                sql = ai.to_sql(q)
                result = db.query_df(con, sql)
                answer = ai.explain(q, result)
            st.write(answer)
            st.dataframe(result)
            with st.expander("SQL used"):
                st.code(sql, language="sql")
        except Exception as e:
            st.error(f"Could not answer. Check your API key or rephrase. Details: {e}")

else:
    st.write("InsightPilot helps a retail team track sales, group customers, spot "
             "likely churn and forecast revenue.")
    st.write("Built with Python, DuckDB, scikit-learn, Streamlit, Plotly and an LLM API.")
