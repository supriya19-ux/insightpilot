import pytest
from src import data, db, models

customers, orders = data.generate(500)

def test_sql_guard_blocks_writes():
    con = db.connect(customers, orders)
    for bad in ["DROP TABLE orders", "SELECT 1; DELETE FROM orders"]:
        with pytest.raises(ValueError):
            db.query_df(con, bad)
    assert db.query_df(con, "SELECT COUNT(*) AS n FROM orders").n[0] == len(orders)

def test_churn_scores_are_probabilities():
    table, auc, _ = models.churn(orders)
    assert table.churn_risk.between(0, 1).all()
    assert 0 <= auc <= 1

