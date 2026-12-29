"""Synthetic but realistic e-commerce data, so the project runs anywhere."""
import numpy as np
import pandas as pd

def generate(n_customers=2000, seed=42):
    rng = np.random.default_rng(seed)
    start, end = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-12-31")
    customers, orders = [], []
    for cid in range(1, n_customers + 1):
        signup = start + pd.Timedelta(days=int(rng.integers(0, 450)))
        gap = rng.gamma(2.0, 20)          # average days between orders
        life = rng.exponential(380)       # days until the customer goes quiet
        spend = rng.lognormal(6.8, 0.5)   # typical order value (INR)
        customers.append((cid, rng.choice(["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]),
                          rng.choice(["Organic", "Ads", "Referral"]), signup))
        day = signup
        while day <= end and (day - signup).days <= life:
            boost = 1.35 if day.month in (10, 11) else 1.0   # festive season
            orders.append((len(orders) + 1, cid, day,
                           rng.choice(["Electronics", "Fashion", "Home", "Grocery"]),
                           round(float(spend * boost * rng.lognormal(0, 0.3)), 2)))
            day += pd.Timedelta(days=max(1, int(rng.exponential(gap / boost))))
    return (pd.DataFrame(customers, columns=["customer_id", "city", "channel", "signup_date"]),
            pd.DataFrame(orders, columns=["order_id", "customer_id", "order_date", "category", "amount"]))
