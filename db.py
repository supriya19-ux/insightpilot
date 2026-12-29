"""DuckDB warehouse with a read-only guard for AI-written SQL."""
import duckdb

def connect(customers, orders):
    con = duckdb.connect()
    for name, df in (("customers", customers), ("orders", orders)):
        con.register("tmp", df)
        con.execute(f"CREATE TABLE {name} AS SELECT * FROM tmp")
        con.unregister("tmp")
    # Block file and network access from queries
    con.execute("SET enable_external_access=false")
    con.execute("SET lock_configuration=true")
    return con

def safe_query(con, sql, limit=500):
    statements = con.extract_statements(sql)
    if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
        raise ValueError("Only a single SELECT query is allowed.")
    return con.cursor().execute(statements[0].query).fetchmany(limit), statements[0].query

def query_df(con, sql, limit=500):
    _, clean = safe_query(con, sql, limit=1)
    return con.cursor().sql(clean).limit(limit).df()
