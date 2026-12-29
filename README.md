# InsightPilot: AI-Powered Customer Analytics

Which customers are likely to leave, what will revenue look like, and can a
manager ask questions in plain English?

## Features
- SQL analytics on a DuckDB warehouse
- RFM customer segmentation (K-Means)
- Churn prediction (Random Forest) with a time-based cutoff to avoid leakage
- 8-week revenue forecast compared with a naive baseline
- GenAI assistant: question -> SQL -> result -> insights, with a read-only SQL guard

## Architecture
data.py -> DuckDB -> models.py / ai.py -> Streamlit (app.py)

## Run
    python -m venv .venv
    source .venv/bin/activate          # Windows: .venv\Scripts\activate
    pip install -r requirements.txt
    export ANTHROPIC_API_KEY=your_key  # PowerShell: $env:ANTHROPIC_API_KEY="your_key"
    streamlit run app.py
    pytest

The API key is needed only for the Ask AI tab. API use is paid.

## Data and limitations
The data is **synthetic**, so the results show the method, not real business findings.
Query results (up to 30 rows) are sent to the LLM.
