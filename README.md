# Total Portfolio Analytics (Streamlit)

A Streamlit app for investment team analysis using user-uploaded CSV files (returns, benchmarks, holdings/positions).

## Features
- Multi-file CSV upload.
- Per-file preview + profile: row count, dtypes, missing %, duplicates.
- Auto-detection for:
  - Time series returns (date + numeric return columns).
  - Holdings/positions (asset identifier + weight/value column).
- Manual column selectors when detection is uncertain.
- Time-series analytics:
  - Cumulative return
  - Annualized return
  - Annualized volatility
  - Max drawdown
  - Rolling volatility (configurable window)
  - Historical VaR / CVaR (configurable confidence)
  - Correlation heatmap (for multiple series)
  - Cumulative return, drawdown, rolling vol, and return distribution charts
- Holdings analytics:
  - Top-10 concentration
  - Herfindahl index
  - Sector breakdown (when sector column exists)
  - Top holdings chart and weight histogram
- OpenAI Responses API integration:
  - Button: `Generate Analysis Plan (JSON)`
  - Strict JSON schema validation with Pydantic
  - One retry on invalid model output using validation errors
  - Download analysis plan JSON
- Download computed metrics as CSV/JSON.
- "Explain assumptions" section for annualization, VaR/CVaR, and cleaning rules.

## Files
- `app.py` - Streamlit application.
- `requirements.txt` - Python dependencies.
- `README.md` - Usage and notes.

## Setup
1. Create and activate a virtual environment.
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Set your OpenAI API key:
   - PowerShell:
     ```powershell
     $env:OPENAI_API_KEY="your_key_here"
     ```
4. Run:
   ```bash
   streamlit run app.py
   ```

## Expected CSV Patterns
### Time Series Returns
- Should include:
  - One date column
  - One or more numeric return columns

Example columns: `Date`, `Portfolio_Return`, `Benchmark_Return`

### Holdings / Positions
- Should include:
  - Asset identifier column (e.g., `Ticker`, `ISIN`, `Security`)
  - Weight or market value column (e.g., `Weight`, `MarketValue`)
- Optional:
  - Sector column (`Sector`, `Industry`, etc.)

## Notes
- Returns are treated as periodic simple returns.
- Annualization defaults to 252 periods and is configurable.
- Non-parseable dates/numbers are coerced to null and dropped from required calculations.
- No external service is required beyond OpenAI API (for analysis plan generation).
