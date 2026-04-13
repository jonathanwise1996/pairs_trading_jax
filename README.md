Pairs Trading with JAX

Simple research project exploring a pairs trading (statistical
arbitrage) strategy and testing whether JAX can optimize hedge ratios
for mean-reversion trading.

What’s inside

The notebook walks through a full quant workflow:

1.  Download historical prices with yfinance
2.  Test for cointegration
3.  Estimate hedge ratio (OLS vs JAX optimization)
4.  Build a z-score mean-reversion strategy
5.  Run a walk-forward backtest to avoid look-ahead bias

Two case studies: - XOM vs CVX - EWA vs EWC

Key takeaway

Apparent edges from simple stat-arb strategies often disappear when
using realistic walk-forward testing.

Tech stack

Python • JAX • NumPy • Pandas • Statsmodels • Matplotlib • yfinance

Run

pip install jax jaxlib numpy pandas matplotlib statsmodels yfinance
curl_cffi Open and run: pairs_trading_jax.ipynb

Disclaimer

For educational purposes only — not financial advice.
