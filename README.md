# Bitcoin Monster Oracle - Docker Railway Final

Upload all files at the root of the GitHub repository, not inside a folder.

Railway will build from Dockerfile and run:

streamlit run app.py --server.address=0.0.0.0 --server.port=$PORT

This version uses Yahoo Chart API, Binance.US, CoinGecko, yfinance, and Stooq fallbacks.
