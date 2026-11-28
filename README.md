# ARMIN XAUUSD BOT

Telegram bot for XAU/USD 5-minute technical analysis. It fetches OHLC candles from Twelve Data, calculates EMA/RSI/MACD/ATR, estimates nearby swing support/resistance, generates a conservative BUY/SELL/NO TRADE assessment, and sends a candlestick chart.

## Commands
- `/start` - menu
- `/price` - latest returned candle price and nearby levels
- `/analyze` - analysis report and chart image
- `/alerts_on` - check every 5 minutes and send a newly detected BUY/SELL
- `/alerts_off` - stop automatic alerts

## Important data limitation
The bot uses Twelve Data's `XAU/USD` time-series endpoint. API availability, quote delay, request limits, and historical depth depend on the account's current plan and symbol entitlement. The reported price is the close of the latest candle returned by the provider; it is not guaranteed to be a tick-by-tick broker bid/ask quote. Confirm prices in your broker before trading.

## Setup
1. Create a Telegram bot with BotFather and keep its token secret.
2. Create a Twelve Data API key at https://twelvedata.com/
3. Set environment variables:
   - `TELEGRAM_BOT_TOKEN`
   - `TWELVE_DATA_API_KEY`
   - optional `GOLD_SYMBOL` (default `XAU/USD`)
4. Install dependencies and run:
   ```bash
   pip install -r requirements.txt
   python bot.py
   ```

## Deploy on Render (Background Worker)
1. Push this repository to GitHub.
2. In Render, create **New + > Background Worker**, connect this repository.
3. Build command: `pip install -r requirements.txt`
4. Start command: `python bot.py`
5. Add the two secret environment variables in Render's Environment settings.
6. Deploy.

Do not put tokens or API keys in source code, GitHub commits, screenshots, or chat messages. If a token is exposed, revoke it through BotFather and create a new one.

## Analysis notes
Support/resistance are estimated from recent local swing highs/lows and are approximate price levels, not guaranteed turning points. The signal score is a rule-based technical filter, not machine learning and not a guarantee of profit. Backtest and paper-trade before using real money. Alerts are not trade execution.
