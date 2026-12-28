"""Sabit trading kuralları. Tek yerde. Testle korunur."""

SYMBOL = "XAUUSD"
SYMBOLS = ("XAUUSD", "EURUSD")   # NAS100 sonra
ACCOUNT_START_USD = 5000.0
LEVERAGE = 100
MAX_RISK_PCT = 2.0           # mutlak tavan
TARGET_RISK_MIN_PCT = 0.75
TARGET_RISK_MAX_PCT = 1.0
NEWS_BLOCK_HOURS = 4         # haberden önce ve sonra
MIN_TRADE_SECONDS = 5 * 60   # 5 dk altı yasak
DIRECTION_TFS = ("4H", "2H", "1H")
ENTRY_TF = "5m"
CONTEXT_TFS = ("30m", "15m", "1m")
