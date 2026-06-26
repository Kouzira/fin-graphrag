# Re-export mọi hằng số để dùng được cả hai kiểu:
#   from config import RAW_DIR, TICKERS
#   from config.config import RAW_DIR
from .config import *          # noqa: F401,F403
from . import config           # noqa: F401  (cho phép `from config import config`)
