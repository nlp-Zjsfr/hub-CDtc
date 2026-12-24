"""支持 `python -m ai_news_24h` 与 `python ai_news_24h/__main__.py` 两种运行方式。"""

import sys
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from ai_news_24h.cli import main
else:
    from .cli import main

if __name__ == "__main__":
    raise SystemExit(main())
