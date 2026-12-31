"""
项目内所有路径都从这里取，不在别处写死。

以本文件位置反推项目根目录，从任意工作目录启动 CLI 或服务都能准确定位。
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
LOGS = OUTPUTS / "logs"
REPORTS = OUTPUTS / "reports"
