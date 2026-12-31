"""项目内所有路径都从这一处取，不在别处写死。

为什么要有这一层：
   演示脚本、工具、测试都要找 data/ 与 outputs/。
   如果各自用「当前工作目录 + 相对路径」，换个目录启动就会找不到文件。
   这里一律以本文件位置反推项目根目录，命令从哪里敲都一样。
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
CORPUS = DATA / "corpus"
GRAPH = DATA / "graph"
OUTPUTS = ROOT / "outputs"
LOGS = OUTPUTS / "logs"