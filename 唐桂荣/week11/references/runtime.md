# 本机运行与迁移

DeepSeek harness 自带 Python：

`/Applications/DeepSeek Harness.app/Contents/Resources/runtime/primary-runtime/dependencies/python/bin/python3`

安装目录：`/Users/tangguirong/.dsh/skills/article-to-pdf`。

调用：`/article-to-pdf <文章链接>`。也可直接说“把这个微信文章导出成 PDF”。harness 默认扫描用户 `~/.dsh/skills`；目录刷新后出现，未出现可新开对话检查。

## 命令

```bash
"<Python解释器>" -B "<技能目录>/scripts/article_pdf.py" doctor
"<Python解释器>" -B "<技能目录>/scripts/article_pdf.py" extract "https://mp.weixin.qq.com/s/..." --output "<工作目录>/article.json"
"<Python解释器>" -B "<技能目录>/scripts/article_pdf.py" extract-html "<本地HTML>" --source-url "<原链接>" --output "<工作目录>/article.json"
"<Python解释器>" -B "<技能目录>/scripts/article_pdf.py" render "<工作目录>/article.json" --output "<交付目录>/文章.pdf"
```

`extract` 单次读取至多 12 MB HTML，25 秒网络超时，不读取 cookie，不执行 JavaScript。网络/正文识别失败会返回 `needs_attention` 并退出；不会保存错误页正文。JSON 与 PDF 已存在时拒绝覆盖。

`extract-html` 输入 UTF-8 HTML，适合浏览器已保存的文章。`render` 只读取结构化 JSON，不再访问来源站点。自定义中文 TrueType 字体可加 `--font "/path/to/font.ttf"`。

## 依赖

- Python 3.10+，本机使用 harness 的 3.12。
- lxml、Pillow：本机 harness 已提供。
- ReportLab 4.4.9：随技能放在 `vendor/reportlab`，许可见 `vendor/REPORTLAB-LICENSE.txt`。
- 中文字体：默认读 macOS 的 `/Library/Fonts/Arial Unicode.ttf` 并嵌入 PDF，不随技能再分发字体。

若 `doctor` 报依赖或字体缺失，先使用宿主已有的工作区依赖工具或既有 Python 环境。确实缺包时可在技能工作目录建独立虚拟环境安装 `lxml Pillow`，不要擅自修改全局 Python；联网安装受当前宿主权限约束。不能安装时说明具体缺项，可用宿主现成 PDF 工具按相同版式生成。

PDF 检查工具优先使用宿主已有的 `pdftoppm`、`pdfinfo`、`pdftotext`。先检查可用性，不硬编码 Codex 专用路径。本机另有 Codex 运行环境可用，不代表所有 harness 会话都能访问。

本技能不调用第三方在线转换服务，不设置后台任务，也不自动保存到其他资料库。
