import trafilatura
import re
import unicodedata

def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)      # Unicode 规范化
    text = re.sub(r'\s+', ' ', text)                # 压缩连续空白
    text = re.sub(r'[\u200b-\u200f\u202a-\u202e]', '', text)  # 移除零宽/双向控制字符
    text = text.replace('&amp;', '&').replace('&lt;', '<').replace('&gt;', '>')
    return text.strip()

def extract_main_content(url: str = "") -> str:
    downloaded = trafilatura.fetch_url(url)
    if downloaded is None:
        raise RuntimeError(f"无法下载网页：{url}")

    text = trafilatura.extract(
        downloaded,
        output_format="markdown",   # Markdown 保留标题/列表结构，对 LLM 友好
        with_metadata=True,         # 同时拿到标题、作者、日期
        include_comments=False,
        favor_precision=True        # 宁可少取，不要引入噪声
    )
    if not text:
        raise RuntimeError("网页已下载，但没有提取到正文")
    return text

if __name__ == "__main__":
    text = extract_main_content("https://robinhood.com/us/en/stocks/AAPL/")
    cleaned = clean_text(text)
    print(cleaned)