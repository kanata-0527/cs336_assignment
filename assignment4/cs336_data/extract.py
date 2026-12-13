"""HTML 字节流转纯文本提取。"""

from __future__ import annotations

from resiliparse.extract.html2text import extract_plain_text
from resiliparse.parse.encoding import detect_encoding


def extract_text_from_html_bytes(html_bytes: bytes) -> str:
    """将原始 HTML 字节串解码为 Unicode 并提取纯文本。"""
    try:
        html_str = html_bytes.decode("utf-8")
    except UnicodeDecodeError:
        # 非 UTF-8 网页回退到编码自动探测
        encoding = detect_encoding(html_bytes) or "utf-8"
        html_str = html_bytes.decode(encoding, errors="replace")
    return extract_plain_text(html_str)
