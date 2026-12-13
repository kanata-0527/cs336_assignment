"""PII 隐私脱敏：邮箱、电话号码与 IPv4 地址替换。"""

from __future__ import annotations

import re

_EMAIL_RE = re.compile(
    r"(?<![A-Za-z0-9._%+-])[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}(?![A-Za-z0-9.-])"
)

# 仅允许水平空白避免跨行误匹配，并限制两侧不能紧邻字母或数字
_PHONE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:\+?1[-. \t]?)?(?:\(\d{3}\)|\d{3})[-. \t]?\d{3}[-. \t]?\d{4}(?![A-Za-z0-9])"
)

_OCTET = r"(?:25[0-5]|2[0-4]\d|1\d\d|[1-9]?\d)"
# 避免部分匹配多段版本号，同时保留对句尾标点（如 "192.0.2.146."）的匹配
_IPV4_RE = re.compile(
    rf"(?<!\d)(?<!\d\.){_OCTET}\.{_OCTET}\.{_OCTET}\.{_OCTET}(?!\d)(?!\.\d)"
)


def mask_emails(text: str) -> tuple[str, int]:
    return _EMAIL_RE.subn("|||EMAIL_ADDRESS|||", text)


def mask_phone_numbers(text: str) -> tuple[str, int]:
    return _PHONE_RE.subn("|||PHONE_NUMBER|||", text)


def mask_ips(text: str) -> tuple[str, int]:
    return _IPV4_RE.subn("|||IP_ADDRESS|||", text)
