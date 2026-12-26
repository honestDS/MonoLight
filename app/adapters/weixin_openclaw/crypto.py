"""
提供微信媒体协议使用的密钥解码、分组填充和 AES 加解密封装。
供媒体上传下载流程调用，填充处理与字节加解密分别由独立函数承担。
"""

from __future__ import annotations

import base64

from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes

from app.core.constants import (
    ERR_WEIXIN_OPENCLAW_MEDIA_AES_KEY_EMPTY,
    ERR_WEIXIN_OPENCLAW_MEDIA_AES_KEY_UNSUPPORTED,
)
from app.core.i18n import t


def aes_padded_size(size: int) -> int:
    # 计算媒体正文补齐至 AES 分组边界后的字节数
    return size + (16 - (size % 16) or 16)


def pkcs7_pad(data: bytes, block_size: int = 16) -> bytes:
    # 按指定分组大小为正文追加 PKCS#7 填充
    pad_len = block_size - (len(data) % block_size)
    if pad_len == 0:
        pad_len = block_size
    return data + bytes([pad_len]) * pad_len


def pkcs7_unpad(data: bytes, block_size: int = 16) -> bytes:
    # 移除符合指定分组规则的 PKCS#7 填充，其余数据保持原样
    if not data:
        return data
    pad_len = data[-1]
    if pad_len <= 0 or pad_len > block_size:
        return data
    if data[-pad_len:] != bytes([pad_len]) * pad_len:
        return data
    return data[:-pad_len]


def parse_media_aes_key(aes_key_value: str) -> bytes:
    # 解码协议中的 Base64 密钥表示，并转换原始字节或十六进制文本形式
    normalized = aes_key_value.strip()
    if not normalized:
        raise ValueError(t(ERR_WEIXIN_OPENCLAW_MEDIA_AES_KEY_EMPTY))
    padded = normalized + "=" * (-len(normalized) % 4)
    decoded = base64.b64decode(padded)
    if len(decoded) == 16:
        return decoded
    decoded_text = decoded.decode("ascii", errors="ignore")
    if len(decoded) == 32 and all(c in "0123456789abcdefABCDEF" for c in decoded_text):
        return bytes.fromhex(decoded_text)
    raise ValueError(t(ERR_WEIXIN_OPENCLAW_MEDIA_AES_KEY_UNSUPPORTED))


def aes_ecb_encrypt(data: bytes, key: bytes) -> bytes:
    # 使用给定密钥按协议要求执行 AES ECB 字节加密，填充由调用方准备
    encryptor = Cipher(algorithms.AES(key), modes.ECB()).encryptor()
    return encryptor.update(data) + encryptor.finalize()


def aes_ecb_decrypt(data: bytes, key: bytes) -> bytes:
    # 使用给定密钥按协议要求执行 AES ECB 字节解密，去除填充由调用方处理
    decryptor = Cipher(algorithms.AES(key), modes.ECB()).decryptor()
    return decryptor.update(data) + decryptor.finalize()
