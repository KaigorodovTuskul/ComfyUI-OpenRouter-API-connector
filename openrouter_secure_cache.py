import base64
import ctypes
import hashlib
import json
import os
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Optional


DEFAULT_CACHE_FILENAME = ".openrouter_api.cache"
DEFAULT_FALLBACK_KEY_FILENAME = ".openrouter_fallback.key"


class CacheError(Exception):
    pass


@dataclass
class CacheResult:
    path: str
    message: str


def _node_dir() -> Path:
    return Path(__file__).resolve().parent


def resolve_cache_path(cache_filename: Optional[str]) -> Path:
    filename = (cache_filename or DEFAULT_CACHE_FILENAME).strip() or DEFAULT_CACHE_FILENAME
    return _node_dir() / filename


def _is_windows() -> bool:
    return os.name == "nt"


if _is_windows():
    CRYPTPROTECT_UI_FORBIDDEN = 0x01

    class DATA_BLOB(ctypes.Structure):
        _fields_ = [("cbData", ctypes.c_uint32), ("pbData", ctypes.POINTER(ctypes.c_byte))]

    def _blob_from_bytes(data: bytes) -> DATA_BLOB:
        if not data:
            return DATA_BLOB(0, ctypes.POINTER(ctypes.c_byte)())
        raw = (ctypes.c_byte * len(data))(*data)
        return DATA_BLOB(len(data), ctypes.cast(raw, ctypes.POINTER(ctypes.c_byte)))

    def _bytes_from_blob(blob: DATA_BLOB) -> bytes:
        if not blob.cbData:
            return b""
        return ctypes.string_at(blob.pbData, blob.cbData)

    def _win_encrypt(raw: bytes) -> bytes:
        in_blob = _blob_from_bytes(raw)
        out_blob = DATA_BLOB()
        ok = ctypes.windll.crypt32.CryptProtectData(
            ctypes.byref(in_blob),
            None,
            None,
            None,
            None,
            CRYPTPROTECT_UI_FORBIDDEN,
            ctypes.byref(out_blob),
        )
        if not ok:
            raise CacheError("CryptProtectData failed")
        try:
            return _bytes_from_blob(out_blob)
        finally:
            ctypes.windll.kernel32.LocalFree(out_blob.pbData)

    def _win_decrypt(raw: bytes) -> bytes:
        in_blob = _blob_from_bytes(raw)
        out_blob = DATA_BLOB()
        ok = ctypes.windll.crypt32.CryptUnprotectData(
            ctypes.byref(in_blob),
            None,
            None,
            None,
            None,
            CRYPTPROTECT_UI_FORBIDDEN,
            ctypes.byref(out_blob),
        )
        if not ok:
            raise CacheError("CryptUnprotectData failed")
        try:
            return _bytes_from_blob(out_blob)
        finally:
            ctypes.windll.kernel32.LocalFree(out_blob.pbData)


def _fallback_key_path() -> Path:
    return _node_dir() / DEFAULT_FALLBACK_KEY_FILENAME


def _get_or_create_fallback_key() -> bytes:
    key_path = _fallback_key_path()
    if key_path.exists():
        encoded = key_path.read_bytes().strip()
        if encoded:
            return base64.urlsafe_b64decode(encoded)
    key = secrets.token_bytes(32)
    key_path.write_bytes(base64.urlsafe_b64encode(key))
    return key


def _xor_encrypt_decrypt(raw: bytes, key: bytes) -> bytes:
    # Simple stream derived from SHA-256 blocks as non-Windows fallback.
    out = bytearray()
    counter = 0
    while len(out) < len(raw):
        block = hashlib.sha256(key + counter.to_bytes(8, "big")).digest()
        out.extend(block)
        counter += 1
    return bytes(a ^ b for a, b in zip(raw, out[: len(raw)]))


def encrypt_secret(secret: str) -> dict:
    raw = secret.encode("utf-8")
    if _is_windows():
        encrypted = _win_encrypt(raw)
        return {"scheme": "windows-dpapi", "data_b64": base64.b64encode(encrypted).decode("ascii")}
    key = _get_or_create_fallback_key()
    encrypted = _xor_encrypt_decrypt(raw, key)
    return {"scheme": "fallback-xor-v1", "data_b64": base64.b64encode(encrypted).decode("ascii")}


def decrypt_secret(payload: dict) -> str:
    scheme = payload.get("scheme")
    encoded = payload.get("data_b64", "")
    if not encoded:
        raise CacheError("Empty encrypted payload")
    raw = base64.b64decode(encoded.encode("ascii"))
    if scheme == "windows-dpapi":
        if not _is_windows():
            raise CacheError("DPAPI payload cannot be decrypted on this OS")
        return _win_decrypt(raw).decode("utf-8")
    if scheme == "fallback-xor-v1":
        key = _get_or_create_fallback_key()
        return _xor_encrypt_decrypt(raw, key).decode("utf-8")
    raise CacheError(f"Unsupported cache scheme: {scheme}")


def save_api_key(api_key: str, cache_filename: Optional[str] = None) -> CacheResult:
    if not api_key or not api_key.strip():
        raise CacheError("API key is empty")
    payload = {
        "version": 1,
        "provider": "openrouter",
        "encrypted": encrypt_secret(api_key.strip()),
    }
    cache_path = resolve_cache_path(cache_filename)
    cache_path.write_text(json.dumps(payload, ensure_ascii=True, indent=2), encoding="utf-8")
    return CacheResult(path=str(cache_path), message="API key was encrypted and saved")


def load_api_key(cache_filename: Optional[str] = None) -> str:
    cache_path = resolve_cache_path(cache_filename)
    if not cache_path.exists():
        raise CacheError(f"Cache file not found: {cache_path}")
    payload = json.loads(cache_path.read_text(encoding="utf-8"))
    encrypted = payload.get("encrypted")
    if not isinstance(encrypted, dict):
        raise CacheError("Cache payload is invalid")
    key = decrypt_secret(encrypted)
    if not key:
        raise CacheError("Decrypted key is empty")
    return key
