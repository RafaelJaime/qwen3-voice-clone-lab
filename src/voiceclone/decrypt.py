"""Decrypt WhatsApp voice-note media downloaded from the CDN.

WhatsApp stores a 32-byte ``mediaKey`` per attachment. Audio keys are expanded
with HKDF-SHA256 (info ``b"WhatsApp Audio Keys"``) into 112 bytes: 16 IV,
32 AES key, 32 MAC key (plus unused tail). The payload is AES-256-CBC
ciphertext followed by a 10-byte truncated HMAC-SHA256 over ``iv + ciphertext``.

Optional helper: CDN URLs expire after a few weeks (HTTP 403), so this only
helps for recent notes. Use it only on media from chats you are entitled to use.
"""

from __future__ import annotations

import hashlib
import hmac

from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

_KEY_PREFIX = b"\x0a\x20"
_KEY_LEN = 32
_MAC_LEN = 10
_INFO = b"WhatsApp Audio Keys"


class MacMismatch(ValueError):
    """The payload failed authentication (wrong key or corrupted data)."""


def extract_media_key(blob: bytes) -> bytes:
    """Read the 32-byte key from the stored ``ZMEDIAKEY`` blob (protobuf field 1)."""
    if blob[:2] != _KEY_PREFIX:
        raise ValueError("unrecognized media key blob")
    key = blob[2 : 2 + _KEY_LEN]
    if len(key) != _KEY_LEN:
        raise ValueError("truncated media key blob")
    return bytes(key)


def decrypt_audio(data: bytes, media_key: bytes) -> bytes:
    """Authenticate and decrypt a downloaded voice note payload."""
    if len(data) <= _MAC_LEN or (len(data) - _MAC_LEN) % 16:
        raise ValueError("payload has an invalid length")
    keys = HKDF(algorithm=hashes.SHA256(), length=112, salt=None, info=_INFO).derive(media_key)
    iv, cipher_key, mac_key = keys[:16], keys[16:48], keys[48:80]
    body, mac = data[:-_MAC_LEN], data[-_MAC_LEN:]
    expected = hmac.new(mac_key, iv + body, hashlib.sha256).digest()[:_MAC_LEN]
    if not hmac.compare_digest(expected, mac):
        raise MacMismatch("MAC check failed")
    decryptor = Cipher(algorithms.AES(cipher_key), modes.CBC(iv)).decryptor()
    padded = decryptor.update(body) + decryptor.finalize()
    return padded[: -padded[-1]]
