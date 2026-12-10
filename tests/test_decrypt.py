import hashlib
import hmac
import os

import pytest
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms, modes
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from voiceclone.decrypt import MacMismatch, decrypt_audio, extract_media_key


def encrypt_like_whatsapp(plain: bytes, media_key: bytes) -> bytes:
    """Synthetic encryptor mirroring the documented scheme, test-only."""
    keys = HKDF(
        algorithm=hashes.SHA256(), length=112, salt=None, info=b"WhatsApp Audio Keys"
    ).derive(media_key)
    iv, cipher_key, mac_key = keys[:16], keys[16:48], keys[48:80]
    pad = 16 - len(plain) % 16
    padded = plain + bytes([pad]) * pad
    enc = Cipher(algorithms.AES(cipher_key), modes.CBC(iv)).encryptor()
    body = enc.update(padded) + enc.finalize()
    mac = hmac.new(mac_key, iv + body, hashlib.sha256).digest()[:10]
    return body + mac


def test_extract_media_key_reads_protobuf_style_blob():
    key = os.urandom(32)
    assert extract_media_key(b"\x0a\x20" + key + b"trailing") == key


def test_extract_media_key_rejects_unknown_blob():
    with pytest.raises(ValueError):
        extract_media_key(b"\x00\x01" + os.urandom(32))


def test_extract_media_key_rejects_truncated_blob():
    with pytest.raises(ValueError):
        extract_media_key(b"\x0a\x20" + b"short")


def test_roundtrip_decrypt_returns_original_payload():
    key = os.urandom(32)
    plain = b"synthetic opus payload " * 7
    assert decrypt_audio(encrypt_like_whatsapp(plain, key), key) == plain


def test_roundtrip_with_block_aligned_payload():
    key = os.urandom(32)
    plain = os.urandom(64)
    assert decrypt_audio(encrypt_like_whatsapp(plain, key), key) == plain


def test_tampered_payload_fails_mac():
    key = os.urandom(32)
    blob = bytearray(encrypt_like_whatsapp(b"hello world", key))
    blob[0] ^= 0xFF
    with pytest.raises(MacMismatch):
        decrypt_audio(bytes(blob), key)


def test_wrong_key_fails_mac():
    blob = encrypt_like_whatsapp(b"hello world", os.urandom(32))
    with pytest.raises(MacMismatch):
        decrypt_audio(blob, os.urandom(32))


def test_too_short_payload_is_rejected():
    with pytest.raises(ValueError):
        decrypt_audio(b"tiny", os.urandom(32))
