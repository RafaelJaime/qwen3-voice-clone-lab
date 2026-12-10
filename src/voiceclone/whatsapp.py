"""Read voice-note metadata from the WhatsApp Desktop (macOS) database.

The database is opened read-only. Nothing here talks to WhatsApp servers.
Only use chats whose speaker agreed to be cloned.
"""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

DEFAULT_DB_PATH = (
    Path.home()
    / "Library/Group Containers/group.net.whatsapp.WhatsApp.shared/ChatStorage.sqlite"
)
DEFAULT_MEDIA_BASE = DEFAULT_DB_PATH.parent / "Message"

_VOICE_NOTE_TYPE = 3


@dataclass(frozen=True)
class VoiceNote:
    message_id: int
    local_path: str | None
    duration: float | None
    media_url: str | None
    media_key: bytes | None


def voice_notes_query() -> str:
    """SQL for received voice notes of one chat; the chat name is a bound parameter."""
    return (
        "SELECT m.Z_PK, mi.ZMEDIALOCALPATH, mi.ZMOVIEDURATION, mi.ZMEDIAURL, mi.ZMEDIAKEY "
        "FROM ZWAMESSAGE m "
        "JOIN ZWACHATSESSION cs ON cs.Z_PK = m.ZCHATSESSION "
        "JOIN ZWAMEDIAITEM mi ON mi.ZMESSAGE = m.Z_PK "
        f"WHERE m.ZMESSAGETYPE = {_VOICE_NOTE_TYPE} AND m.ZISFROMME = 0 "
        "AND cs.ZPARTNERNAME = ? "
        "ORDER BY m.Z_PK"
    )


def open_readonly(path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open the SQLite file in read-only mode so it can never be modified."""
    uri = f"file:{Path(path).as_posix()}?mode=ro"
    return sqlite3.connect(uri, uri=True)


def list_voice_notes(
    con: sqlite3.Connection, chat_name: str, only_local: bool = False
) -> list[VoiceNote]:
    """Received voice notes of ``chat_name``; ``only_local`` keeps notes with a file on disk."""
    rows = con.execute(voice_notes_query(), (chat_name,)).fetchall()
    notes = [VoiceNote(*row) for row in rows]
    if only_local:
        notes = [n for n in notes if n.local_path]
    return notes


def resolve_media_path(base: str | Path, local_path: str) -> Path:
    """Join a stored relative media path under ``base`` and refuse path traversal."""
    base_path = Path(base).resolve()
    full = (base_path / local_path).resolve()
    if base_path != full and base_path not in full.parents:
        raise ValueError("media path escapes the base directory")
    return base_path / local_path
