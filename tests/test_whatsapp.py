import sqlite3

import pytest

from voiceclone.whatsapp import (
    VoiceNote,
    list_voice_notes,
    open_readonly,
    resolve_media_path,
    voice_notes_query,
)

SCHEMA = """
CREATE TABLE ZWACHATSESSION (Z_PK INTEGER PRIMARY KEY, ZPARTNERNAME TEXT);
CREATE TABLE ZWAMESSAGE (
    Z_PK INTEGER PRIMARY KEY, ZCHATSESSION INTEGER, ZMESSAGETYPE INTEGER, ZISFROMME INTEGER
);
CREATE TABLE ZWAMEDIAITEM (
    Z_PK INTEGER PRIMARY KEY, ZMESSAGE INTEGER, ZMEDIALOCALPATH TEXT,
    ZMOVIEDURATION REAL, ZMEDIAURL TEXT, ZMEDIAKEY BLOB
);
"""


@pytest.fixture
def con():
    db = sqlite3.connect(":memory:")
    db.executescript(SCHEMA)
    db.executemany(
        "INSERT INTO ZWACHATSESSION VALUES (?, ?)", [(1, "SPEAKER_CHAT_NAME"), (2, "OTHER_CHAT")]
    )
    # (pk, chat, type, from_me)
    db.executemany(
        "INSERT INTO ZWAMESSAGE VALUES (?, ?, ?, ?)",
        [
            (10, 1, 3, 0),  # voice note, received, local file
            (11, 1, 3, 0),  # voice note, received, only CDN url
            (12, 1, 3, 1),  # voice note sent by me -> excluded
            (13, 1, 1, 0),  # text message -> excluded
            (14, 2, 3, 0),  # other chat -> excluded
        ],
    )
    db.executemany(
        "INSERT INTO ZWAMEDIAITEM VALUES (?, ?, ?, ?, ?, ?)",
        [
            (1, 10, "Media/chat/a/b/note10.opus", 12.5, None, None),
            (2, 11, None, 7.0, "https://cdn.example/n11", b"\x0a\x20" + b"k" * 32),
            (3, 12, "Media/chat/a/b/note12.opus", 3.0, None, None),
            (4, 13, None, None, None, None),
            (5, 14, "Media/other/n14.opus", 4.0, None, None),
        ],
    )
    return db


def test_query_uses_a_bound_parameter_not_string_formatting():
    sql = voice_notes_query()
    assert "?" in sql
    assert "SPEAKER" not in sql


def test_lists_only_received_voice_notes_of_the_chat(con):
    notes = list_voice_notes(con, "SPEAKER_CHAT_NAME")
    assert [n.message_id for n in notes] == [10, 11]
    assert all(isinstance(n, VoiceNote) for n in notes)


def test_note_fields_are_mapped(con):
    first, second = list_voice_notes(con, "SPEAKER_CHAT_NAME")
    assert first.local_path == "Media/chat/a/b/note10.opus"
    assert first.duration == 12.5
    assert first.media_url is None and first.media_key is None
    assert second.local_path is None
    assert second.media_url == "https://cdn.example/n11"
    assert second.media_key == b"\x0a\x20" + b"k" * 32


def test_only_local_filters_out_cdn_only_notes(con):
    notes = list_voice_notes(con, "SPEAKER_CHAT_NAME", only_local=True)
    assert [n.message_id for n in notes] == [10]


def test_unknown_chat_returns_empty(con):
    assert list_voice_notes(con, "NOBODY") == []


def test_chat_name_with_quote_is_safe(con):
    assert list_voice_notes(con, "x' OR '1'='1") == []


def test_resolve_media_path_joins_under_base(tmp_path):
    assert resolve_media_path(tmp_path, "Media/a/b.opus") == tmp_path / "Media/a/b.opus"


def test_resolve_media_path_blocks_traversal(tmp_path):
    with pytest.raises(ValueError):
        resolve_media_path(tmp_path, "../../etc/passwd")


def test_open_readonly_refuses_writes(tmp_path):
    path = tmp_path / "db.sqlite"
    seed = sqlite3.connect(path)
    seed.execute("CREATE TABLE t (x)")
    seed.commit()
    seed.close()
    ro = open_readonly(path)
    with pytest.raises(sqlite3.OperationalError):
        ro.execute("INSERT INTO t VALUES (1)")
