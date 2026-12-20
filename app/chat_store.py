"""Saved conversations, so chats survive a page refresh or an app restart."""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

logger = logging.getLogger(__name__)

TITLE_MAX_CHARS = 60
CHAT_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def new_chat_id() -> str:
    """Sortable, unique id such as '20261219-213045-a1b2c3'."""
    return f"{_now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"


def make_title(first_question: str) -> str:
    """A short chat title from the first question."""
    title = " ".join(first_question.split())
    return title if len(title) <= TITLE_MAX_CHARS else title[: TITLE_MAX_CHARS - 1].rstrip() + "…"


def chat_title(messages: list[dict]) -> str | None:
    """Title from the first real question; small talk ("hi") only if there is nothing else."""
    questions = [m["content"] for m in messages if m["role"] == "user"]
    if not questions:
        return None
    small_talk_answers = {
        i for i, m in enumerate(messages) if m["role"] == "assistant" and m.get("details", {}).get("small_talk")
    }
    real = [m["content"] for i, m in enumerate(messages) if m["role"] == "user" and i + 1 not in small_talk_answers]
    return make_title(real[0] if real else questions[0])


def _to_json(value: object) -> object:
    """JSON fallback for numpy numbers (scores from FAISS / the cross-encoder)."""
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


@dataclass
class Chat:
    """One saved conversation."""

    id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[dict] = field(default_factory=list)

    @property
    def updated(self) -> datetime:
        return datetime.fromisoformat(self.updated_at)


class ChatStore:
    """Reads and writes chats as JSON files in one folder."""

    def __init__(self, folder: Path, retention_days: int) -> None:
        self.folder = folder
        self.retention_days = retention_days

    @property
    def enabled(self) -> bool:
        return self.retention_days > 0

    def save(self, chat_id: str, messages: list[dict]) -> Chat | None:
        """Create or update a chat. Chats with no user message are not saved."""
        title = chat_title(messages)
        if not self.enabled or title is None:
            return None
        existing = self.load(chat_id)
        now = _now().isoformat(timespec="seconds")
        chat = Chat(
            id=chat_id,
            title=title,
            created_at=existing.created_at if existing else now,
            updated_at=now,
            messages=messages,
        )
        self.folder.mkdir(parents=True, exist_ok=True)
        path = self._path(chat_id)
        temporary = path.with_suffix(".tmp")
        text = json.dumps(asdict(chat), ensure_ascii=False, indent=1, default=_to_json)
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(path)
        return chat

    def load(self, chat_id: str) -> Chat | None:
        path = self._path(chat_id)
        if not path.exists():
            return None
        try:
            return Chat(**json.loads(path.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, TypeError, OSError) as exc:
            logger.warning("Ignoring unreadable chat file %s: %s", path.name, exc)
            return None

    def list_chats(self, limit: int | None = None) -> list[Chat]:
        """Saved chats, most recently updated first (unreadable files are skipped)."""
        if not self.folder.is_dir():
            return []
        chats = [chat for path in self.folder.glob("*.json") if (chat := self.load(path.stem))]
        chats.sort(key=lambda chat: chat.updated_at, reverse=True)
        return chats[:limit] if limit else chats

    def delete(self, chat_id: str) -> None:
        self._path(chat_id).unlink(missing_ok=True)

    def purge_expired(self) -> int:
        """Delete chats not updated within the retention period. Returns how many."""
        if not self.enabled:
            return 0
        cutoff = _now() - timedelta(days=self.retention_days)
        expired = [chat for chat in self.list_chats() if chat.updated < cutoff]
        for chat in expired:
            self.delete(chat.id)
        if expired:
            logger.info("Deleted %d chat(s) older than %d days", len(expired), self.retention_days)
        return len(expired)

    def _path(self, chat_id: str) -> Path:
        if not CHAT_ID.match(chat_id):
            raise ValueError(f"Invalid chat id: {chat_id!r}")
        return self.folder / f"{chat_id}.json"


def matches(chat: Chat, query: str) -> bool:
    """Does the chat's title or any message contain `query` (case-insensitive)?"""
    query = query.strip().lower()
    if not query:
        return True
    return query in chat.title.lower() or any(query in str(m.get("content", "")).lower() for m in chat.messages)


def group_by_date(chats: list[Chat], today: date | None = None) -> list[tuple[str, list[Chat]]]:
    """Group chats (newest first) under 'Today', 'Yesterday', 'Previous 7 days', 'Previous 30 days', 'Older'."""
    today = today or datetime.now().astimezone().date()
    groups: dict[str, list[Chat]] = {}
    for chat in chats:
        age = (today - chat.updated.astimezone().date()).days
        if age <= 0:
            label = "Today"
        elif age == 1:
            label = "Yesterday"
        elif age <= 7:
            label = "Previous 7 days"
        elif age <= 30:
            label = "Previous 30 days"
        else:
            label = "Older"
        groups.setdefault(label, []).append(chat)
    return list(groups.items())
