"""Recognise small talk ("hi", "thanks", "who are you?") and answer it instantly."""

from __future__ import annotations

import re

ASSISTANT_NAME = "Employee Knowledge Assistant"
MAX_SMALL_TALK_WORDS = 10

_PATTERNS: dict[str, str] = {
    "identity": r"who (are|r) (you|u)|what are you|whats your name|what is your name|who (made|built) you"
    r"|are you (a )?(bot|robot|human|ai)",
    "help": r"help|help me|what can you do|what can i ask( you)?|how (does|do) (this|it|you) work"
    r"|how can you help( me)?|what do you know( about)?",
    "how_are_you": r"how (are|r) (you|u)( doing)?( today)?|hows it going|how is it going|whats up|wassup|sup",
    "thanks": r"(thanks+|thank you|thank u|thankyou|thanx|thnx|thnks|thx|tq|ty|many thanks|cheers)"
    r"( (a lot|so much|very much))?( (for (the|your) (help|answer|answers|info|information)))?",
    "feedback": r"(that was|thats|that is|this is|very|really|so) (helpful|great|useful|perfect|clear|nice|good)",
    "goodbye": r"bye+|bye bye|goodbye|good bye|see you|see ya|take care|good night|gn|thats all( for now)?",
    "greeting": r"(hi+|hii+ya|hiya+|he+y+|hel+o+w?|hlo+|hai+|hy|namaste|greetings|howdy|yo+"
    r"|good (morning|afternoon|evening)|gm)( there)?( (assistant|bot|team|all|everyone|buddy|friend))?",
    "acknowledgement": r"ok+|okay+|okey|k+|cool|great|nice|got it|understood|alright|all right|perfect|awesome"
    r"|fine|sure|noted",
}
_MATH_PREFIX = re.compile(r"^(?:what(?:'s| is)|whats|calculate|compute|solve|evaluate)\s+")
_MATH_CHARACTERS = set("0123456789 .,+-*/x×÷^%()=?")
_MATH_OPERATION = re.compile(r"\d\s*[-+*/x×÷^%]\s*\(?\s*\d")

_PRIORITY = ["identity", "thanks", "feedback", "help", "how_are_you", "goodbye", "greeting", "acknowledgement"]

_ANY = "|".join(f"(?:{pattern})" for pattern in _PATTERNS.values())
_WHOLE_MESSAGE = re.compile(rf"(?:{_ANY})(?: (?:{_ANY}))*")
_KIND = {kind: re.compile(rf"\b(?:{pattern})\b") for kind, pattern in _PATTERNS.items()}

_CAPABILITIES = (
    "I answer questions using only the company's policy documents: leave, travel and expenses, "
    "IT security, benefits, the code of conduct, remote and hybrid work, onboarding and the company FAQ. "
    "Every answer shows its sources, and if something isn't in the documents I'll say so instead of guessing."
)
_EXAMPLES = (
    "For example: *\"How many days of earned leave do I get?\"*, *\"What is the hotel limit in a Tier 1 city?\"* "
    "or *\"I lost my laptop. What should I do?\"*"
)
REPLIES: dict[str, str] = {
    "greeting": f"Hello! I'm the {ASSISTANT_NAME}. Ask me anything about company policies. {_EXAMPLES}",
    "how_are_you": "I'm doing well, thanks for asking! What would you like to know about company policies?",
    "identity": f"I'm the {ASSISTANT_NAME}. {_CAPABILITIES}",
    "help": f"{_CAPABILITIES}\n\n{_EXAMPLES}",
    "thanks": "You're welcome! Ask me anything else about company policies.",
    "feedback": "Glad that helped! Is there anything else you'd like to know?",
    "goodbye": "Goodbye! Come back any time you have a question about company policies.",
    "acknowledgement": "Great. Is there anything else you'd like to know?",
    "off_topic": (
        f"I'm the {ASSISTANT_NAME}, so I can only answer questions about company policies, such as leave, "
        f"travel and expenses, IT security and benefits. I can't help with maths or general questions. {_EXAMPLES}"
    ),
}


CLARIFY_REPLY = (
    "Sorry, I didn't quite catch that. I can answer questions about company policies such as leave, "
    f"travel and expenses, IT security and benefits. {_EXAMPLES}"
)
MAX_UNCLEAR_WORDS = 3


def is_short_unclear(text: str) -> bool:
    """A very short message that isn't phrased as a question ("hmm", "asdf", "leave?" is a question)."""
    words = normalize(text).split()
    return 0 < len(words) <= MAX_UNCLEAR_WORDS and not text.strip().endswith("?")


def normalize(text: str) -> str:
    """Lower case, apostrophes dropped, other punctuation/emoji turned into spaces."""
    text = text.lower().replace("'", "").replace("’", "")
    return " ".join(re.sub(r"[^a-z0-9 ]+", " ", text).split())


def is_arithmetic(text: str) -> bool:
    """'2+2', 'What is 15 * 4?', 'calculate 100/5': only numbers and operators."""
    body = _MATH_PREFIX.sub("", text.strip().lower(), count=1).strip()
    return bool(body) and set(body) <= _MATH_CHARACTERS and bool(_MATH_OPERATION.search(body))


def small_talk_kind(text: str) -> str | None:
    """The kind of instant reply the whole message needs ('greeting', 'thanks', 'off_topic', ...), or None."""
    if is_arithmetic(text):
        return "off_topic"
    normalized = normalize(text)
    if not normalized or len(normalized.split()) > MAX_SMALL_TALK_WORDS:
        return None
    if not _WHOLE_MESSAGE.fullmatch(normalized):
        return None
    return next(kind for kind in _PRIORITY if _KIND[kind].search(normalized))


def small_talk_reply(text: str) -> str | None:
    """An instant reply if the message is only small talk, otherwise None."""
    kind = small_talk_kind(text)
    return REPLIES[kind] if kind else None
