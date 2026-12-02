"""Error and info messages: who reports it, in front of the text, and every one in the log.

The supervisor is a wrapper around Strata. A message Strata wrote is passed on unchanged behind STRATA; a problem of
the supervisor itself (its checks, its files, a request it refuses) gets SUPERVISOR. Every such message also goes to
the log (`docker logs` and the Logs page) with the [X] mark. Information works the same way: Strata's text behind
STRATA_INFO, the supervisor's behind SUPERVISOR_INFO, logged with the [i] mark. A message that repeats, because the page asks for the
state every two seconds, is logged once until it changes (`key` names the place it comes from).
"""

from __future__ import annotations

import threading

from .logbuf import log

STRATA = "Strata error:"
SUPERVISOR = "Strata Supervisor error:"
STRATA_INFO = "Strata info:"
SUPERVISOR_INFO = "Strata Supervisor info:"
PREFIXES = (STRATA, SUPERVISOR, STRATA_INFO, SUPERVISOR_INFO)

_last: dict[str, str] = {}
_LOCK = threading.Lock()


def _tagged(prefix: str, text: object) -> str:
    text = str(text).strip()
    if text.startswith(PREFIXES):
        return text
    return f"{prefix} {text}"


def _report(prefix: str, text: object, key: str | None, mark: str = "[X]") -> str:
    message = _tagged(prefix, text)
    if key is not None:
        with _LOCK:
            if _last.get(key) == message:
                return message
            _last[key] = message
    log(mark, message)
    return message


def strata_error(text: object, key: str | None = None) -> str:
    """A message from Strata: tagged, logged, returned for the page."""
    return _report(STRATA, text, key)


def supervisor_error(text: object, key: str | None = None) -> str:
    """A problem of the supervisor itself: tagged, logged, returned for the page."""
    return _report(SUPERVISOR, text, key)


def strata_info(text: object, key: str | None = None) -> str:
    """Information Strata gives (its own words): tagged, logged with [i], returned for the page."""
    return _report(STRATA_INFO, text, key, "[i]")


def supervisor_info(text: object, key: str | None = None) -> str:
    """Information of the supervisor itself: tagged, logged with [i], returned for the page."""
    return _report(SUPERVISOR_INFO, text, key, "[i]")


def maybe(kind, text: object | None, key: str) -> str | None:
    """`kind(text, key)` for a message that may be absent. No message clears the key, so the next one is logged."""
    if not text:
        with _LOCK:
            _last.pop(key, None)
        return None
    return kind(text, key)
