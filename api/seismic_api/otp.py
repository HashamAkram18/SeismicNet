"""One-time codes, kept in the Django cache so that every web worker sees the same ones."""

from __future__ import annotations

import hashlib
import secrets

from django.conf import settings
from django.core.cache import cache
from django.utils.crypto import constant_time_compare, salted_hmac


def email_digest(email: str) -> str:
    """Return a fixed-length cache key part that is the same for every spelling of an address."""
    return hashlib.sha256(email.strip().lower().encode(errors="replace")).hexdigest()


def _code_digest(code_id: str, code: str) -> str:
    # Keyed with SECRET_KEY: a plain hash of six digits is reversed in no time
    value = f"{code_id}:{code}".encode(errors="replace")
    return salted_hmac("seismic_api.otp", value, algorithm="sha256").hexdigest()


def issue_otp(email: str) -> str:
    """Create a code for an address. It replaces any earlier code for that address."""
    code = f"{secrets.randbelow(10**6):06d}"
    code_id = secrets.token_hex(16)
    ttl = settings.OTP_TTL_SECONDS

    # The counter outlives the code, so a live code always has one
    cache.set(f"otp:attempts:{code_id}", 0, ttl + 60)
    cache.set(f"otp:code:{email_digest(email)}", {"id": code_id, "digest": _code_digest(code_id, code)}, ttl)
    return code


def verify_otp(email: str, code: str) -> bool:
    """Check a code. It works once, until it expires or OTP_MAX_ATTEMPTS checks were made."""
    key = f"otp:code:{email_digest(email)}"
    stored = cache.get(key)
    if stored is None:
        return False

    # Count before comparing: incr is atomic, so parallel guesses cannot get past the limit
    try:
        attempts = cache.incr(f"otp:attempts:{stored['id']}")
    except ValueError:  # the cache evicted the counter
        return False
    if attempts > settings.OTP_MAX_ATTEMPTS:
        return False

    if not constant_time_compare(stored["digest"], _code_digest(stored["id"], code)):
        return False

    # add is atomic too: of two parallel requests with the right code, only one succeeds
    if not cache.add(f"otp:used:{stored['id']}", True, settings.OTP_TTL_SECONDS + 60):
        return False
    cache.delete(key)
    return True
