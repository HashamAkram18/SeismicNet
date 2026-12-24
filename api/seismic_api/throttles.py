"""Rate limits for the authentication endpoints. The rates are in REST_FRAMEWORK["DEFAULT_THROTTLE_RATES"]."""

from __future__ import annotations

from rest_framework.request import Request
from rest_framework.throttling import ScopedRateThrottle
from rest_framework.views import APIView

from seismic_api.otp import email_digest


class ClientThrottle(ScopedRateThrottle):
    """Limit requests per client address, using the view's `throttle_scope`.

    DRF's own throttles count a logged-in caller per account, and accounts are free to create.
    """

    def get_cache_key(self, request: Request, view: APIView) -> str:
        return self.cache_format % {"scope": self.scope, "ident": self.get_ident(request)}


class EmailThrottle(ScopedRateThrottle):
    """Limit the mail sent to one address, whoever asks, using the view's `email_throttle_scope`."""

    scope_attr = "email_throttle_scope"

    def get_cache_key(self, request: Request, view: APIView) -> str | None:
        email = request.data.get("email") if hasattr(request.data, "get") else None
        if not isinstance(email, str) or not email.strip():
            return None  # the view rejects it, no mail is sent
        return self.cache_format % {"scope": self.scope, "ident": email_digest(email)}
