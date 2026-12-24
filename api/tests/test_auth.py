"""Tests for authentication endpoints."""

from __future__ import annotations

import logging
import re
import time
from collections.abc import Iterator
from contextlib import contextmanager
from unittest import mock
from urllib.parse import parse_qs, urlsplit

from django.contrib.auth.models import User
from django.core import mail
from django.core.cache import cache
from django.test import Client, TestCase, override_settings
from rest_framework.test import APIClient

from seismic_api.otp import email_digest, issue_otp, verify_otp


def _post(name: str, data: dict, **headers: str):
    return Client().post(f"/api/v1/auth/{name}/", data, content_type="application/json", **headers)


@contextmanager
def _all_logs() -> Iterator[list[str]]:
    """Collect what any logger writes. caplog misses `seismic_api`, which does not propagate to the root."""
    lines: list[str] = []
    handler = logging.Handler(logging.DEBUG)
    handler.emit = lambda record: lines.append(logging.Formatter().format(record))
    loggers = [logging.getLogger(name) for name in logging.root.manager.loggerDict]
    loggers = [logging.getLogger(), *(logger for logger in loggers if not logger.propagate)]
    for logger in loggers:
        logger.addHandler(handler)
    try:
        yield lines
    finally:
        for logger in loggers:
            logger.removeHandler(handler)


@override_settings(CELERY_TASK_ALWAYS_EAGER=True)
class TestRegisterEndpoint(TestCase):
    """Tests for POST /api/v1/auth/register/."""

    def test_register_creates_user(self) -> None:
        """Register creates a new user and returns tokens."""
        client = Client()
        response = client.post(
            "/api/v1/auth/register/",
            {"username": "testuser", "email": "test@example.com", "password": "securepass123"},
            content_type="application/json",
        )
        assert response.status_code == 201
        data = response.json()
        assert data["user"]["username"] == "testuser"
        assert "tokens" in data
        assert "access" in data["tokens"]
        assert User.objects.filter(username="testuser").exists()

    def test_register_duplicate_username(self) -> None:
        """Register rejects duplicate username."""
        User.objects.create_user("testuser", "t@example.com", "pass")
        client = Client()
        response = client.post(
            "/api/v1/auth/register/",
            {"username": "testuser", "email": "other@example.com", "password": "pass"},
            content_type="application/json",
        )
        assert response.status_code == 400
        assert response.json()["error"] == "username_taken"

    def test_register_missing_fields(self) -> None:
        """Register rejects missing required fields."""
        client = Client()
        response = client.post(
            "/api/v1/auth/register/",
            {"username": "testuser"},
            content_type="application/json",
        )
        assert response.status_code == 400


@override_settings(CELERY_TASK_ALWAYS_EAGER=True)
class TestLoginEndpoint(TestCase):
    """Tests for POST /api/v1/auth/login/."""

    def setUp(self) -> None:
        self.user = User.objects.create_user("testuser", "t@example.com", "pass1234")

    def test_login_success(self) -> None:
        """Login returns tokens for valid credentials."""
        client = Client()
        response = client.post(
            "/api/v1/auth/login/",
            {"username": "testuser", "password": "pass1234"},
            content_type="application/json",
        )
        assert response.status_code == 200
        data = response.json()
        assert data["user"]["username"] == "testuser"
        assert "access" in data["tokens"]

    def test_login_wrong_password(self) -> None:
        """Login rejects wrong password."""
        client = Client()
        response = client.post(
            "/api/v1/auth/login/",
            {"username": "testuser", "password": "wrong"},
            content_type="application/json",
        )
        assert response.status_code == 401

    def test_login_nonexistent_user(self) -> None:
        """Login rejects nonexistent user."""
        client = Client()
        response = client.post(
            "/api/v1/auth/login/",
            {"username": "nobody", "password": "pass"},
            content_type="application/json",
        )
        assert response.status_code == 401


@override_settings(CELERY_TASK_ALWAYS_EAGER=True)
class TestPasswordResetFlow(TestCase):
    """Tests for forgot-password → reset-password flow."""

    def setUp(self) -> None:
        self.user = User.objects.create_user("testuser", "t@example.com", "oldpass123")

    def test_forgot_password_returns_success(self) -> None:
        """Forgot password always returns success (prevents enumeration)."""
        client = Client()
        response = client.post(
            "/api/v1/auth/forgot-password/",
            {"email": "t@example.com"},
            content_type="application/json",
        )
        assert response.status_code == 200

    def test_forgot_password_nonexistent_email(self) -> None:
        """Forgot password returns success even for unknown email."""
        client = Client()
        response = client.post(
            "/api/v1/auth/forgot-password/",
            {"email": "unknown@example.com"},
            content_type="application/json",
        )
        assert response.status_code == 200

    def test_reset_password_missing_fields(self) -> None:
        """Reset password rejects missing fields."""
        client = Client()
        response = client.post(
            "/api/v1/auth/reset-password/",
            {"uid": "", "token": "", "new_password": ""},
            content_type="application/json",
        )
        assert response.status_code == 400

    @override_settings(PASSWORD_RESET_URL="https://app.example.com/reset")
    def test_emailed_link_resets_the_password_once(self) -> None:
        """The link starts with PASSWORD_RESET_URL, and its token works a single time."""
        _post("forgot-password", {"email": "t@example.com"})
        link = re.search(r"https?://\S+", mail.outbox[0].body).group()
        assert link.startswith("https://app.example.com/reset?")
        query = parse_qs(urlsplit(link).query)
        data = {"uid": query["uid"][0], "token": query["token"][0], "new_password": "newpass456"}

        assert _post("reset-password", data).status_code == 200
        assert _post("login", {"username": "testuser", "password": "newpass456"}).status_code == 200
        assert _post("reset-password", data).json()["error"] == "invalid_token"

    def test_reset_link_is_not_logged(self) -> None:
        """Neither the token nor the link reaches any log."""
        with _all_logs() as lines:
            _post("forgot-password", {"email": "t@example.com"})
        token = re.search(r"token=(\S+)", mail.outbox[0].body).group(1)
        assert any("Password reset requested" in line for line in lines)  # the logs were captured
        assert token not in "\n".join(lines)
        assert "uid=" not in "\n".join(lines)


@override_settings(CELERY_TASK_ALWAYS_EAGER=True)
class TestOTPFlow(TestCase):
    """Tests for request-otp → verify-otp flow."""

    def test_request_otp_returns_success(self) -> None:
        """Request OTP returns success."""
        client = Client()
        response = client.post(
            "/api/v1/auth/request-otp/",
            {"email": "test@example.com"},
            content_type="application/json",
        )
        assert response.status_code == 200

    def test_verify_otp_invalid(self) -> None:
        """Verify OTP rejects invalid code."""
        client = Client()
        response = client.post(
            "/api/v1/auth/verify-otp/",
            {"email": "test@example.com", "otp": "000000"},
            content_type="application/json",
        )
        assert response.status_code == 400

    def _request_code(self, email: str = "test@example.com") -> str:
        assert _post("request-otp", {"email": email}).status_code == 200
        return re.search(r"\b\d{6}\b", mail.outbox[-1].body).group()

    @staticmethod
    def _verify(code: str, email: str = "test@example.com") -> int:
        return _post("verify-otp", {"email": email, "otp": code}).status_code

    @staticmethod
    def _wrong(code: str) -> str:
        return f"{(int(code) + 1) % 10**6:06d}"

    def test_code_works_once(self) -> None:
        """A code is accepted, then refused when it is replayed."""
        code = self._request_code()
        assert self._verify(code) == 200
        assert self._verify(code) == 400

    def test_code_expires(self) -> None:
        """A code still works just before its lifetime ends, and not after it."""
        now = time.time()
        with override_settings(OTP_TTL_SECONDS=600):
            for age, expected in ((590, True), (610, False)):
                code = issue_otp("test@example.com")
                with mock.patch("time.time", return_value=now + age):
                    assert verify_otp("test@example.com", code) is expected

    @override_settings(OTP_MAX_ATTEMPTS=3)
    def test_attempt_limit(self) -> None:
        """After the last allowed wrong guess, even the right code is refused. A new code starts over."""
        code = self._request_code()
        for _ in range(3):
            assert self._verify(self._wrong(code)) == 400
        assert self._verify(code) == 400
        assert self._verify(self._request_code()) == 200

    @override_settings(OTP_MAX_ATTEMPTS=3)
    def test_last_allowed_attempt_can_succeed(self) -> None:
        """Wrong guesses below the limit do not spoil the code."""
        code = self._request_code()
        for _ in range(2):
            assert self._verify(self._wrong(code)) == 400
        assert self._verify(code) == 200

    def test_parallel_requests_use_a_code_once(self) -> None:
        """A request that read the code just before another one used it is refused."""
        code = issue_otp("test@example.com")
        key = f"otp:code:{email_digest('test@example.com')}"
        stored = cache.get(key)
        assert verify_otp("test@example.com", code)
        with mock.patch("seismic_api.otp.cache.get", return_value=stored):
            assert not verify_otp("test@example.com", code)

    def test_new_code_replaces_the_old_one(self) -> None:
        """Only the latest code for an address is valid."""
        with mock.patch("seismic_api.otp.secrets.randbelow", side_effect=[111111, 222222]):
            old, new = self._request_code(), self._request_code()
        assert self._verify(old) == 400
        assert self._verify(new) == 200

    def test_code_belongs_to_its_address(self) -> None:
        """A code sent to one address does not verify another."""
        code = self._request_code("a@example.com")
        with mock.patch("seismic_api.otp.secrets.randbelow", return_value=int(self._wrong(code))):
            self._request_code("b@example.com")
        assert self._verify(code, "b@example.com") == 400

    def test_code_is_not_logged(self) -> None:
        """The code reaches no log, whether it is requested, mistyped or verified."""
        with _all_logs() as lines:
            code = self._request_code()
            self._verify(self._wrong(code))
            self._verify(code)
            logging.getLogger("seismic_api.auth_views").info("sentinel")
        assert "sentinel" in lines  # the logs were captured
        assert code not in "\n".join(lines)

    def test_failed_email_is_logged_without_the_code(self) -> None:
        """A mail server that is down leaves a trace, but not the code."""
        with (
            mock.patch("seismic_api.otp.secrets.randbelow", return_value=123456),
            mock.patch("seismic_api.auth_views.send_mail", side_effect=ConnectionRefusedError("123456")),
            _all_logs() as lines,
        ):
            assert _post("request-otp", {"email": "test@example.com"}).status_code == 200
        assert any("ConnectionRefusedError" in line for line in lines)
        assert "123456" not in "\n".join(lines)


class TestThrottling(TestCase):
    """Tests for the rate limits. They use the rates of the settings."""

    CALLS = {
        "login": ({"username": "nobody", "password": "x"}, 10),
        "forgot-password": ({"email": "{i}@example.com"}, 5),
        "reset-password": ({"uid": "x", "token": "x", "new_password": "x"}, 10),
        "request-otp": ({"email": "{i}@example.com"}, 5),
        "verify-otp": ({"email": "{i}@example.com", "otp": "000000"}, 10),
    }

    def test_each_endpoint_limits_a_client(self) -> None:
        """The request after the last allowed one gets a 429. Other clients are not affected."""
        for name, (data, limit) in self.CALLS.items():
            with self.subTest(name):
                statuses = [
                    _post(name, {k: v.format(i=i) for k, v in data.items()}).status_code for i in range(limit + 1)
                ]
                assert 429 not in statuses[:-1]
                assert statuses[-1] == 429
                assert _post(name, data, REMOTE_ADDR="10.0.0.9").status_code != 429

    def test_forged_forwarded_for_does_not_escape(self) -> None:
        """A new X-Forwarded-For on each request does not reset the count."""
        data, limit = self.CALLS["login"]
        statuses = [_post("login", data, HTTP_X_FORWARDED_FOR=f"1.2.3.{i}").status_code for i in range(limit + 1)]
        assert statuses[-1] == 429

    def test_logging_in_does_not_escape(self) -> None:
        """Requests with different accounts from one address share a count."""
        data, limit = self.CALLS["login"]
        client = APIClient()
        for i in range(limit + 1):
            client.force_authenticate(User.objects.create_user(f"user{i}"))
            response = client.post("/api/v1/auth/login/", data, format="json")
        assert response.status_code == 429

    def test_mail_to_one_address_is_limited(self) -> None:
        """Many clients together cannot flood an inbox, nor get fresh guesses at its code."""
        User.objects.create_user("victim", "victim@example.com", "pass1234")
        for name in ("request-otp", "forgot-password"):
            with self.subTest(name):
                mail.outbox.clear()
                spellings = ("victim@example.com", "Victim@Example.com")
                statuses = [
                    _post(name, {"email": spellings[i % 2]}, REMOTE_ADDR=f"10.0.0.{i}").status_code for i in range(6)
                ]
                assert statuses == [200] * 5 + [429]
                assert len(mail.outbox) <= 5


@override_settings(CELERY_TASK_ALWAYS_EAGER=True)
class TestProfileEndpoint(TestCase):
    """Tests for GET /api/v1/auth/profile/."""

    def test_profile_requires_auth(self) -> None:
        """Profile endpoint requires authentication."""
        client = Client()
        response = client.get("/api/v1/auth/profile/")
        assert response.status_code == 401

    def test_profile_returns_user_data(self) -> None:
        """Profile returns authenticated user data via JWT."""
        User.objects.create_user("testuser", "t@example.com", "pass1234")
        client = Client()
        # Login to get a valid JWT token
        login_response = client.post(
            "/api/v1/auth/login/",
            {"username": "testuser", "password": "pass1234"},
            content_type="application/json",
        )
        token = login_response.json()["tokens"]["access"]
        response = client.get(
            "/api/v1/auth/profile/",
            HTTP_AUTHORIZATION=f"Bearer {token}",
        )
        assert response.status_code == 200
        data = response.json()
        assert data["username"] == "testuser"
        assert data["email"] == "t@example.com"
