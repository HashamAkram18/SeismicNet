"""Authentication views — register, login, forgot/reset password, OTP."""

from __future__ import annotations

import logging
from urllib.parse import urlencode

from django.conf import settings
from django.contrib.auth.models import User
from django.contrib.auth.tokens import default_token_generator
from django.core.mail import send_mail
from django.utils.encoding import force_bytes
from django.utils.http import urlsafe_base64_decode, urlsafe_base64_encode
from rest_framework import status
from rest_framework.permissions import AllowAny, IsAuthenticated
from rest_framework.request import Request
from rest_framework.response import Response
from rest_framework.views import APIView
from rest_framework_simplejwt.tokens import RefreshToken

from seismic_api.otp import issue_otp, verify_otp
from seismic_api.throttles import ClientThrottle, EmailThrottle

logger = logging.getLogger(__name__)


def _send_email(subject: str, message: str, recipient: str) -> None:
    """Send an email. A failure is logged without the message, which holds a secret."""
    try:
        send_mail(subject=subject, message=message, from_email=None, recipient_list=[recipient])
    except (OSError, ValueError) as exc:  # SMTP and network errors, or an address that cannot be a header
        logger.error("Could not send the email %r: %s", subject, type(exc).__name__)


class RegisterView(APIView):
    """POST /api/v1/auth/register/ — Create a new user account."""

    permission_classes = [AllowAny]

    def post(self, request: Request) -> Response:
        username = request.data.get("username", "").strip()
        email = request.data.get("email", "").strip()
        password = request.data.get("password", "")
        first_name = request.data.get("first_name", "")
        last_name = request.data.get("last_name", "")

        if not username or not email or not password:
            return Response(
                {"error": "missing_fields", "detail": "username, email, and password are required"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        if User.objects.filter(username=username).exists():
            return Response(
                {"error": "username_taken", "detail": "A user with that username already exists"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        if User.objects.filter(email=email).exists():
            return Response(
                {"error": "email_taken", "detail": "A user with that email already exists"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        user = User.objects.create_user(
            username=username,
            email=email,
            password=password,
            first_name=first_name,
            last_name=last_name,
        )

        refresh = RefreshToken.for_user(user)

        return Response(
            {
                "user": {
                    "id": user.id,
                    "username": user.username,
                    "email": user.email,
                    "first_name": user.first_name,
                    "last_name": user.last_name,
                },
                "tokens": {
                    "access": str(refresh.access_token),
                    "refresh": str(refresh),
                },
            },
            status=status.HTTP_201_CREATED,
        )


class LoginView(APIView):
    """POST /api/v1/auth/login/ — Authenticate and get JWT tokens."""

    permission_classes = [AllowAny]
    throttle_classes = [ClientThrottle]
    throttle_scope = "login"

    def post(self, request: Request) -> Response:
        username = request.data.get("username", "")
        password = request.data.get("password", "")

        if not username or not password:
            return Response(
                {"error": "missing_credentials", "detail": "username and password are required"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            user = User.objects.get(username=username)
        except User.DoesNotExist:
            return Response(
                {"error": "invalid_credentials", "detail": "Invalid username or password"},
                status=status.HTTP_401_UNAUTHORIZED,
            )

        if not user.check_password(password):
            return Response(
                {"error": "invalid_credentials", "detail": "Invalid username or password"},
                status=status.HTTP_401_UNAUTHORIZED,
            )

        refresh = RefreshToken.for_user(user)

        return Response(
            {
                "user": {
                    "id": user.id,
                    "username": user.username,
                    "email": user.email,
                    "first_name": user.first_name,
                    "last_name": user.last_name,
                },
                "tokens": {
                    "access": str(refresh.access_token),
                    "refresh": str(refresh),
                },
            },
            status=status.HTTP_200_OK,
        )


class ForgotPasswordView(APIView):
    """POST /api/v1/auth/forgot-password/ — Send password reset email."""

    permission_classes = [AllowAny]
    throttle_classes = [ClientThrottle, EmailThrottle]
    throttle_scope = "forgot_password"
    email_throttle_scope = "forgot_password_email"

    def post(self, request: Request) -> Response:
        email = request.data.get("email", "").strip()

        if not email:
            return Response(
                {"error": "missing_email", "detail": "email is required"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        # Always return success to prevent email enumeration
        try:
            user = User.objects.get(email=email)
            token = default_token_generator.make_token(user)
            uid = urlsafe_base64_encode(force_bytes(user.pk))

            # Never log the link: whoever reads it can take over the account
            reset_link = f"{settings.PASSWORD_RESET_URL}?{urlencode({'uid': uid, 'token': token})}"
            logger.info("Password reset requested for user %s", user.pk)
            _send_email("SeismicNet — Password Reset", f"Click to reset your password: {reset_link}", email)
        except User.DoesNotExist:
            pass

        return Response(
            {"detail": "If an account with that email exists, a reset link has been sent"},
            status=status.HTTP_200_OK,
        )


class ResetPasswordView(APIView):
    """POST /api/v1/auth/reset-password/ — Reset password with token."""

    permission_classes = [AllowAny]
    throttle_classes = [ClientThrottle]
    throttle_scope = "reset_password"

    def post(self, request: Request) -> Response:
        uid = request.data.get("uid", "")
        token = request.data.get("token", "")
        new_password = request.data.get("new_password", "")

        if not uid or not token or not new_password:
            return Response(
                {"error": "missing_fields", "detail": "uid, token, and new_password are required"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        try:
            user_pk = urlsafe_base64_decode(uid).decode()
            user = User.objects.get(pk=user_pk)
        except (TypeError, ValueError, User.DoesNotExist):
            return Response(
                {"error": "invalid_uid", "detail": "Invalid reset link"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        if not default_token_generator.check_token(user, token):
            return Response(
                {"error": "invalid_token", "detail": "Invalid or expired reset token"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        user.set_password(new_password)
        user.save()

        return Response(
            {"detail": "Password has been reset successfully"},
            status=status.HTTP_200_OK,
        )


class RequestOTPView(APIView):
    """POST /api/v1/auth/request-otp/ — Request a one-time password."""

    permission_classes = [AllowAny]
    throttle_classes = [ClientThrottle, EmailThrottle]
    throttle_scope = "request_otp"
    email_throttle_scope = "request_otp_email"

    def post(self, request: Request) -> Response:
        email = request.data.get("email", "").strip()

        if not email:
            return Response(
                {"error": "missing_email", "detail": "email is required"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        # Never log the code
        otp = issue_otp(email)
        minutes = settings.OTP_TTL_SECONDS // 60
        _send_email(
            "SeismicNet — Your OTP Code",
            f"Your one-time password is: {otp}\nIt works once and expires in {minutes} minutes.",
            email,
        )

        return Response(
            {"detail": "OTP sent to your email"},
            status=status.HTTP_200_OK,
        )


class VerifyOTPView(APIView):
    """POST /api/v1/auth/verify-otp/ — Verify an OTP code."""

    permission_classes = [AllowAny]
    throttle_classes = [ClientThrottle]
    throttle_scope = "verify_otp"

    def post(self, request: Request) -> Response:
        email = request.data.get("email", "").strip()
        otp = request.data.get("otp", "")

        if not email or not otp:
            return Response(
                {"error": "missing_fields", "detail": "email and otp are required"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        if not verify_otp(email, str(otp).strip()):
            return Response(
                {"error": "invalid_otp", "detail": "Invalid or expired OTP"},
                status=status.HTTP_400_BAD_REQUEST,
            )

        return Response(
            {"detail": "OTP verified successfully"},
            status=status.HTTP_200_OK,
        )


class ProfileView(APIView):
    """GET /api/v1/auth/profile/ — Get current user profile."""

    permission_classes = [IsAuthenticated]

    def get(self, request: Request) -> Response:
        user = request.user
        return Response(
            {
                "id": user.id,
                "username": user.username,
                "email": user.email,
                "first_name": user.first_name,
                "last_name": user.last_name,
                "is_staff": user.is_staff,
                "date_joined": user.date_joined.isoformat(),
            },
            status=status.HTTP_200_OK,
        )
