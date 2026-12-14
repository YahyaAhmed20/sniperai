import hashlib
import secrets
from datetime import timedelta

from django.conf import settings
from django.core.mail import send_mail
from django.db import transaction
from django.template.loader import render_to_string
from django.urls import reverse
from django.utils import timezone

from .models import EmailVerificationToken, User


class EmailVerificationService:
    """Service for generating and managing email verification tokens."""

    TOKEN_LENGTH = 32
    EXPIRATION_HOURS = 24

    @classmethod
    def generate_token(cls) -> str:
        """Generate a cryptographically secure random token."""
        return secrets.token_urlsafe(cls.TOKEN_LENGTH)

    @classmethod
    def hash_token(cls, token: str) -> str:
        """Return the SHA-256 hash of a token."""
        return hashlib.sha256(token.encode("utf-8")).hexdigest()

    @classmethod
    def create_verification_token(cls, user: User) -> str:
        """
        Create a new EmailVerificationToken for the given user.

        Any existing unused token for the user is replaced.
        Returns the raw (unhashed) token to be sent to the user.
        """
        raw_token = cls.generate_token()
        token_hash = cls.hash_token(raw_token)
        expires_at = timezone.now() + timedelta(hours=cls.EXPIRATION_HOURS)

        with transaction.atomic():
            EmailVerificationToken.objects.filter(user=user).delete()
            EmailVerificationToken.objects.create(
                user=user,
                token_hash=token_hash,
                expires_at=expires_at,
            )

        return raw_token

    @classmethod
    def send_verification_email(cls, user: User, raw_token: str, request) -> None:
        """
        Send the verification email to the user.

        Builds an absolute verification URL using the request's scheme and host.
        """
        verify_path = reverse("accounts:verify_email", kwargs={"token": raw_token})
        verify_url = request.build_absolute_uri(verify_path)

        subject = "Verify your email address"
        message = render_to_string(
            "accounts/emails/verification_email.txt",
            {
                "user": user,
                "verify_url": verify_url,
            },
        )
        html_message = render_to_string(
            "accounts/emails/verification_email.html",
            {
                "user": user,
                "verify_url": verify_url,
            },
        )

        send_mail(
            subject=subject,
            message=message,
            from_email=settings.DEFAULT_FROM_EMAIL,
            recipient_list=[user.email],
            html_message=html_message,
            fail_silently=False,
        )

    @classmethod
    def create_and_send_verification(cls, user: User, request) -> None:
        """
        Convenience method to create a token and send the verification email.
        """
        raw_token = cls.create_verification_token(user)
        cls.send_verification_email(user, raw_token, request)
