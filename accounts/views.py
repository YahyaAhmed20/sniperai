import logging
from django.contrib import messages
from django.contrib.auth import get_user_model
from django.contrib.auth.views import PasswordResetConfirmView
from django.db import transaction
from django.shortcuts import redirect, render
from django.urls import reverse
from django.utils import timezone
from django.utils.http import urlsafe_base64_decode

logger = logging.getLogger(__name__)

from .forms import RegistrationForm
from .models import EmailVerificationToken, User
from .services import EmailVerificationService


def register(request):
    """Handle user registration with email verification."""
    if request.user.is_authenticated:
        return redirect(reverse('core:home'))

    if request.method == 'POST':
        form = RegistrationForm(request.POST)
        if form.is_valid():
            try:
                user = form.save(commit=True)
                # form.save() creates user with is_active=False, is_verified=False
                EmailVerificationService.create_and_send_verification(user, request)
                messages.success(
                    request,
                    'Registration successful. Please check your email to verify your account.'
                )
                return redirect(reverse('accounts:verify_email_sent'))
            except Exception:
                # If email sending fails, the user remains is_active=False and is_verified=False.
                # The account is not activated.
                logger.exception("Registration failed during account creation or email verification")
                messages.error(
                    request,
                    'Registration failed. Please try again later.'
                )
        return render(request, 'accounts/register.html', {'form': form})

    form = RegistrationForm()
    return render(request, 'accounts/register.html', {'form': form})


def verify_email_sent(request):
    """Show confirmation that verification email was sent."""
    return render(request, 'accounts/verify_email_sent.html')


def verify_email(request, token):
    """Verify email address using the verification token."""
    token_hash = EmailVerificationService.hash_token(token)

    with transaction.atomic():
        try:
            token_record = (
                EmailVerificationToken.objects.select_for_update()
                .select_related('user')
                .get(token_hash=token_hash)
            )
        except EmailVerificationToken.DoesNotExist:
            messages.error(request, 'Invalid verification link.')
            return redirect(reverse('accounts:login'))

        # Check if already used
        if token_record.used_at is not None:
            messages.error(request, 'This verification link has already been used.')
            return redirect(reverse('accounts:login'))

        # Check if expired
        if timezone.now() > token_record.expires_at:
            messages.error(request, 'This verification link has expired.')
            return redirect(reverse('accounts:login'))

        user = token_record.user

        # Require user to be inactive AND unverified before activation
        if user.is_active or user.is_verified:
            messages.info(request, 'Your account is already active and verified.')
            return redirect(reverse('accounts:login'))

        # Activate the user atomically
        user.is_verified = True
        user.is_active = True
        user.save(update_fields=['is_verified', 'is_active'])
        token_record.used_at = timezone.now()
        token_record.save(update_fields=['used_at'])

    messages.success(
        request,
        'Your email has been verified. You can now log in.'
    )
    return redirect(reverse('accounts:login'))


class VerifiedPasswordResetConfirmView(PasswordResetConfirmView):
    """Password reset confirmation that enforces active and verified user."""

    template_name = 'accounts/password_reset_confirm.html'
    post_reset_login = False
    post_reset_login_url = 'accounts:login'

    def get_user(self, uidb64):
        """Reject inactive or unverified users before the reset form is displayed."""
        UserModel = get_user_model()
        try:
            uid = urlsafe_base64_decode(uidb64)
            user = UserModel._default_manager.get(pk=uid)
        except (TypeError, ValueError, OverflowError, UserModel.DoesNotExist):
            user = None

        if user is not None and (not user.is_active or not user.is_verified):
            user = None

        return user

    def form_valid(self, form):
        user = self.user
        if not user.is_active or not user.is_verified:
            messages.error(
                self.request,
                'Your account is not active or verified. Please verify your email before resetting your password.'
            )
            return redirect('accounts:login')
        return super().form_valid(form)
