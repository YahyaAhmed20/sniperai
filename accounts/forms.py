from django import forms
from django.contrib.auth import get_user_model
from django.contrib.auth.forms import (
    AuthenticationForm,
    PasswordResetForm,
    UserChangeForm,
    UserCreationForm,
)
from django.contrib.auth.password_validation import validate_password
from django.core.exceptions import ValidationError

from .models import User


class CustomUserCreationForm(UserCreationForm):
    class Meta(UserCreationForm.Meta):
        model = User
        fields = ("email",)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.fields["email"].required = True


class CustomUserChangeForm(UserChangeForm):
    class Meta(UserChangeForm.Meta):
        model = User
        fields = ("email", "password", "is_active", "is_staff", "is_superuser", "groups", "user_permissions")


class RegistrationForm(forms.Form):
    email = forms.EmailField(
        label="Email address",
        required=True,
        widget=forms.EmailInput(attrs={"class": "form-control", "placeholder": "Enter your email"}),
    )
    organization_name = forms.CharField(
        label="Organization Name",
        required=True,
        max_length=255,
        widget=forms.TextInput(attrs={"class": "form-control", "placeholder": "Enter your organization name"}),
    )
    password1 = forms.CharField(
        label="Password",
        required=True,
        widget=forms.PasswordInput(attrs={"class": "form-control", "placeholder": "Enter your password"}),
    )
    password2 = forms.CharField(
        label="Confirm password",
        required=True,
        widget=forms.PasswordInput(attrs={"class": "form-control", "placeholder": "Confirm your password"}),
    )

    def clean_email(self):
        email = self.cleaned_data.get("email")
        if email:
            email = email.strip().lower()
            if User.objects.filter(email__iexact=email).exists():
                raise ValidationError("A user with this email address already exists.")
        return email

    def clean_organization_name(self):
        org_name = self.cleaned_data.get("organization_name")
        if org_name:
            org_name = org_name.strip()
            if not org_name:
                raise ValidationError("Organization name cannot be empty.")
        return org_name

    def clean_password2(self):
        password1 = self.cleaned_data.get("password1")
        password2 = self.cleaned_data.get("password2")
        if password1 and password2 and password1 != password2:
            raise ValidationError("The two password fields didn't match.")
        return password2

    def clean_password1(self):
        password = self.cleaned_data.get("password1")
        if password:
            validate_password(password)
        return password

    def save(self, commit=True):
        email = self.cleaned_data["email"]
        password = self.cleaned_data["password1"]
        user = User(email=email, is_active=False, is_verified=False)
        user.set_password(password)
        if commit:
            user.save()
        return user


class VerifiedPasswordResetForm(PasswordResetForm):
    """Password reset form that only allows active, verified users with usable passwords."""

    def get_users(self, email):
        """Return only active, verified users with usable passwords matching the email."""
        UserModel = get_user_model()
        email_field_name = UserModel.get_email_field_name()
        active_users = UserModel._default_manager.filter(
            **{
                "%s__iexact" % email_field_name: email,
                "is_active": True,
                "is_verified": True,
            },
        )
        return (
            u
            for u in active_users
            if u.has_usable_password()
        )


class VerifiedAuthenticationForm(AuthenticationForm):
    """Authentication form that rejects unverified users."""

    def confirm_login_allowed(self, user):
        super().confirm_login_allowed(user)
        if not user.is_verified:
            raise ValidationError(
                "This account has not been verified. Please check your email.",
                code="not_verified",
            )
