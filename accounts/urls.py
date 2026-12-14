from django.contrib.auth import views as auth_views
from django.urls import path, reverse_lazy

from . import views
from .forms import VerifiedAuthenticationForm, VerifiedPasswordResetForm

app_name = 'accounts'

urlpatterns = [
    path(
        'login/',
        auth_views.LoginView.as_view(
            template_name='accounts/login.html',
            redirect_authenticated_user=True,
            authentication_form=VerifiedAuthenticationForm,
        ),
        name='login',
    ),
    path(
        'logout/',
        auth_views.LogoutView.as_view(),
        name='logout',
    ),
    path(
        'register/',
        views.register,
        name='register',
    ),
    path(
        'verify-email-sent/',
        views.verify_email_sent,
        name='verify_email_sent',
    ),
    path(
        'verify-email/<str:token>/',
        views.verify_email,
        name='verify_email',
    ),
    path(
        'password-reset/',
        auth_views.PasswordResetView.as_view(
            template_name='accounts/password_reset_form.html',
            email_template_name='accounts/emails/password_reset_email.txt',
            html_email_template_name='accounts/emails/password_reset_email.html',
            success_url=reverse_lazy('accounts:password_reset_done'),
            subject_template_name='accounts/password_reset_subject.txt',
            form_class=VerifiedPasswordResetForm,
        ),
        name='password_reset',
    ),
    path(
        'password-reset/done/',
        auth_views.PasswordResetDoneView.as_view(
            template_name='accounts/password_reset_done.html',
        ),
        name='password_reset_done',
    ),
    path(
        'password-reset-confirm/<uidb64>/<token>/',
        views.VerifiedPasswordResetConfirmView.as_view(
            template_name='accounts/password_reset_confirm.html',
            post_reset_login=False,
            post_reset_login_url='accounts:login',
            success_url=reverse_lazy('accounts:password_reset_complete'),
        ),
        name='password_reset_confirm',
    ),
    path(
        'password-reset-complete/',
        auth_views.PasswordResetCompleteView.as_view(
            template_name='accounts/password_reset_complete.html',
        ),
        name='password_reset_complete',
    ),
]
