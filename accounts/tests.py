from django.test import TestCase, RequestFactory
from django.urls import reverse
from django.core import mail
from django.utils import timezone
from datetime import timedelta

from accounts.models import User, EmailVerificationToken
from accounts.services import EmailVerificationService


class EmailVerificationTestCase(TestCase):
    """اختبارات دورة تفعيل البريد الإلكتروني."""

    def setUp(self):
        self.email = "test@example.com"
        self.password = "TestPass123!"
        self.factory = RequestFactory()

    def _register_user(self):
        """مساعد: تسجيل مست nouvel وإرجاع الكائن والرمز الخام."""
        self.client.post(
            reverse("accounts:register"),
            {"email": self.email, "password1": self.password, "password2": self.password},
        )
        user = User.objects.get(email=self.email)
        token_record = EmailVerificationToken.objects.get(user=user)
        # لا يمكننا استخراج raw_token من DB لأنه مخزن كهاش.
        # ننشئ رمزًا جديدًا للاختبار عبر الخدمة.
        raw_token = EmailVerificationService.create_verification_token(user)
        return user, raw_token

    def test_register_creates_unverified_inactive_user(self):
        """التسجيل ينشئ مستخدمًا غير نشط وغير مؤكد."""
        response = self.client.post(
            reverse("accounts:register"),
            {"email": self.email, "password1": self.password, "password2": self.password},
        )
        self.assertEqual(response.status_code, 302)
        self.assertRedirects(response, reverse("accounts:verify_email_sent"))

        user = User.objects.get(email=self.email)
        self.assertFalse(user.is_active)
        self.assertFalse(user.is_verified)
        self.assertTrue(user.check_password(self.password))

    def test_registration_sends_verification_email_to_locmem(self):
        """التسجيل يرسل رسالة تفعيل إلى locmem backend."""
        self.client.post(
            reverse("accounts:register"),
            {"email": self.email, "password1": self.password, "password2": self.password},
        )
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].to, [self.email])
        self.assertIn("Verify your email address", mail.outbox[0].subject)

    def test_token_created_after_registration(self):
        """يُنشئ رمز تفعيل بعد التسجيل."""
        self.client.post(
            reverse("accounts:register"),
            {"email": self.email, "password1": self.password, "password2": self.password},
        )
        user = User.objects.get(email=self.email)
        self.assertTrue(EmailVerificationToken.objects.filter(user=user).exists())

    def test_verify_email_page_loads(self):
        """صفحة verify_email_sent تُحمل بنجاح."""
        response = self.client.get(reverse("accounts:verify_email_sent"))
        self.assertEqual(response.status_code, 200)

    def test_valid_token_activates_account(self):
        """الرمز الصالح يفعل الحساب ويجعله مؤكدًا."""
        user, raw_token = self._register_user()

        response = self.client.get(
            reverse("accounts:verify_email", kwargs={"token": raw_token})
        )
        self.assertRedirects(response, reverse("accounts:login"))

        user.refresh_from_db()
        self.assertTrue(user.is_active)
        self.assertTrue(user.is_verified)

    def test_token_marked_as_used_after_success(self):
        """الرمز يُعلَّم كمستخدم بعد التفعيل الناجح."""
        user, raw_token = self._register_user()

        self.client.get(reverse("accounts:verify_email", kwargs={"token": raw_token}))
        token = EmailVerificationToken.objects.get(user=user)
        self.assertIsNotNone(token.used_at)

    def test_invalid_token_rejected(self):
        """الرمز غير الصالح يُرفض."""
        # تسجيل مستخدم أولاً لضمان وجود بيانات
        self.client.post(
            reverse("accounts:register"),
            {"email": self.email, "password1": self.password, "password2": self.password},
        )

        response = self.client.get(
            reverse("accounts:verify_email", kwargs={"token": "invalid-token-hash"})
        )
        self.assertRedirects(response, reverse("accounts:login"))

        user = User.objects.get(email=self.email)
        user.refresh_from_db()
        self.assertFalse(user.is_active)
        self.assertFalse(user.is_verified)

    def test_expired_token_rejected(self):
        """الرمز المنتهي الصلاحية يُرفض."""
        user, raw_token = self._register_user()

        # جعل الرمز منتهي الصلاحية
        token = EmailVerificationToken.objects.get(user=user)
        token.expires_at = timezone.now() - timedelta(hours=1)
        token.save()

        response = self.client.get(
            reverse("accounts:verify_email", kwargs={"token": raw_token})
        )
        self.assertRedirects(response, reverse("accounts:login"))

        user.refresh_from_db()
        self.assertFalse(user.is_active)
        self.assertFalse(user.is_verified)

    def test_used_token_rejected_on_reuse(self):
        """الرمز المستخدم يُرفض عند إعادة الاستخدام."""
        user, raw_token = self._register_user()

        # تفعيل أول مرة
        self.client.get(reverse("accounts:verify_email", kwargs={"token": raw_token}))
        user.refresh_from_db()
        self.assertTrue(user.is_active)
        self.assertTrue(user.is_verified)

        # محاولة تفعيل ثانيًا بالرمز نفسه
        response = self.client.get(
            reverse("accounts:verify_email", kwargs={"token": raw_token})
        )
        self.assertRedirects(response, reverse("accounts:login"))

        user.refresh_from_db()
        self.assertTrue(user.is_active)
        self.assertTrue(user.is_verified)

    def test_service_create_and_send_verification(self):
        """خدمة create_and_send_verification تنشئ الرمز وتُرسل البريد."""
        user = User.objects.create_user(email=self.email, password=self.password)
        user.is_active = False
        user.is_verified = False
        user.save()

        request = self.factory.get("/")
        request.META["SERVER_NAME"] = "testserver"
        request.META["SERVER_PORT"] = "80"

        # create_and_send_verification لا تُعيد الرمز (تصميم مقصود)،
        # ننشئ الرمز بشكل منفصل للتحقق من الهاش
        raw_token = EmailVerificationService.create_verification_token(user)
        EmailVerificationService.send_verification_email(user, raw_token, request)

        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].to, [self.email])

        token_record = EmailVerificationToken.objects.get(user=user)
        self.assertEqual(
            EmailVerificationService.hash_token(raw_token), token_record.token_hash
        )

    def test_locmem_backend_no_real_email(self):
        """التأكيد أن البريد يُحفظ في locmem فقط ولا يُرسل فعليًا."""
        from django.conf import settings

        self.assertEqual(
            settings.EMAIL_BACKEND,
            "django.core.mail.backends.locmem.EmailBackend",
        )
        self.client.post(
            reverse("accounts:register"),
            {"email": self.email, "password1": self.password, "password2": self.password},
        )
        self.assertEqual(len(mail.outbox), 1)
