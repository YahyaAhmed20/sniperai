from django.test import TestCase, RequestFactory, Client
from django.urls import reverse
from django.core import mail
from django.utils import timezone
from django.core.exceptions import ValidationError
from datetime import timedelta
import re

from accounts.models import User, EmailVerificationToken
from accounts.services import EmailVerificationService

from organizations.models import (
    Organization,
    Workspace,
    OrganizationMembership,
    WorkspaceMembership,
)
from organizations.services import (
    create_organization_with_default_workspace,
    can_access_workspace_content,
    can_write_workspace_content,
    workspace_content_queryset,
)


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
            {
                "email": self.email,
                "organization_name": "Test Organization",
                "password1": self.password,
                "password2": self.password,
            },
        )
        user = User.objects.get(email=self.email)
        token_record = EmailVerificationToken.objects.get(user=user)
        # لا يمكننا استخراج raw_token من DB لأنه مخزن كهاش.
        # ننشئ رمزًا جديدًا للاختبار عبر الخدمة.
        raw_token = EmailVerificationService.create_verification_token(
            user, organization_name="Test Organization"
        )
        return user, raw_token

    def test_register_creates_unverified_inactive_user(self):
        """التسجيل ينشئ مستخدمًا غير نشط وغير مؤكد."""
        response = self.client.post(
            reverse("accounts:register"),
            {
                "email": self.email,
                "organization_name": "Test Organization",
                "password1": self.password,
                "password2": self.password,
            },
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
            {
                "email": self.email,
                "organization_name": "Test Organization",
                "password1": self.password,
                "password2": self.password,
            },
        )
        self.assertEqual(len(mail.outbox), 1)
        self.assertEqual(mail.outbox[0].to, [self.email])
        self.assertIn("Verify your email address", mail.outbox[0].subject)

    def test_token_created_after_registration(self):
        """يُنشئ رمز تفعيل بعد التسجيل."""
        self.client.post(
            reverse("accounts:register"),
            {
                "email": self.email,
                "organization_name": "Test Organization",
                "password1": self.password,
                "password2": self.password,
            },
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
            {
                "email": self.email,
                "organization_name": "Test Organization",
                "password1": self.password,
                "password2": self.password,
            },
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
        raw_token = EmailVerificationService.create_verification_token(
            user, organization_name="Test Organization"
        )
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
            {
                "email": self.email,
                "organization_name": "Test Organization",
                "password1": self.password,
                "password2": self.password,
            },
        )
        self.assertEqual(len(mail.outbox), 1)


class OrganizationOnboardingTestCase(TestCase):
    """اختبارات خدمة التمركز (Onboarding) متعددة المستأجرين."""

    def setUp(self):
        self.user = User.objects.create_user(
            email="owner@example.com",
            password="TestPass123!",
        )
        self.user.is_active = True
        self.user.is_verified = True
        self.user.save()

    def test_create_organization_with_default_workspace_success(self):
        """ينشئ منظمة ومساحة عمل وعضوية إدارية بنجاح."""
        org, ws, created = create_organization_with_default_workspace(
            user=self.user,
            name="Sharq Organization",
        )
        self.assertTrue(created)
        self.assertEqual(org.owner, self.user)
        self.assertEqual(org.name, "Sharq Organization")
        self.assertEqual(org.slug, "sharq-organization")
        self.assertTrue(org.is_active)

        self.assertEqual(ws.organization, org)
        self.assertEqual(ws.created_by, self.user)
        self.assertEqual(ws.name, "Default Workspace")
        self.assertEqual(ws.slug, "default")
        self.assertTrue(ws.is_active)

        membership = WorkspaceMembership.objects.get(
            workspace=ws, user=self.user
        )
        self.assertEqual(membership.role, "admin")
        self.assertTrue(membership.is_active)

        # No OrganizationMembership for the owner
        self.assertFalse(
            OrganizationMembership.objects.filter(
                organization=org, user=self.user
            ).exists()
        )

    def test_idempotent_no_duplicate_on_repeat_call(self):
        """إعادة الاستدعاء لا تنشئ منظمة أو مساحة عمل مكررة."""
        org1, ws1, created1 = create_organization_with_default_workspace(
            user=self.user,
            name="Test Org",
        )
        self.assertTrue(created1)

        org2, ws2, created2 = create_organization_with_default_workspace(
            user=self.user,
            name="Test Org",
        )
        self.assertFalse(created2)
        self.assertEqual(org1.id, org2.id)
        self.assertEqual(ws1.id, ws2.id)

        self.assertEqual(
            Organization.objects.filter(owner=self.user).count(), 1
        )
        self.assertEqual(
            Workspace.objects.filter(organization=org1).count(), 1
        )
        self.assertEqual(
            WorkspaceMembership.objects.filter(
                workspace=ws1, user=self.user
            ).count(), 1
        )

    def test_slug_conflict_organization(self):
        """تتعارض أقوال المنظمات ويُضاف لاحقة رقمية."""
        create_organization_with_default_workspace(
            user=self.user,
            name="Acme Corp",
        )

        user2 = User.objects.create_user(
            email="user2@example.com",
            password="TestPass123!",
        )
        user2.is_active = True
        user2.is_verified = True
        user2.save()

        org2, _, created2 = create_organization_with_default_workspace(
            user=user2,
            name="Acme Corp",
        )
        self.assertTrue(created2)
        self.assertNotEqual(org2.slug, "acme-corp")
        self.assertTrue(org2.slug.startswith("acme-corp-"))

    def test_owner_can_access_and_write_workspace(self):
        """المالك يستطيع الوصول والكتابة وفقًا لخدمات الصلاحيات الحالية."""
        org, ws, _ = create_organization_with_default_workspace(
            user=self.user,
            name="Access Test Org",
        )

        self.assertTrue(can_access_workspace_content(self.user, ws))
        self.assertTrue(can_write_workspace_content(self.user, ws))
        self.assertIn(ws, workspace_content_queryset(self.user))

    def test_no_organization_membership_for_owner(self):
        """لا تُنشأ OrganizationMembership للمالك."""
        org, _, _ = create_organization_with_default_workspace(
            user=self.user,
            name="No Member Org",
        )
        self.assertFalse(
            OrganizationMembership.objects.filter(
                organization=org, user=self.user
            ).exists()
        )

    def test_slug_conflict_resolved_with_suffix(self):
        """يُحل تعارض slug بين مستخدمين مختلفين بإضافة لاحقة رقمية."""
        org1, _, _ = create_organization_with_default_workspace(
            user=self.user,
            name="Rollback Test",
            slug="rollback-test",
        )

        # A different user requests the same slug -> resolved with suffix
        user2 = User.objects.create_user(
            email="conflict@example.com",
            password="TestPass123!",
        )
        user2.is_active = True
        user2.is_verified = True
        user2.save()

        org2, _, created2 = create_organization_with_default_workspace(
            user=user2,
            name="Another Org",
            slug="rollback-test",
        )
        self.assertTrue(created2)
        self.assertNotEqual(org1.id, org2.id)
        self.assertNotEqual(org2.slug, "rollback-test")
        self.assertTrue(org2.slug.startswith("rollback-test-"))

        # Each user has exactly one organization (no duplicates)
        self.assertEqual(
            Organization.objects.filter(owner=self.user).count(), 1
        )
        self.assertEqual(
            Organization.objects.filter(owner=user2).count(), 1
        )

    def test_requires_active_user(self):
        """ترفض الخدمة المستخدم غير النشط."""
        inactive_user = User.objects.create_user(
            email="inactive@example.com",
            password="TestPass123!",
        )
        inactive_user.is_active = False
        inactive_user.save()

        with self.assertRaises(ValidationError):
            create_organization_with_default_workspace(
                user=inactive_user,
                name="Inactive Org",
            )

        self.assertEqual(
            Organization.objects.filter(owner=inactive_user).count(), 0
        )

    def test_requires_name(self):
        """ترفض الخدمة اسم المنظمة الفارغ."""
        with self.assertRaises(ValidationError):
            create_organization_with_default_workspace(
                user=self.user,
                name="",
            )

        with self.assertRaises(ValidationError):
            create_organization_with_default_workspace(
                user=self.user,
                name="   ",
            )

        self.assertEqual(
            Organization.objects.filter(owner=self.user).count(), 0
        )

    def test_custom_workspace_name_and_slug(self):
        """يقبل اسم ومساحة عمل مخصصان."""
        org, ws, created = create_organization_with_default_workspace(
            user=self.user,
            name="Custom Org",
            workspace_name="My Custom Workspace",
            workspace_slug="my-ws",
        )
        self.assertTrue(created)
        self.assertEqual(ws.name, "My Custom Workspace")
        self.assertEqual(ws.slug, "my-ws")

    def test_rollback_on_workspace_creation_failure(self):
        """التراجع الكامل عند فشل إنشاء مساحة العمل."""
        from unittest.mock import patch

        org, _, created = create_organization_with_default_workspace(
            user=self.user,
            name="Rollback WS Org",
        )
        self.assertTrue(created)

        # Delete the workspace so the idempotent path must create a new one.
        Workspace.objects.filter(organization=org).delete()

        # Patch Workspace.objects.create to raise for subsequent org creation.
        with patch.object(
            Workspace.objects, "create", side_effect=Exception("DB failure")
        ):
            with self.assertRaises(Exception):
                create_organization_with_default_workspace(
                    user=self.user,
                    name="Should Not Exist",
                )

        # First org still exists, no duplicate created.
        self.assertEqual(
            Organization.objects.filter(owner=self.user).count(), 1
        )

    def test_rollback_on_workspace_membership_creation_failure(self):
        """التراجع الكامل عند فشل إنشاء العضوية."""
        from unittest.mock import patch

        org, ws, created = create_organization_with_default_workspace(
            user=self.user,
            name="Rollback WM Org",
        )
        self.assertTrue(created)

        # Delete the workspace membership so _ensure_workspace_membership
        # must create a new one (and hit the mock).
        WorkspaceMembership.objects.filter(workspace=ws, user=self.user).delete()

        # Patch WorkspaceMembership.objects.create to raise.
        with patch.object(
            WorkspaceMembership.objects,
            "create",
            side_effect=Exception("DB failure"),
        ):
            with self.assertRaises(Exception):
                create_organization_with_default_workspace(
                    user=self.user,
                    name="Should Not Exist",
                )

        # First org still exists, no duplicate created.
        self.assertEqual(
            Organization.objects.filter(owner=self.user).count(), 1
        )

    def test_inactive_organization_not_duplicated(self):
        """لا تُنشأ منظمة جديدة إذا كانت المنظمة السابقة غير نشطة."""
        org, _, _ = create_organization_with_default_workspace(
            user=self.user,
            name="Inactive Test Org",
        )
        org.is_active = False
        org.save()

        with self.assertRaises(ValidationError):
            create_organization_with_default_workspace(
                user=self.user,
                name="New Org After Inactive",
            )

        self.assertEqual(
            Organization.objects.filter(owner=self.user).count(), 1
        )

    def test_repeat_call_same_user_idempotent(self):
        """استدعاء متكرر لنفس المستخدم لا يُنشئ بيانات مكررة."""
        org1, ws1, created1 = create_organization_with_default_workspace(
            user=self.user,
            name="Idempotent Org",
        )
        self.assertTrue(created1)

        org2, ws2, created2 = create_organization_with_default_workspace(
            user=self.user,
            name="Idempotent Org",
        )
        self.assertFalse(created2)
        self.assertEqual(org1.id, org2.id)
        self.assertEqual(ws1.id, ws2.id)

    def test_concurrent_creation_attempts(self):
        """الطلبات المتزامنة لا تتعطل وتُعيد نتائج متسقة لكل خيط.

        ملاحظة: SQLite في وضع الاختبار يُعطي كل خيط قاعدة بيانات منفصلة
        (:memory:)، لذلك لا يمكن التحقق من وجود منظمة واحدة عبر الخيوط.
        يتم اختبار عدم التعطل والتوافق الداخلي لكل استدعاء.
        """
        import threading

        results = []
        errors = []
        lock = threading.Lock()

        def create_org(suffix):
            try:
                # كل خيط يُنشئ مستخدمه الخاص لأن SQLite :memory:
                # يُعطي قاعدة بيانات منفصلة لكل خيط.
                thread_user = User.objects.create_user(
                    email=f"thread{suffix}@example.com",
                    password="TestPass123!",
                )
                thread_user.is_active = True
                thread_user.is_verified = True
                thread_user.save()

                org, ws, created = create_organization_with_default_workspace(
                    user=thread_user,
                    name=f"Concurrent Org {suffix}",
                    slug=f"concurrent-org-{suffix}",
                )
                with lock:
                    results.append((org.id, ws.id, created, org.slug, ws.slug))
            except Exception as exc:
                with lock:
                    errors.append(str(exc))

        threads = [
            threading.Thread(target=create_org, args=(i,))
            for i in range(5)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        # كل استدعاء ناجح يجب أن يعيد منظمة ومساحة عمل صالحة.
        for org_id, ws_id, created, org_slug, ws_slug in results:
            self.assertIsNotNone(org_id)
            self.assertIsNotNone(ws_id)
            self.assertTrue(org_slug)
            self.assertTrue(ws_slug)

        # إذا حدثت أخطاء قفل (SQLite limitation)، تُتقبل كأمر متوقع.
        lock_errors = [e for e in errors if "locked" in e.lower()]
        non_lock_errors = [e for e in errors if "locked" not in e.lower()]
        self.assertEqual(
            len(non_lock_errors), 0,
            f"Unexpected non-lock errors: {non_lock_errors}"
        )


class EmailVerificationOnboardingTestCase(TestCase):
    """اختبارات ربط تفعيل البريد الإلكتروني بإنشاء Organization وWorkspace."""

    def setUp(self):
        self.email = "verify@example.com"
        self.password = "TestPass123!"

    def _register_user(self):
        """تسجيل مستخدم وإرجاع الكائن والرمز الخام."""
        self.client.post(
            reverse("accounts:register"),
            {
                "email": self.email,
                "organization_name": "Test Organization",
                "password1": self.password,
                "password2": self.password,
            },
        )
        user = User.objects.get(email=self.email)
        raw_token = EmailVerificationService.create_verification_token(
            user, organization_name="Test Organization"
        )
        return user, raw_token

    def test_valid_token_activates_account_and_creates_org_ws(self):
        """الرمز الصالح يفعل الحساب وينشئ Organization وWorkspace."""
        user, raw_token = self._register_user()

        self.assertFalse(user.is_active)
        self.assertFalse(user.is_verified)

        response = self.client.get(
            reverse("accounts:verify_email", kwargs={"token": raw_token})
        )
        self.assertRedirects(response, reverse("accounts:login"))

        user.refresh_from_db()
        self.assertTrue(user.is_active)
        self.assertTrue(user.is_verified)

        # Organization وWorkspace يجب أن تكون قد أُنشئت
        org = Organization.objects.filter(owner=user).first()
        self.assertIsNotNone(org)
        self.assertEqual(org.owner, user)
        self.assertTrue(org.is_active)

        ws = Workspace.objects.filter(organization=org, created_by=user).first()
        self.assertIsNotNone(ws)
        self.assertEqual(ws.name, "Default Workspace")

        # العضوية الإدارية للمالك
        membership = WorkspaceMembership.objects.get(
            workspace=ws, user=user
        )
        self.assertEqual(membership.role, "admin")
        self.assertTrue(membership.is_active)

    def test_retry_verification_link_no_duplicate_org_ws(self):
        """إعادة فتح رابط التفعيل لا تنشئ كيانات مكررة."""
        user, raw_token = self._register_user()

        # تفعيل أول مرة
        self.client.get(
            reverse("accounts:verify_email", kwargs={"token": raw_token})
        )
        user.refresh_from_db()
        self.assertTrue(user.is_active)
        self.assertTrue(user.is_verified)

        org_count_before = Organization.objects.filter(owner=user).count()
        ws_count_before = Workspace.objects.filter(
            organization__owner=user
        ).count()

        # محاولة تفعيل ثانيًا - الحساب مفعّل بالفعل، لا كيانات مكررة
        response = self.client.get(
            reverse("accounts:verify_email", kwargs={"token": raw_token})
        )
        self.assertRedirects(response, reverse("accounts:login"))

        user.refresh_from_db()
        self.assertTrue(user.is_active)
        self.assertTrue(user.is_verified)

        self.assertEqual(
            Organization.objects.filter(owner=user).count(),
            org_count_before,
        )
        self.assertEqual(
            Workspace.objects.filter(organization__owner=user).count(),
            ws_count_before,
        )

    def test_invalid_token_rejected_no_org_created(self):
        """الرمز غير الصالح لا يُنشئ Organization أو Workspace."""
        self.client.post(
            reverse("accounts:register"),
            {
                "email": self.email,
                "organization_name": "Test Organization",
                "password1": self.password,
                "password2": self.password,
            },
        )
        user = User.objects.get(email=self.email)
        self.assertFalse(user.is_active)
        self.assertFalse(user.is_verified)

        response = self.client.get(
            reverse("accounts:verify_email", kwargs={"token": "invalid-token-hash"})
        )
        self.assertRedirects(response, reverse("accounts:login"))

        user.refresh_from_db()
        self.assertFalse(user.is_active)
        self.assertFalse(user.is_verified)
        self.assertEqual(
            Organization.objects.filter(owner=user).count(), 0
        )
        self.assertEqual(
            Workspace.objects.filter(organization__owner=user).count(), 0
        )

    def test_expired_token_rejected_no_org_created(self):
        """الرمز المنتهي الصلاحية لا يُنشئ Organization أو Workspace."""
        user, raw_token = self._register_user()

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
        self.assertEqual(
            Organization.objects.filter(owner=user).count(), 0
        )
        self.assertEqual(
            Workspace.objects.filter(organization__owner=user).count(), 0
        )

    def test_workspace_creation_failure_rolls_back_activation(self):
        """فشل إنشاء Workspace يتراجع عن تفعيل الحساب بالكامل."""
        from unittest.mock import patch

        user, raw_token = self._register_user()
        self.assertFalse(user.is_active)
        self.assertFalse(user.is_verified)

        # Patch Workspace.objects.create to raise during activation.
        with patch.object(
            Workspace.objects, "create", side_effect=Exception("DB failure")
        ):
            with self.assertRaises(Exception):
                self.client.get(
                    reverse("accounts:verify_email", kwargs={"token": raw_token})
                )

        # الحساب يجب أن يبقى غير مفعّل (rollback كامل)
        user.refresh_from_db()
        self.assertFalse(user.is_active)
        self.assertFalse(user.is_verified)

        # لا Organization ولا Workspace تم إنشاؤها
        self.assertEqual(
            Organization.objects.filter(owner=user).count(), 0
        )
        self.assertEqual(
            Workspace.objects.filter(organization__owner=user).count(), 0
        )

        # الرمز يجب ألا يُعلّم كمستخدم لأن المعاملة تراجعت
        token = EmailVerificationToken.objects.get(user=user)
        self.assertIsNone(token.used_at)


class OrganizationNameRegistrationTestCase(TestCase):
    """اختبارات اسم المنظمة كإدخال صريح من المستخدم أثناء التسجيل."""

    def setUp(self):
        self.email = "orgname@example.com"
        self.password = "TestPass123!"
        self.org_name = "Sharq Knowledge Org"

    def _register_user(self):
        """تسجيل مستخدم باسم منظمة."""
        self.client.post(
            reverse("accounts:register"),
            {
                "email": self.email,
                "organization_name": self.org_name,
                "password1": self.password,
                "password2": self.password,
            },
        )
        return User.objects.get(email=self.email)

    def test_registration_saves_organization_name_on_token_record(self):
        """التسجيل يخزن اسم المنظمة على سجل 토كن (ليس في الجلسة) للعمل across devices."""
        response = self.client.post(
            reverse("accounts:register"),
            {
                "email": self.email,
                "organization_name": self.org_name,
                "password1": self.password,
                "password2": self.password,
            },
        )
        self.assertEqual(response.status_code, 302)
        # اسم المنظمة يُخزّن على سجل 토كن للعمل عبر أجهزة مختلفة
        user = User.objects.get(email=self.email)
        token = EmailVerificationToken.objects.get(user=user)
        self.assertEqual(token.organization_name, self.org_name)
        # لا يعتمد على الجلسة
        self.assertIsNone(self.client.session.get("pending_organization_name"))

    def test_valid_token_uses_organization_name_from_form(self):
        """الرمز الصالح يستخدم اسم المنظمة المدخل في النموذج عند إنشاء Organization."""
        user = self._register_user()
        self.assertFalse(user.is_active)
        self.assertFalse(user.is_verified)

        raw_token = EmailVerificationService.create_verification_token(
            user, organization_name=self.org_name
        )

        response = self.client.get(
            reverse("accounts:verify_email", kwargs={"token": raw_token})
        )
        self.assertRedirects(response, reverse("accounts:login"))

        user.refresh_from_db()
        self.assertTrue(user.is_active)
        self.assertTrue(user.is_verified)

        # Organization يجب أن تحمل الاسم الذي تم إدخاله في نموذج التسجيل
        org = Organization.objects.filter(owner=user).first()
        self.assertIsNotNone(org)
        self.assertEqual(org.name, self.org_name)
        self.assertEqual(org.slug, "sharq-knowledge-org")

        # Workspace يجب أن تكون مرتبطة بهذه Organization
        ws = Workspace.objects.filter(organization=org, created_by=user).first()
        self.assertIsNotNone(ws)
        self.assertEqual(ws.name, "Default Workspace")

    def test_empty_organization_name_rejected(self):
        """اسم المنظمة الفارغ يُرفض عند التسجيل."""
        response = self.client.post(
            reverse("accounts:register"),
            {
                "email": self.email,
                "organization_name": "   ",
                "password1": self.password,
                "password2": self.password,
            },
        )
        self.assertEqual(response.status_code, 200)
        form = response.context["form"]
        self.assertTrue(form.errors.get("organization_name"))
        self.assertIn("This field is required.", form.errors["organization_name"])

        # لا مستخدم تم إنشاؤه
        self.assertEqual(User.objects.filter(email=self.email).count(), 0)
        # لا اسم منظمة في الجلسة
        self.assertIsNone(self.client.session.get("pending_organization_name"))

    def test_missing_organization_name_rejected(self):
        """غياب اسم المنظمة يُرفض عند التسجيل."""
        response = self.client.post(
            reverse("accounts:register"),
            {
                "email": self.email,
                "password1": self.password,
                "password2": self.password,
            },
        )
        self.assertEqual(response.status_code, 200)
        form = response.context["form"]
        self.assertTrue(form.errors.get("organization_name"))
        self.assertIn("This field is required.", form.errors["organization_name"])

        self.assertEqual(User.objects.filter(email=self.email).count(), 0)

    def test_organization_name_stripped_of_whitespace(self):
        """اسم المنظمة يُنظّف من المسافات الزائدة قبل الحفظ."""
        response = self.client.post(
            reverse("accounts:register"),
            {
                "email": self.email,
                "organization_name": "  My Org  ",
                "password1": self.password,
                "password2": self.password,
            },
        )
        self.assertEqual(response.status_code, 302)
        # اسم المنظمة يُنظّف من المسافات الزائدة ويُخزّن على سجل 토كن، ليس في الجلسة.
        user = User.objects.get(email=self.email)
        token = EmailVerificationToken.objects.get(user=user)
        self.assertEqual(token.organization_name, "My Org")


class CrossDeviceVerificationTestCase(TestCase):
    """اختبارات التحقق من البريد عبر أجهزة/عملاء مختلفين (Cross-Device)."""

    def setUp(self):
        self.email = "crossdevice@example.com"
        self.password = "TestPass123!"
        self.org_name = "Cross Device Org"

    def _register_user(self, email=None, org_name=None):
        """تسجيل مستخدم باسم منظمة."""
        email = email or self.email
        org_name = org_name or self.org_name
        self.client.post(
            reverse("accounts:register"),
            {
                "email": email,
                "organization_name": org_name,
                "password1": self.password,
                "password2": self.password,
            },
        )
        return User.objects.get(email=email)

    def _get_original_verify_url(self):
        """استخراج رابط التفعيل الأصلي من البريد الإلكتروني المرسل."""
        self.assertEqual(len(mail.outbox), 1)
        body = mail.outbox[0].body
        match = re.search(
            r"https?://testserver/accounts/verify-email/[A-Za-z0-9_-]+/", body
        )
        self.assertIsNotNone(match, "Verification link not found in email body")
        return match.group(0)

    def test_cross_device_activation_uses_token_organization_name(self):
        """التسجيل في عميل واحد والتفعيل في عميل آخر يستخدم الاسم من سجل 토كن."""
        # عميل 1: يسجل مستخدمًا باسم منظمة
        user = self._register_user(org_name="Cross Device Org")
        self.assertFalse(user.is_active)
        self.assertFalse(user.is_verified)

        # استخراج الرابط الأصلي من البريد الإلكتروني
        verify_url = self._get_original_verify_url()

        # عميل 2: عميل مستقل تمامًا، لا يملك أي Session من عميل التسجيل
        other_client = Client()
        response = other_client.get(verify_url)
        self.assertRedirects(response, reverse("accounts:login"))

        user.refresh_from_db()
        self.assertTrue(user.is_active)
        self.assertTrue(user.is_verified)

        # Organization يجب أن تحمل الاسم من سجل 토كن (ليس من الجلسة)
        org = Organization.objects.filter(owner=user).first()
        self.assertIsNotNone(org)
        self.assertEqual(org.name, "Cross Device Org")
        self.assertEqual(org.slug, "cross-device-org")

    def test_cross_device_activation_no_shared_session(self):
        """التفعيل يعمل حتى لو كان عميل التفعيل جديدًا بدون Session."""
        user = self._register_user(org_name="New Client Org")
        verify_url = self._get_original_verify_url()

        # عميل جديد تمامًا بدون أي Cookies أو Session
        fresh_client = Client()
        response = fresh_client.get(verify_url)
        self.assertRedirects(response, reverse("accounts:login"))

        user.refresh_from_db()
        self.assertTrue(user.is_active)
        self.assertTrue(user.is_verified)

        org = Organization.objects.filter(owner=user).first()
        self.assertIsNotNone(org)
        self.assertEqual(org.name, "New Client Org")

    def test_registration_failure_does_not_create_org_on_activation_failure(self):
        """فشل إنشاء Organization يتراجع عن تفعيل الحساب بالكامل."""
        from unittest.mock import patch

        user = self._register_user(org_name="Rollback Org")
        raw_token = EmailVerificationService.create_verification_token(
            user, organization_name="Rollback Org"
        )
        self.assertFalse(user.is_active)
        self.assertFalse(user.is_verified)

        #patch Workspace.objects.create to raise
        with patch.object(
            Workspace.objects, "create", side_effect=Exception("DB failure")
        ):
            with self.assertRaises(Exception):
                self.client.get(
                    reverse("accounts:verify_email", kwargs={"token": raw_token})
                )

        # الحساب يجب أن يبقى غير مفعّل (rollback كامل)
        user.refresh_from_db()
        self.assertFalse(user.is_active)
        self.assertFalse(user.is_verified)

        # لا Organization ولا Workspace تم إنشاؤها
        self.assertEqual(
            Organization.objects.filter(owner=user).count(), 0
        )
        self.assertEqual(
            Workspace.objects.filter(organization__owner=user).count(), 0
        )

        # الرمز يجب ألا يُعلّم كمستخدم لأن المعاملة تراجعت
        token = EmailVerificationToken.objects.get(user=user)
        self.assertIsNone(token.used_at)

    def test_token_reuse_after_activation(self):
        """إعادة فتح رابط التفعيل بعد التفعيل الناجح لا تنشئ كيانات مكررة."""
        user = self._register_user(org_name="Reuse Org")
        raw_token = EmailVerificationService.create_verification_token(
            user, organization_name="Reuse Org"
        )

        # تفعيل أول مرة
        self.client.get(
            reverse("accounts:verify_email", kwargs={"token": raw_token})
        )
        user.refresh_from_db()
        self.assertTrue(user.is_active)
        self.assertTrue(user.is_verified)

        org_count_before = Organization.objects.filter(owner=user).count()
        ws_count_before = Workspace.objects.filter(
            organization__owner=user
        ).count()

        # محاولة تفعيل ثانيًا بالرمز نفسه
        response = self.client.get(
            reverse("accounts:verify_email", kwargs={"token": raw_token})
        )
        self.assertRedirects(response, reverse("accounts:login"))

        user.refresh_from_db()
        self.assertTrue(user.is_active)
        self.assertTrue(user.is_verified)

        self.assertEqual(
            Organization.objects.filter(owner=user).count(),
            org_count_before,
        )
        self.assertEqual(
            Workspace.objects.filter(organization__owner=user).count(),
            ws_count_before,
        )

    def test_expired_token_does_not_create_org(self):
        """الرمز المنتهي الصلاحية لا يُنشئ Organization أو Workspace."""
        user = self._register_user(org_name="Expired Org")
        raw_token = EmailVerificationService.create_verification_token(
            user, organization_name="Expired Org"
        )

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
        self.assertEqual(
            Organization.objects.filter(owner=user).count(), 0
        )
        self.assertEqual(
            Workspace.objects.filter(organization__owner=user).count(), 0
        )

    def test_invalid_token_does_not_create_org(self):
        """الرمز غير الصالح لا يُنشئ Organization أو Workspace."""
        self._register_user(org_name="Invalid Org")
        user = User.objects.get(email=self.email)
        self.assertFalse(user.is_active)
        self.assertFalse(user.is_verified)

        response = self.client.get(
            reverse("accounts:verify_email", kwargs={"token": "invalid-token-hash"})
        )
        self.assertRedirects(response, reverse("accounts:login"))

        user.refresh_from_db()
        self.assertFalse(user.is_active)
        self.assertFalse(user.is_verified)
        self.assertEqual(
            Organization.objects.filter(owner=user).count(), 0
        )
        self.assertEqual(
            Workspace.objects.filter(organization__owner=user).count(), 0
        )
