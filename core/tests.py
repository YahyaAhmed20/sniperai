from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse

User = get_user_model()


class DashboardURLTests(TestCase):
    """Tests for dashboard URL configuration."""

    def test_dashboard_url_reverses(self):
        """core:dashboard resolves to /dashboard/."""
        self.assertEqual(reverse("core:dashboard"), "/dashboard/")


class DashboardAccessTests(TestCase):
    """Tests for dashboard authentication and access control."""

    def test_anonymous_access_redirects_to_login(self):
        """Anonymous users accessing /dashboard/ are redirected to login."""
        response = self.client.get(reverse("core:dashboard"))
        self.assertEqual(response.status_code, 302)
        self.assertIn(reverse("accounts:login"), response.url)

    def test_authenticated_access_renders_dashboard(self):
        """Authenticated users can access the dashboard."""
        user = User.objects.create_user(
            email="dashboard@example.com",
            password="TestPass123!",
            is_active=True,
            is_verified=True,
        )
        self.client.force_login(user)
        response = self.client.get(reverse("core:dashboard"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Dashboard")
        self.assertContains(response, "Welcome back")


class DashboardMetricsTests(TestCase):
    """Tests for dashboard metrics computation and isolation."""

    def setUp(self):
        self.user = User.objects.create_user(
            email="metrics@example.com",
            password="TestPass123!",
            is_active=True,
            is_verified=True,
        )
        self.client.force_login(self.user)

    def test_authenticated_dashboard_shows_unavailable_metrics_without_knowledge_apps(self):
        """When knowledge/conversations/agents apps are unavailable,
        metrics show unavailable states rather than fabricated data."""
        response = self.client.get(reverse("core:dashboard"))
        self.assertEqual(response.status_code, 200)

        # The isolated test settings exclude knowledge/conversations/agents,
        # so those metrics should be unavailable (None).
        self.assertIn("metrics", response.context)
        metrics = response.context["metrics"]
        self.assertEqual(metrics["workspaces_count"], 0)
        self.assertIsNone(metrics["knowledge_bases_count"])
        self.assertIsNone(metrics["documents_count"])
        self.assertIsNone(metrics["conversations_count"])
        self.assertIsNone(metrics["agents_count"])
        self.assertIsNone(metrics["pending_approvals_count"])

    def test_navigation_links_are_none_without_workspaces(self):
        """When the user has no accessible workspaces, navigation URLs are None."""
        response = self.client.get(reverse("core:dashboard"))
        self.assertEqual(response.status_code, 200)
        nav = response.context["nav"]
        self.assertIsNone(nav["knowledge_base_url"])
        self.assertIsNone(nav["documents_url"])
        self.assertIsNone(nav["conversations_url"])
        self.assertIsNone(nav["agents_url"])

    def test_dashboard_shows_recent_activity_empty_state(self):
        """Dashboard shows empty state when no recent activity exists."""
        response = self.client.get(reverse("core:dashboard"))
        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No recent activity.")
        self.assertContains(response, "Activity will appear here as you use the platform.")


class DashboardOrganizationIsolationTests(TestCase):
    """Tests that dashboard respects organization/workspace boundaries."""

    def test_user_without_workspaces_sees_zero_workspaces(self):
        """A user with no workspace memberships sees 0 workspaces."""
        user = User.objects.create_user(
            email="isolation@example.com",
            password="TestPass123!",
            is_active=True,
            is_verified=True,
        )
        self.client.force_login(user)
        response = self.client.get(reverse("core:dashboard"))
        self.assertEqual(response.status_code, 200)
        metrics = response.context["metrics"]
        self.assertEqual(metrics["workspaces_count"], 0)
        self.assertIsNone(response.context["first_workspace"])
        self.assertIsNone(response.context["first_kb"])


class DashboardArabicTranslationTests(TestCase):
    """Tests that Arabic translations render correctly on the dashboard."""

    def setUp(self):
        self.user = User.objects.create_user(
            email="arabic@example.com",
            password="TestPass123!",
            is_active=True,
            is_verified=True,
        )
        self.client.force_login(self.user)

    def test_arabic_welcome_message_renders(self):
        """Arabic 'Welcome back' translation renders when Arabic is active via cookie."""
        from django.utils import translation
        # Set language via cookie, as LocaleMiddleware reads it from the request
        self.client.cookies["django_language"] = "ar"
        translation.activate("ar")
        response = self.client.get(reverse("core:dashboard"))
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.wsgi_request.LANGUAGE_CODE, "ar")
        content = response.content.decode("utf-8")
        self.assertIn("أهلاً بعودتك", content)
        self.assertNotIn("Welcome back", content)

    def test_english_welcome_message_renders(self):
        """English 'Welcome back' renders when English is active."""
        from django.utils import translation
        self.client.cookies["django_language"] = "en"
        translation.activate("en")
        response = self.client.get(reverse("core:dashboard"))
        self.assertEqual(response.status_code, 200)
        content = response.content.decode("utf-8")
        self.assertIn("Welcome back", content)
        self.assertNotIn("أهلاً بعودتك", content)
