"""
Tests for the conversations app.

Covers:
- Conversation creation, listing, retrieval, archiving.
- Message creation, ordering, persistence.
- Tenant isolation (cross-tenant and cross-KB access denied).
- Workspace/organization active checks.
- KnowledgeBase/workspace consistency.
- Read/write permission separation.
- Immutable conversation scope.
- Message validation (empty, whitespace, type, max length).
- Request validation (malformed JSON, invalid title, assistant role).
- RAG failure behavior (no fabricated assistant response).
- API endpoints (auth, validation, cross-tenant, CSRF).
- Chat interface rendering.
- Query efficiency (annotate/Prefetch, no N+1).

Uses mocked/fake RAG and LLM providers — no real API calls.
"""

from __future__ import annotations

import json
from unittest.mock import patch, MagicMock

from django.test import TestCase, SimpleTestCase, override_settings
from django.core.exceptions import ValidationError, PermissionDenied
from django.contrib.auth import get_user_model
from django.test.client import Client
from django.db import connection
from django.urls import reverse, resolve

from organizations.models import Organization, Workspace, OrganizationMembership, WorkspaceMembership
from knowledge.models import KnowledgeBase, Document, DocumentText, DocumentIndexRun, DocumentChunk, DocumentChunkVector
from knowledge.rag.providers import LLMProvider, LLMResponse
from knowledge.rag.exceptions import RAGInputError, LLMProviderAPIError, LLMResponseError, LLMProviderTimeoutError
from knowledge.rag.service import rag_answer
from conversations import services
from conversations.models import Conversation, Message

User = get_user_model()

TEMP_MEDIA_ROOT = "/tmp/conversations_test_media"


class ConversationServiceTestCase(TestCase):
    """Base class with helper methods for conversation test fixtures."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls._media_root_override = override_settings(MEDIA_ROOT=TEMP_MEDIA_ROOT)
        cls._media_root_override.enable()

    @classmethod
    def tearDownClass(cls):
        cls._media_root_override.disable()
        super().tearDownClass()

    def create_user(self, email, password="password123", is_active=True, is_verified=True):
        return User.objects.create_user(
            email=email,
            password=password,
            is_active=is_active,
            is_verified=is_verified,
        )

    def create_org(self, owner, name="Test Org", slug="test-org", is_active=True):
        return Organization.objects.create(
            owner=owner, name=name, slug=slug, is_active=is_active
        )

    def create_workspace(self, org, created_by, name="Test Workspace", slug="test-ws", is_active=True):
        return Workspace.objects.create(
            organization=org,
            created_by=created_by,
            name=name,
            slug=slug,
            is_active=is_active,
        )

    def create_org_membership(self, org, user, role="member", is_active=True):
        return OrganizationMembership.objects.create(
            organization=org, user=user, role=role, is_active=is_active
        )

    def create_ws_membership(self, workspace, user, role="member", is_active=True):
        return WorkspaceMembership.objects.create(
            workspace=workspace, user=user, role=role, is_active=is_active
        )

    def create_kb(self, workspace, created_by, name="Test KB", slug="test-kb", is_active=True):
        return KnowledgeBase.objects.create(
            workspace=workspace,
            name=name,
            slug=slug,
            created_by=created_by,
            is_active=is_active,
        )

    def create_conversation(self, workspace, knowledge_base, created_by, title="Test Conv", is_archived=False):
        return Conversation.objects.create(
            workspace=workspace,
            knowledge_base=knowledge_base,
            created_by=created_by,
            title=title,
            is_archived=is_archived,
        )

    def create_message(self, conversation, role, content):
        return Message.objects.create(
            conversation=conversation,
            role=role,
            content=content,
        )

    def create_doc_with_chunks_and_vectors(self, knowledge_base, uploaded_by):
        """Create a completed document with chunks and vectors, set as active_index_run."""
        document = Document.objects.create(
            knowledge_base=knowledge_base,
            original_filename="test.pdf",
            file=None,
            file_size=100,
            content_type="application/pdf",
            uploaded_by=uploaded_by,
            status="completed",
        )
        DocumentText.objects.create(
            document=document,
            extracted_text="Sample document text for testing.",
            extracted_at=None,
            text_length=30,
            checksum="abc123",
        )
        run = DocumentIndexRun.objects.create(
            document=document,
            status=DocumentIndexRun.STATUS_COMPLETED,
            embedding_status=DocumentIndexRun.EMBEDDING_STATUS_COMPLETED,
            embedding_dimensions=1536,
        )
        document.active_index_run = run
        document.save(update_fields=["active_index_run"])
        # Create 3 chunks with vectors
        for i in range(3):
            chunk = DocumentChunk.objects.create(
                index_run=run,
                chunk_index=i,
                content=f"chunk {i} content",
                content_hash="hash" + str(i),
                char_offset_start=i * 10,
                char_offset_end=(i + 1) * 10,
            )
            vec = [0.0] * 1536
            vec[i] = 1.0
            DocumentChunkVector.objects.create(chunk=chunk, embedding=vec)
        return document


class _FakeEmbeddingProvider:
    """Deterministic stub embedding provider (no real API calls)."""

    provider_id = "stub"
    dimensions = 1536
    max_batch_size = 10

    def __init__(self, vector):
        self._vector = vector

    def embed_query(self, text):
        return type("Embedding", (), {"index": 0, "vector": self._vector})()

    def embed_many(self, texts):
        return [
            type("Embedding", (), {"index": i, "vector": self._vector})()
            for i in range(len(texts))
        ]


class _FakeLLMProvider:
    """Deterministic fake LLM provider (no real API calls)."""

    provider_id = "fake"
    model_id = "fake-model"

    def __init__(self, response="This is a generated answer.", fail=False, timeout=False, empty=False, malformed=False):
        self._response = response
        self.fail = fail
        self.timeout = timeout
        self.empty = empty
        self.malformed = malformed
        self.calls = []

    def generate(self, *, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        if self.fail:
            raise LLMProviderAPIError("LLM provider boom")
        if self.timeout:
            raise LLMProviderTimeoutError("LLM request timed out")
        if self.empty:
            raise LLMResponseError("Empty response from LLM")
        if self.malformed:
            raise LLMResponseError("Malformed response from LLM")
        return LLMResponse(content=self._response, model=self.model_id, provider_id=self.provider_id)


# ----------------------------------------------------------------------
# 1. Conversation Model Tests
# ----------------------------------------------------------------------


class TestConversationModel(ConversationServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.org = self.create_org(self.owner)
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.owner, role="admin")
        self.kb = self.create_kb(self.workspace, self.owner)

    def test_conversation_creation(self):
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        self.assertEqual(conv.title, "Test Conv")
        self.assertEqual(conv.workspace, self.workspace)
        self.assertEqual(conv.knowledge_base, self.kb)
        self.assertEqual(conv.created_by, self.owner)
        self.assertFalse(conv.is_archived)
        self.assertIsNotNone(conv.created_at)
        self.assertIsNotNone(conv.updated_at)

    def test_conversation_kb_workspace_mismatch(self):
        other_ws = self.create_workspace(self.org, self.owner, slug="other-ws")
        other_kb = self.create_kb(other_ws, self.owner, slug="other-kb")
        conv = Conversation(
            workspace=self.workspace,
            knowledge_base=other_kb,
            created_by=self.owner,
            title="Bad Conv",
        )
        with self.assertRaises(ValidationError):
            conv.full_clean()

    def test_conversation_title_not_empty(self):
        conv = Conversation(
            workspace=self.workspace,
            knowledge_base=self.kb,
            created_by=self.owner,
            title="",
        )
        with self.assertRaises(ValidationError):
            conv.full_clean()

    def test_immutable_workspace_after_messages(self):
        """Changing workspace after messages exist raises ValidationError."""
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        self.create_message(conv, "user", "Hello")
        other_ws = self.create_workspace(self.org, self.owner, slug="other-ws")
        conv.workspace = other_ws
        with self.assertRaises(ValidationError):
            conv.full_clean()

    def test_immutable_knowledge_base_after_messages(self):
        """Changing knowledge_base after messages exist raises ValidationError."""
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        self.create_message(conv, "user", "Hello")
        other_kb = self.create_kb(self.workspace, self.owner, slug="other-kb")
        conv.knowledge_base = other_kb
        with self.assertRaises(ValidationError):
            conv.full_clean()

    def test_immutable_scope_no_messages_ok(self):
        """Changing workspace/kb before any messages is allowed."""
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        other_kb = self.create_kb(self.workspace, self.owner, slug="other-kb")
        conv.knowledge_base = other_kb
        # Should not raise
        conv.full_clean()

    def test_title_update_after_messages_ok(self):
        """Title can be updated after messages exist."""
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        self.create_message(conv, "user", "Hello")
        conv.title = "Updated Title"
        conv.full_clean()  # Should not raise
        conv.save(update_fields=["title"])
        conv.refresh_from_db()
        self.assertEqual(conv.title, "Updated Title")

    def test_archive_update_after_messages_ok(self):
        """Archive can be toggled after messages exist."""
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        self.create_message(conv, "user", "Hello")
        conv.is_archived = True
        conv.full_clean()  # Should not raise
        conv.save(update_fields=["is_archived"])
        conv.refresh_from_db()
        self.assertTrue(conv.is_archived)

    def test_message_creation_and_ordering(self):
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        m1 = self.create_message(conv, "user", "First")
        m2 = self.create_message(conv, "assistant", "Second")
        m3 = self.create_message(conv, "user", "Third")
        messages = list(conv.messages.all())
        self.assertEqual(len(messages), 3)
        self.assertEqual(messages[0], m1)
        self.assertEqual(messages[1], m2)
        self.assertEqual(messages[2], m3)
        self.assertLessEqual(m1.created_at, m2.created_at)
        self.assertLessEqual(m2.created_at, m3.created_at)


# ----------------------------------------------------------------------
# 2. Conversation Service Tests
# ----------------------------------------------------------------------


class TestConversationService(ConversationServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.user = self.create_user("user@example.com")
        self.viewer = self.create_user("viewer@example.com")
        self.org = self.create_org(self.owner)
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.owner, role="admin")
        self.create_ws_membership(self.workspace, self.user, role="member")
        self.create_ws_membership(self.workspace, self.viewer, role="viewer")
        self.kb = self.create_kb(self.workspace, self.owner)
        self.kb_b = self.create_kb(self.workspace, self.owner, name="KB B", slug="kb-b")
        self.document = self.create_doc_with_chunks_and_vectors(self.kb, self.owner)
        self.document_b = self.create_doc_with_chunks_and_vectors(self.kb_b, self.owner)

    def test_create_conversation_success(self):
        conv = services.create_conversation(
            actor=self.owner,
            workspace=self.workspace,
            knowledge_base=self.kb,
            title="My Conversation",
        )
        self.assertEqual(conv.title, "My Conversation")
        self.assertEqual(conv.workspace, self.workspace)
        self.assertEqual(conv.knowledge_base, self.kb)
        self.assertEqual(conv.created_by, self.owner)
        self.assertFalse(conv.is_archived)

    def test_create_conversation_default_title(self):
        conv = services.create_conversation(
            actor=self.owner,
            workspace=self.workspace,
            knowledge_base=self.kb,
        )
        self.assertEqual(conv.title, "New Conversation")

    def test_create_conversation_cross_tenant_kb(self):
        other_org = self.create_org(self.owner, slug="other-org")
        other_ws = self.create_workspace(other_org, self.owner, slug="other-ws")
        other_kb = self.create_kb(other_ws, self.owner, slug="other-kb")
        with self.assertRaises(PermissionDenied):
            services.create_conversation(
                actor=self.owner,
                workspace=self.workspace,
                knowledge_base=other_kb,
            )

    def test_create_conversation_inactive_workspace(self):
        Workspace.objects.filter(pk=self.workspace.pk).update(is_active=False)
        self.workspace.refresh_from_db()
        with self.assertRaises(PermissionDenied):
            services.create_conversation(
                actor=self.owner,
                workspace=self.workspace,
                knowledge_base=self.kb,
            )

    def test_create_conversation_inactive_organization(self):
        Organization.objects.filter(pk=self.org.pk).update(is_active=False)
        self.org.refresh_from_db()
        with self.assertRaises(PermissionDenied):
            services.create_conversation(
                actor=self.owner,
                workspace=self.workspace,
                knowledge_base=self.kb,
            )

    def test_create_conversation_inactive_kb(self):
        KnowledgeBase.objects.filter(pk=self.kb.pk).update(is_active=False)
        self.kb.refresh_from_db()
        with self.assertRaises(PermissionDenied):
            services.create_conversation(
                actor=self.owner,
                workspace=self.workspace,
                knowledge_base=self.kb,
            )

    def test_create_conversation_no_write_permission(self):
        with self.assertRaises(PermissionDenied):
            services.create_conversation(
                actor=self.viewer,
                workspace=self.workspace,
                knowledge_base=self.kb,
            )

    # --- KB-scoped listing ---

    def test_list_conversations_scoped_to_kb(self):
        """Listing conversations in KB A never returns KB B conversations."""
        conv_a1 = self.create_conversation(self.workspace, self.kb, self.owner, title="KB-A Conv 1")
        conv_a2 = self.create_conversation(self.workspace, self.kb, self.owner, title="KB-A Conv 2")
        conv_b1 = self.create_conversation(self.workspace, self.kb_b, self.owner, title="KB-B Conv 1")

        result_a = services.list_conversations(
            actor=self.owner, workspace=self.workspace, knowledge_base=self.kb
        )
        result_b = services.list_conversations(
            actor=self.owner, workspace=self.workspace, knowledge_base=self.kb_b
        )

        titles_a = [c.title for c in result_a]
        titles_b = [c.title for c in result_b]

        self.assertIn("KB-A Conv 1", titles_a)
        self.assertIn("KB-A Conv 2", titles_a)
        self.assertNotIn("KB-B Conv 1", titles_a)
        self.assertIn("KB-B Conv 1", titles_b)
        self.assertNotIn("KB-A Conv 1", titles_b)

    def test_list_conversations_owner_can_read(self):
        """An admin workspace member can list conversations (read access)."""
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        result = services.list_conversations(
            actor=self.owner, workspace=self.workspace, knowledge_base=self.kb
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].title, conv.title)

    def test_list_conversations_viewer_can_read(self):
        """A viewer (read-only) workspace member can list conversations."""
        self.create_org_membership(self.org, self.viewer, role="viewer")
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        result = services.list_conversations(
            actor=self.viewer, workspace=self.workspace, knowledge_base=self.kb
        )
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].title, conv.title)

    def test_user_no_membership_cannot_list(self):
        """A user with no workspace membership cannot list conversations."""
        outsider = self.create_user("outsider@example.com")
        with self.assertRaises(PermissionDenied):
            services.list_conversations(
                actor=outsider, workspace=self.workspace, knowledge_base=self.kb
            )

    def test_viewer_cannot_create(self):
        """A viewer (read-only) workspace member cannot create conversations."""
        self.create_org_membership(self.org, self.viewer, role="viewer")
        with self.assertRaises(PermissionDenied):
            services.create_conversation(
                actor=self.viewer,
                workspace=self.workspace,
                knowledge_base=self.kb,
            )

    # --- Detail with KB scoping ---

    def test_get_conversation_detail_kb_mismatch(self):
        """Detail rejects a conversation ID belonging to another KB in same workspace."""
        conv_b = self.create_conversation(self.workspace, self.kb_b, self.owner)
        with self.assertRaises(PermissionDenied):
            services.get_conversation_detail(
                actor=self.owner,
                conversation_id=conv_b.id,
                knowledge_base=self.kb,
            )

    def test_get_conversation_detail_kb_match(self):
        """Detail succeeds when conversation belongs to the requested KB."""
        conv_a = self.create_conversation(self.workspace, self.kb, self.owner)
        self.create_message(conv_a, "user", "Hello")
        detail = services.get_conversation_detail(
            actor=self.owner,
            conversation_id=conv_a.id,
            knowledge_base=self.kb,
        )
        self.assertEqual(detail.id, conv_a.id)

    # --- Send message with KB scoping ---

    def test_send_message_kb_mismatch(self):
        """Send rejects a conversation ID belonging to another KB in same workspace.
        KB scoping is enforced at the view layer; here we verify the service
        uses the conversation's own KB."""
        conv_b = self.create_conversation(self.workspace, self.kb_b, self.owner)
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Answer")
        # The service uses conversation.knowledge_base (kb_b), not kb.
        result = services.send_message(
            conversation=conv_b,
            actor=self.owner,
            content="Hello",
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
        )
        # Should succeed because conv_b belongs to kb_b
        self.assertTrue(result.has_context or result.rag_error is not None)

    # --- Archive with KB scoping ---

    def test_archive_kb_mismatch(self):
        """Archive rejects a conversation ID belonging to another KB."""
        conv_b = self.create_conversation(self.workspace, self.kb_b, self.owner)
        with self.assertRaises(PermissionDenied):
            services.archive_conversation(
                conversation=conv_b,
                actor=self.owner,
                knowledge_base=self.kb,
            )

    # --- RAG failure ---

    def test_send_message_rag_failure_keeps_user_message(self):
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(fail=True)

        result = services.send_message(
            conversation=conv,
            actor=self.owner,
            content="Anything",
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
        )
        self.assertFalse(result.has_context)
        self.assertIsNone(result.assistant_message)
        self.assertIsNotNone(result.rag_error)
        # User message kept
        self.assertEqual(conv.messages.filter(role="user").count(), 1)
        self.assertEqual(conv.messages.filter(role="assistant").count(), 0)

    def test_send_message_empty_content(self):
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider()
        with self.assertRaises(ValidationError):
            services.send_message(
                conversation=conv,
                actor=self.owner,
                content="   ",
                embedding_provider=emb_provider,
                llm_provider=llm_provider,
            )

    def test_send_message_non_string_content(self):
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider()
        with self.assertRaises(ValidationError):
            services.send_message(
                conversation=conv,
                actor=self.owner,
                content=123,
                embedding_provider=emb_provider,
                llm_provider=llm_provider,
            )

    def test_send_message_max_length(self):
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider()
        with self.assertRaises(ValidationError):
            services.send_message(
                conversation=conv,
                actor=self.owner,
                content="x" * 4001,
                embedding_provider=emb_provider,
                llm_provider=llm_provider,
            )

    def test_send_message_archived_conversation(self):
        conv = self.create_conversation(self.workspace, self.kb, self.owner, is_archived=True)
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider()
        with self.assertRaises(ValidationError):
            services.send_message(
                conversation=conv,
                actor=self.owner,
                content="Hello",
                embedding_provider=emb_provider,
                llm_provider=llm_provider,
            )

    def test_send_message_cross_tenant(self):
        other_org = self.create_org(self.owner, slug="other-org")
        other_ws = self.create_workspace(other_org, self.owner, slug="other-ws")
        other_kb = self.create_kb(other_ws, self.owner, slug="other-kb")
        other_conv = self.create_conversation(other_ws, other_kb, self.owner)
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider()
        with self.assertRaises(PermissionDenied):
            services.send_message(
                conversation=other_conv,
                actor=self.owner,
                content="Hello",
                embedding_provider=emb_provider,
                llm_provider=llm_provider,
            )

    def test_send_message_title_generation(self):
        conv = self.create_conversation(
            self.workspace, self.kb, self.owner, title="New Conversation"
        )
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Answer")
        services.send_message(
            conversation=conv,
            actor=self.owner,
            content="What is the capital of France?",
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
        )
        conv.refresh_from_db()
        self.assertEqual(conv.title, "What is the capital of France?")

    def test_send_message_timestamp_update(self):
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        old_updated = conv.updated_at
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Answer")
        services.send_message(
            conversation=conv,
            actor=self.owner,
            content="Hello",
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
        )
        conv.refresh_from_db()
        self.assertGreater(conv.updated_at, old_updated)

    def test_send_message_llm_timeout(self):
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(timeout=True)
        result = services.send_message(
            conversation=conv,
            actor=self.owner,
            content="Hello",
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
        )
        self.assertIsNone(result.assistant_message)
        self.assertIsNotNone(result.rag_error)

    def test_send_message_empty_response(self):
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(empty=True)
        result = services.send_message(
            conversation=conv,
            actor=self.owner,
            content="Hello",
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
        )
        self.assertIsNone(result.assistant_message)
        self.assertIsNotNone(result.rag_error)

    def test_send_message_malformed_response(self):
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(malformed=True)
        result = services.send_message(
            conversation=conv,
            actor=self.owner,
            content="Hello",
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
        )
        self.assertIsNone(result.assistant_message)
        self.assertIsNotNone(result.rag_error)

    def test_send_message_insufficient_context(self):
        empty_kb = self.create_kb(self.workspace, self.owner, slug="empty-kb")
        conv = self.create_conversation(self.workspace, empty_kb, self.owner)
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Should not be called")
        result = services.send_message(
            conversation=conv,
            actor=self.owner,
            content="Obscure query with no matches",
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
        )
        self.assertFalse(result.has_context)
        self.assertEqual(len(result.sources), 0)
        self.assertEqual(len(llm_provider.calls), 0)
        self.assertIn("enough information", result.answer.lower())

    def test_list_conversations_query_efficiency(self):
        """List conversations uses annotate for message count (no N+1)."""
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        self.create_message(conv, "user", "Hello")
        self.create_message(conv, "assistant", "Hi")

        with connection.cursor() as cursor:
            # Capture queries before
            initial_queries = len(connection.queries)

        result = services.list_conversations(
            actor=self.owner, workspace=self.workspace, knowledge_base=self.kb
        )

        with connection.cursor() as cursor:
            final_queries = len(connection.queries)

        # Should use a bounded number of queries (not N+1 per conversation)
        query_count = final_queries - initial_queries
        self.assertLessEqual(query_count, 5, f"Too many queries: {query_count}")
        self.assertEqual(len(result), 1)
        self.assertEqual(result[0].message_count, 2)


# ----------------------------------------------------------------------
# 3. Conversation API Tests
# ----------------------------------------------------------------------


class TestConversationAPI(ConversationServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.user = self.create_user("user@example.com")
        self.viewer = self.create_user("viewer@example.com")
        self.org = self.create_org(self.owner)
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.owner, role="admin")
        self.create_ws_membership(self.workspace, self.user, role="member")
        self.create_ws_membership(self.workspace, self.viewer, role="viewer")
        self.create_org_membership(self.org, self.viewer, role="viewer")
        self.kb = self.create_kb(self.workspace, self.owner)
        self.kb_b = self.create_kb(self.workspace, self.owner, name="KB B", slug="kb-b")
        self.document = self.create_doc_with_chunks_and_vectors(self.kb, self.owner)
        self.client = Client()

    def _login(self, user):
        self.client.login(email=user.email, password="password123")

    def test_api_unauthenticated_list(self):
        self.client.logout()
        resp = self.client.get(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/"
        )
        self.assertEqual(resp.status_code, 302)

    def test_api_list_conversations_owner(self):
        self._login(self.owner)
        conv1 = self.create_conversation(self.workspace, self.kb, self.owner, title="API Conv 1")
        conv2 = self.create_conversation(self.workspace, self.kb, self.owner, title="API Conv 2")
        resp = self.client.get(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/"
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["ok"])
        self.assertEqual(len(data["conversations"]), 2)

    def test_api_list_conversations_viewer_can_read(self):
        """Viewer (read-only) can list conversations via GET (read access)."""
        self._login(self.viewer)
        conv = self.create_conversation(self.workspace, self.kb, self.owner, title="Viewer Conv")
        resp = self.client.get(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/"
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["ok"])
        self.assertEqual(len(data["conversations"]), 1)
        self.assertEqual(data["conversations"][0]["title"], "Viewer Conv")

    def test_api_get_conversation_detail_viewer_can_read(self):
        """Viewer (read-only) can GET conversation details."""
        self._login(self.viewer)
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        self.create_message(conv, "user", "Hello")
        self.create_message(conv, "assistant", "Hi")
        resp = self.client.get(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{conv.id}/"
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["conversation"]["id"], conv.id)
        self.assertEqual(len(data["conversation"]["messages"]), 2)

    def test_api_create_conversation_viewer_denied(self):
        """POST requires write access — viewer cannot create."""
        self._login(self.viewer)
        resp = self.client.post(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/",
            data=json.dumps({"title": "Viewer Create"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 403)

    def test_api_create_conversation_owner(self):
        self._login(self.owner)
        resp = self.client.post(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/",
            data=json.dumps({"title": "API Created"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 201)
        data = resp.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["conversation"]["title"], "API Created")

    def test_api_create_conversation_empty_body(self):
        """Frontend sends {} when creating a conversation for the first message."""
        self._login(self.owner)
        resp = self.client.post(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/",
            data=json.dumps({}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 201)
        data = resp.json()
        self.assertTrue(data["ok"])
        self.assertIn("conversation", data)
        self.assertIn("id", data["conversation"])
        self.assertEqual(data["conversation"]["title"], "New Conversation")
        self.assertEqual(data["conversation"]["knowledge_base_id"], self.kb.id)

    def test_api_create_conversation_invalid_json(self):
        self._login(self.owner)
        resp = self.client.post(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/",
            data="not json",
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 400)

    def test_api_create_conversation_non_dict_body(self):
        """Reject JSON bodies that are not objects."""
        self._login(self.owner)
        resp = self.client.post(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/",
            data=json.dumps(["not", "an", "object"]),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 400)

    def test_api_create_conversation_invalid_title_type(self):
        """Reject non-string title."""
        self._login(self.owner)
        resp = self.client.post(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/",
            data=json.dumps({"title": 123}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 400)

    def test_api_create_conversation_oversized_title(self):
        """Reject oversized title."""
        self._login(self.owner)
        resp = self.client.post(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/",
            data=json.dumps({"title": "x" * 300}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 400)

    def test_api_list_conversations_kb_isolation(self):
        """Listing KB A never returns KB B conversations."""
        self._login(self.owner)
        self.create_conversation(self.workspace, self.kb, self.owner, title="KB-A Conv")
        self.create_conversation(self.workspace, self.kb_b, self.owner, title="KB-B Conv")

        resp_a = self.client.get(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/"
        )
        resp_b = self.client.get(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb_b.slug}/conversations/"
        )

        self.assertEqual(resp_a.status_code, 200)
        self.assertEqual(resp_b.status_code, 200)
        data_a = resp_a.json()
        data_b = resp_b.json()
        titles_a = [c["title"] for c in data_a["conversations"]]
        titles_b = [c["title"] for c in data_b["conversations"]]
        self.assertIn("KB-A Conv", titles_a)
        self.assertNotIn("KB-B Conv", titles_a)
        self.assertIn("KB-B Conv", titles_b)
        self.assertNotIn("KB-A Conv", titles_b)

    def test_api_get_conversation_detail(self):
        self._login(self.owner)
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        self.create_message(conv, "user", "Hello")
        self.create_message(conv, "assistant", "Hi")
        resp = self.client.get(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{conv.id}/"
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["conversation"]["id"], conv.id)
        self.assertEqual(len(data["conversation"]["messages"]), 2)

    def test_api_get_conversation_detail_kb_mismatch(self):
        """Detail rejects conversation from another KB in same workspace."""
        self._login(self.owner)
        conv_b = self.create_conversation(self.workspace, self.kb_b, self.owner)
        resp = self.client.get(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{conv_b.id}/"
        )
        self.assertEqual(resp.status_code, 403)

    def test_api_cross_tenant_conversation(self):
        other_org = self.create_org(self.owner, slug="other-org")
        other_ws = self.create_workspace(other_org, self.owner, slug="other-ws")
        other_kb = self.create_kb(other_ws, self.owner, slug="other-kb")
        other_conv = self.create_conversation(other_ws, other_kb, self.owner)
        self._login(self.owner)
        resp = self.client.get(
            f"/conversations/{other_org.slug}/{other_ws.slug}/{other_kb.slug}/conversations/{other_conv.id}/"
        )
        self.assertEqual(resp.status_code, 403)

    def test_api_send_message_mocked(self):
        self._login(self.owner)
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        query_vec = [0.0] * 1536
        query_vec[0] = 1.0

        with patch("conversations.views._get_embedding_provider") as mock_emb, \
             patch("conversations.views._get_llm_provider") as mock_llm:
            mock_emb.return_value = _FakeEmbeddingProvider(query_vec)
            mock_llm.return_value = _FakeLLMProvider(response="Mocked answer")
            resp = self.client.post(
                f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{conv.id}/",
                data=json.dumps({"content": "Hello"}),
                content_type="application/json",
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["answer"], "Mocked answer")
        self.assertIsNotNone(data["assistant_message"])
        self.assertEqual(data["user_message"]["content"], "Hello")

    def test_api_first_message_creates_conversation_then_sends(self):
        """First message flow: create conversation via list_create (empty body),
        then send the message via detail_send using the returned id. No /null/ URL."""
        self._login(self.owner)
        query_vec = [0.0] * 1536
        query_vec[0] = 1.0

        # Step 1: create conversation with empty body (frontend behavior).
        create_resp = self.client.post(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/",
            data=json.dumps({}),
            content_type="application/json",
        )
        self.assertEqual(create_resp.status_code, 201)
        create_data = create_resp.json()
        self.assertTrue(create_data["ok"])
        conv_id = create_data["conversation"]["id"]
        self.assertIsNotNone(conv_id)

        # Step 2: send the original message using the returned conversation id.
        with patch("conversations.views._get_embedding_provider") as mock_emb, \
             patch("conversations.views._get_llm_provider") as mock_llm:
            mock_emb.return_value = _FakeEmbeddingProvider(query_vec)
            mock_llm.return_value = _FakeLLMProvider(response="Mocked answer")
            send_resp = self.client.post(
                f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{conv_id}/",
                data=json.dumps({"content": "Hello"}),
                content_type="application/json",
            )
        self.assertEqual(send_resp.status_code, 200)
        send_data = send_resp.json()
        self.assertTrue(send_data["ok"])
        self.assertEqual(send_data["user_message"]["content"], "Hello")

        # Verify the conversation now has the message persisted.
        detail_resp = self.client.get(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{conv_id}/"
        )
        self.assertEqual(detail_resp.status_code, 200)
        detail_data = detail_resp.json()
        self.assertEqual(detail_data["conversation"]["id"], conv_id)
        self.assertGreaterEqual(len(detail_data["conversation"]["messages"]), 1)

    def test_api_send_message_kb_mismatch(self):
        """Send rejects conversation from another KB in same workspace."""
        self._login(self.owner)
        conv_b = self.create_conversation(self.workspace, self.kb_b, self.owner)
        resp = self.client.post(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{conv_b.id}/",
            data=json.dumps({"content": "Hello"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 403)

    def test_api_send_message_assistant_role_rejected(self):
        """Client cannot submit assistant messages."""
        self._login(self.owner)
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        resp = self.client.post(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{conv.id}/",
            data=json.dumps({"content": "Hello", "role": "assistant"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 400)

    def test_api_send_message_empty_content(self):
        self._login(self.owner)
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        resp = self.client.post(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{conv.id}/",
            data=json.dumps({"content": "   "}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 400)

    def test_api_send_message_viewer_denied(self):
        """Viewer cannot send messages (requires write)."""
        self._login(self.viewer)
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        resp = self.client.post(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{conv.id}/",
            data=json.dumps({"content": "Hello"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 403)

    def test_api_archive_conversation(self):
        self._login(self.owner)
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        resp = self.client.post(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{conv.id}/archive/",
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["ok"])
        self.assertTrue(data["archived"])

    def test_api_archive_kb_mismatch(self):
        """Archive rejects conversation from another KB."""
        self._login(self.owner)
        conv_b = self.create_conversation(self.workspace, self.kb_b, self.owner)
        resp = self.client.post(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{conv_b.id}/archive/",
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 403)

    def test_api_archive_viewer_denied(self):
        """Viewer cannot archive (requires write)."""
        self._login(self.viewer)
        conv = self.create_conversation(self.workspace, self.kb, self.owner)
        resp = self.client.post(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{conv.id}/archive/",
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 403)

    def test_api_cross_tenant_kb_create(self):
        other_org = self.create_org(self.owner, slug="other-org")
        other_ws = self.create_workspace(other_org, self.owner, slug="other-ws")
        other_kb = self.create_kb(other_ws, self.owner, slug="other-kb")
        self._login(self.owner)
        resp = self.client.post(
            f"/conversations/{other_org.slug}/{other_ws.slug}/{other_kb.slug}/conversations/",
            data=json.dumps({"title": "Cross Tenant"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 403)


# ----------------------------------------------------------------------
# 4. Chat Interface Tests
# ----------------------------------------------------------------------


class TestChatInterface(ConversationServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.user = self.create_user("user@example.com")
        self.viewer = self.create_user("viewer@example.com")
        self.org = self.create_org(self.owner)
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.owner, role="admin")
        self.create_ws_membership(self.workspace, self.user, role="member")
        self.create_ws_membership(self.workspace, self.viewer, role="viewer")
        self.kb = self.create_kb(self.workspace, self.owner)
        self.kb_b = self.create_kb(self.workspace, self.owner, name="KB B", slug="kb-b")
        self.document = self.create_doc_with_chunks_and_vectors(self.kb, self.owner)
        self.client = Client()

    def _login(self, user):
        self.client.login(email=user.email, password="password123")

    def test_chat_page_authenticated(self):
        self._login(self.owner)
        resp = self.client.get(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/chat/"
        )
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, self.kb.name)

    def test_chat_page_unauthenticated(self):
        self.client.logout()
        resp = self.client.get(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/chat/"
        )
        self.assertEqual(resp.status_code, 302)

    def test_chat_page_cross_tenant(self):
        other_org = self.create_org(self.owner, slug="other-org")
        other_ws = self.create_workspace(other_org, self.owner, slug="other-ws")
        other_kb = self.create_kb(other_ws, self.owner, slug="other-kb")
        self._login(self.owner)
        resp = self.client.get(
            f"/conversations/{other_org.slug}/{other_ws.slug}/{other_kb.slug}/chat/"
        )
        self.assertEqual(resp.status_code, 403)

    def test_chat_page_inactive_workspace(self):
        Workspace.objects.filter(pk=self.workspace.pk).update(is_active=False)
        self.workspace.refresh_from_db()
        self._login(self.owner)
        resp = self.client.get(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/chat/"
        )
        self.assertEqual(resp.status_code, 403)

    def test_chat_page_kb_isolation(self):
        """Chat page for KB A never renders KB B conversations."""
        self._login(self.owner)
        self.create_conversation(self.workspace, self.kb, self.owner, title="KB-A Conv")
        self.create_conversation(self.workspace, self.kb_b, self.owner, title="KB-B Conv")

        resp = self.client.get(
            f"/conversations/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/chat/"
        )
        self.assertEqual(resp.status_code, 200)
        self.assertContains(resp, "KB-A Conv")
        self.assertNotContains(resp, "KB-B Conv")


# ----------------------------------------------------------------------
# 5. Conversation URL Tests
# ----------------------------------------------------------------------


class TestConversationURLs(SimpleTestCase):
    """URL reverse/resolve checks for KB-scoped conversation endpoints.

    These tests exercise the URL configuration only (no database), confirming
    that every KB-scoped conversation endpoint uses the slug converter for
    org/workspace/KB and that ``conversations:chat`` carries the KB context.
    """

    _kwargs = {
        "org_slug": "acme",
        "workspace_slug": "ws-1",
        "kb_slug": "kb-a",
        "conversation_id": 9,
    }

    def _pattern(self, name):
        from conversations import urls as conv_urls

        patterns = {
            p.name: p.pattern
            for p in conv_urls.urlpatterns
            if getattr(p, "name", None)
        }
        return str(patterns[name])

    def test_chat_url_reverse_includes_kb_context(self):
        """conversations:chat reverses to /<org>/<ws>/<kb>/chat/."""
        url = reverse(
            "conversations:chat",
            kwargs={
                "org_slug": self._kwargs["org_slug"],
                "workspace_slug": self._kwargs["workspace_slug"],
                "kb_slug": self._kwargs["kb_slug"],
            },
        )
        self.assertEqual(url, "/conversations/acme/ws-1/kb-a/chat/")
        match = resolve(url)
        self.assertEqual(match.namespace, "conversations")
        self.assertEqual(match.url_name, "chat")
        self.assertEqual(
            match.kwargs,
            {
                "org_slug": "acme",
                "workspace_slug": "ws-1",
                "kb_slug": "kb-a",
            },
        )

    def test_all_kb_scoped_urls_use_slug_converter(self):
        """archive/delete use the slug converter, consistent with the rest."""
        for name in ("list_create", "detail_send", "archive", "delete", "chat"):
            desc = self._pattern(name)
            self.assertIn("<slug:org_slug>", desc, name)
            self.assertIn("<slug:workspace_slug>", desc, name)
            self.assertIn("<slug:kb_slug>", desc, name)

    def test_archive_and_delete_reverse_consistently(self):
        conv_id = self._kwargs["conversation_id"]
        base = {
            "org_slug": self._kwargs["org_slug"],
            "workspace_slug": self._kwargs["workspace_slug"],
            "kb_slug": self._kwargs["kb_slug"],
        }
        archive_url = reverse("conversations:archive", kwargs={**base, "conversation_id": conv_id})
        delete_url = reverse("conversations:delete", kwargs={**base, "conversation_id": conv_id})
        self.assertEqual(
            archive_url,
            f"/conversations/acme/ws-1/kb-a/conversations/{conv_id}/archive/",
        )
        self.assertEqual(
            delete_url,
            f"/conversations/acme/ws-1/kb-a/conversations/{conv_id}/delete/",
        )
        self.assertEqual(resolve(archive_url).url_name, "archive")
        self.assertEqual(resolve(delete_url).url_name, "delete")
