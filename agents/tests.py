"""
Tests for the agents app.

Covers:
- AgentExecution, ToolCallRecord, AgentApproval models.
- Tool registry and read-only built-in tools.
- Agent execution loop (run_agent) with fake LLM/embedding providers.
- Approval lifecycle (create, decide, expire, unauthorized).
- API endpoints (agent_run, approval_decide, agent_tools).
- Tenant isolation and permission enforcement.

Uses fake/mock providers — no real API calls.
"""

from __future__ import annotations

import json
import os
from unittest.mock import patch, MagicMock

from django.test import TestCase, override_settings
from django.core.exceptions import PermissionDenied, ValidationError
from django.contrib.auth import get_user_model
from django.test.client import Client
from django.db import connection

from organizations.models import Organization, Workspace, OrganizationMembership, WorkspaceMembership
from knowledge.models import KnowledgeBase, Document, DocumentText, DocumentIndexRun, DocumentChunk, DocumentChunkVector
from knowledge.rag.providers import LLMProvider, LLMResponse
from knowledge.embeddings.exceptions import EmbeddingAPIError
from knowledge.embeddings.exceptions import EmbeddingConfigurationError
from knowledge.providers import get_embedding_provider, get_llm_provider
from agents import services
from agents.models import AgentExecution, ToolCallRecord, AgentApproval
from agents.tools import list_tools, get_tool, search_knowledge_base, get_source_details
from conversations.models import Message
from agents.exceptions import (
    ToolNotFoundError,
    ApprovalNotFoundError,
    ApprovalAlreadyDecidedError,
    ApprovalExpiredError,
    ApprovalUnauthorizedError,
)

User = get_user_model()

TEMP_MEDIA_ROOT = "/tmp/agents_test_media"


class AgentServiceTestCase(TestCase):
    """Base class with helper methods for agent test fixtures."""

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
        from conversations.models import Conversation
        return Conversation.objects.create(
            workspace=workspace,
            knowledge_base=knowledge_base,
            created_by=created_by,
            title=title,
            is_archived=is_archived,
        )

    def create_message(self, conversation, role, content):
        from conversations.models import Message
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
            extracted_text=(
                "CV for John Doe. Skills: Python, Django, FastAPI, PostgreSQL. "
                "Experience: 5 years of backend development experience. "
                "Projects: Built REST API projects using Django REST Framework "
                "and FastAPI."
            ),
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
        cv_chunks = [
            "Skills: Python, Django, FastAPI, PostgreSQL.",
            "Experience: 5 years of backend development experience.",
            "Projects: Built REST API projects using Django REST Framework "
            "and FastAPI.",
        ]
        for i, content in enumerate(cv_chunks):
            chunk = DocumentChunk.objects.create(
                index_run=run,
                chunk_index=i,
                content=content,
                content_hash="hash" + str(i),
                char_offset_start=i * 10,
                char_offset_end=(i + 1) * 10,
            )
            vec = [0.0] * 1536
            vec[i] = 1.0
            DocumentChunkVector.objects.create(chunk=chunk, embedding=vec)
        return document


class _FakeEmbeddingProvider:
    provider_id = "fake-embed"
    model_id = "fake-embed-model"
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
    provider_id = "fake-llm"
    model_id = "fake-llm-model"

    def __init__(self, response="Final answer.", tool_calls=None, fail=False):
        self._response = response
        self._tool_calls = tool_calls or []
        self.fail = fail
        self.calls = []

    def generate(self, *, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        if self.fail:
            from knowledge.rag.exceptions import LLMProviderAPIError
            raise LLMProviderAPIError("LLM provider boom")
        if self._tool_calls:
            call = self._tool_calls.pop(0)
            return LLMResponse(
                content=f"TOOL_CALL: {json.dumps(call)}",
                model=self.model_id,
                provider_id=self.provider_id,
            )
        return LLMResponse(content=self._response, model=self.model_id, provider_id=self.provider_id)


class _InspectingFakeLLMProvider:
    """Fake LLM provider that verifies the system prompt before calling tools.

    On the first call, it asserts the system prompt contains the mandatory
    retrieval instruction before emitting a TOOL_CALL for search_knowledge_base.
    On the second call, it asserts the user prompt contains the search tool
    results and produces a final answer based on that content.
    """

    provider_id = "fake-llm"
    model_id = "fake-llm-model"

    def __init__(self, fail=False):
        self.fail = fail
        self.calls = []

    def generate(self, *, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        if self.fail:
            from knowledge.rag.exceptions import LLMProviderAPIError
            raise LLMProviderAPIError("LLM provider boom")

        # First call: verify retrieval instruction in system prompt, request search.
        if len(self.calls) == 1:
            self.assert_in_prompt(
                system_prompt,
                "ALWAYS search first using search_knowledge_base",
            )
            self.assert_in_prompt(
                system_prompt,
                "Never ask the user to upload or provide a document before "
                "searching the authorized knowledge base.",
            )
            return LLMResponse(
                content='TOOL_CALL: {"tool_name": "search_knowledge_base", '
                '"arguments": {"query": "my CV"}}',
                model=self.model_id,
                provider_id=self.provider_id,
            )

        # Second call: verify search results were fed back, produce final answer.
        self.assert_in_prompt(user_prompt, "search_knowledge_base")
        # Verify actual CV content from search results appears in the prompt.
        cv_facts = [
            "Python", "Django", "FastAPI", "PostgreSQL",
            "5 years", "backend development", "REST API",
        ]
        found_facts = [f for f in cv_facts if f.lower() in user_prompt.lower()]
        self.assertGreaterEqual(
            len(found_facts), 3,
            f"Expected CV facts in search results on second prompt, found: {found_facts}",
        )
        # Build final answer from retrieved content, not unrelated hardcoded text.
        return LLMResponse(
            content=(
                "Based on your CV: "
                + ", ".join(found_facts)
                + "."
            ),
            model=self.model_id,
            provider_id=self.provider_id,
        )

    @staticmethod
    def assert_in_prompt(haystack, needle):
        if needle not in haystack:
            raise AssertionError(
                f"Expected text not found in prompt:\n  needle: {needle}\n"
                f"  prompt snippet: {haystack[:300]}..."
            )


# ----------------------------------------------------------------------
# 1. Tool registry tests
# ----------------------------------------------------------------------


class TestToolRegistry(TestCase):
    def test_registered_tools(self):
        tools_list = list_tools()
        names = [t.name for t in tools_list]
        self.assertIn("search_knowledge_base", names)
        self.assertIn("get_source_details", names)

    def test_get_tool_unknown(self):
        with self.assertRaises(ToolNotFoundError):
            get_tool("nonexistent_tool")


# ----------------------------------------------------------------------
# 2. Read-only tool tests
# ----------------------------------------------------------------------


class TestReadOnlyTools(AgentServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.org = self.create_org(self.owner)
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.owner, role="admin")
        self.create_org_membership(self.org, self.owner, role="admin")
        self.kb = self.create_kb(self.workspace, self.owner)
        self.document = self.create_doc_with_chunks_and_vectors(self.kb, self.owner)
        self.embedding_provider = _FakeEmbeddingProvider([0.0] * 1536)

    def test_search_knowledge_base_success(self):
        result = search_knowledge_base(
            arguments={"query": "chunk 0", "limit": 5},
            knowledge_base=self.kb,
            actor=self.owner,
            embedding_provider=self.embedding_provider,
        )
        self.assertTrue(result.ok)
        self.assertIn("chunks", result.data)
        self.assertGreaterEqual(result.data["count"], 1)

    def test_search_knowledge_base_cross_kb(self):
        other_org = self.create_org(self.owner, slug="other-org")
        other_ws = self.create_workspace(other_org, self.owner, slug="other-ws")
        other_kb = self.create_kb(other_ws, self.owner, slug="other-kb")
        result = search_knowledge_base(
            arguments={"query": "chunk 0", "limit": 5},
            knowledge_base=other_kb,
            actor=self.owner,
            embedding_provider=self.embedding_provider,
        )
        # Should return empty for other KB (no documents there)
        self.assertTrue(result.ok)
        self.assertEqual(result.data["count"], 0)

    def test_search_knowledge_base_invalid_args(self):
        result = search_knowledge_base(
            arguments={"query": ""},  # missing required 'query' is empty
            knowledge_base=self.kb,
            actor=self.owner,
            embedding_provider=self.embedding_provider,
        )
        # Empty string query passes type check but semantic_search may reject
        self.assertFalse(result.ok)
        self.assertEqual(result.error_category, "invalid_arguments")

    def test_get_source_details_success(self):
        from knowledge.models import DocumentChunk
        chunk = DocumentChunk.objects.filter(
            index_run__document=self.document
        ).first()
        result = get_source_details(
            arguments={"chunk_ids": str(chunk.pk)},
            knowledge_base=self.kb,
            actor=self.owner,
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.data["count"], 1)
        self.assertEqual(result.data["sources"][0]["chunk_id"], chunk.pk)

    def test_get_source_details_cross_kb(self):
        from knowledge.models import DocumentChunk
        chunk = DocumentChunk.objects.filter(
            index_run__document=self.document
        ).first()
        other_kb = self.create_kb(self.workspace, self.owner, slug="other-kb")
        result = get_source_details(
            arguments={"chunk_ids": str(chunk.pk)},
            knowledge_base=other_kb,
            actor=self.owner,
        )
        self.assertTrue(result.ok)
        self.assertEqual(result.data["count"], 0)

    def test_get_source_details_invalid_ids(self):
        result = get_source_details(
            arguments={"chunk_ids": "not-a-number"},
            knowledge_base=self.kb,
            actor=self.owner,
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.error_category, "invalid_arguments")


# ----------------------------------------------------------------------
# 3. Agent execution tests
# ----------------------------------------------------------------------


class TestAgentExecution(AgentServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.viewer = self.create_user("viewer@example.com")
        self.org = self.create_org(self.owner)
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.owner, role="admin")
        self.create_ws_membership(self.workspace, self.viewer, role="viewer")
        self.create_org_membership(self.org, self.viewer, role="viewer")
        self.kb = self.create_kb(self.workspace, self.owner)
        self.document = self.create_doc_with_chunks_and_vectors(self.kb, self.owner)
        self.conversation = self.create_conversation(
            self.workspace, self.kb, self.owner
        )

    def test_agent_run_success(self):
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Final answer based on context.")

        result = services.run_agent(
            conversation=self.conversation,
            actor=self.owner,
            query_text="What is in the documents?",
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
        )
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.final_answer, "Final answer based on context.")
        self.assertEqual(result.error_category, "")
        self.assertEqual(result.error_message, "")

    def test_agent_run_llm_failure(self):
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(fail=True)

        result = services.run_agent(
            conversation=self.conversation,
            actor=self.owner,
            query_text="Anything",
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
        )
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error_category, "execution_failed")

    def test_agent_run_iteration_limit(self):
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        # LLM keeps requesting tool calls, never gives final answer
        llm_provider = _FakeLLMProvider(
            tool_calls=[
                {"tool_name": "search_knowledge_base", "arguments": {"query": "q1"}},
                {"tool_name": "search_knowledge_base", "arguments": {"query": "q2"}},
                {"tool_name": "search_knowledge_base", "arguments": {"query": "q3"}},
            ],
            response="Still no answer.",
        )

        result = services.run_agent(
            conversation=self.conversation,
            actor=self.owner,
            query_text="Test",
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
            max_iterations=2,
        )
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error_category, "limit_reached")

    def test_agent_run_cross_tenant_conversation(self):
        other_org = self.create_org(self.owner, slug="other-org")
        other_ws = self.create_workspace(other_org, self.owner, slug="other-ws")
        other_kb = self.create_kb(other_ws, self.owner, slug="other-kb")
        other_conv = self.create_conversation(other_ws, other_kb, self.owner)

        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Answer")

        with self.assertRaises(PermissionDenied):
            services.run_agent(
                conversation=other_conv,
                actor=self.owner,
                query_text="Hello",
                embedding_provider=emb_provider,
                llm_provider=llm_provider,
            )

    def test_agent_run_viewer_denied(self):
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Answer")

        with self.assertRaises(PermissionDenied):
            services.run_agent(
                conversation=self.conversation,
                actor=self.viewer,
                query_text="Hello",
                embedding_provider=emb_provider,
                llm_provider=llm_provider,
            )

    def test_agent_run_empty_query(self):
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Answer")

        with self.assertRaises(ValidationError):
            services.run_agent(
                conversation=self.conversation,
                actor=self.owner,
                query_text="   ",
                embedding_provider=emb_provider,
                llm_provider=llm_provider,
            )

    def test_agent_run_kb_scope_enforced(self):
        """Agent run must use the conversation's KB, not an arbitrary one."""
        other_kb = self.create_kb(self.workspace, self.owner, slug="other-kb")
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Answer")

        result = services.run_agent(
            conversation=self.conversation,
            actor=self.owner,
            query_text="Hello",
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
        )
        # Execution record must point to self.kb (conversation's KB), not other_kb
        exec_record = AgentExecution.objects.get(pk=result.execution_id)
        self.assertEqual(exec_record.knowledge_base_id, self.kb.id)
        self.assertNotEqual(exec_record.knowledge_base_id, other_kb.id)

    def test_agent_system_prompt_contains_retrieval_instruction(self):
        """System prompt must instruct the LLM to search the KB for documents."""
        prompt = services._build_agent_system_prompt()
        self.assertIn("ALWAYS search first using search_knowledge_base", prompt)
        self.assertIn(
            "Never ask the user to upload or provide a document before "
            "searching the authorized knowledge base.",
            prompt,
        )
        self.assertIn(
            "Never fabricate document contents or search results.",
            prompt,
        )
        self.assertIn(
            "If search returns no relevant results, explain that clearly",
            prompt,
        )

    def test_agent_run_document_question_triggers_search_tool(self):
        """Document-related question triggers search_knowledge_base via system prompt.

        The fake LLM provider inspects the system prompt and only emits a
        TOOL_CALL when the mandatory retrieval instruction is present.
        """
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _InspectingFakeLLMProvider()

        result = services.run_agent(
            conversation=self.conversation,
            actor=self.owner,
            query_text="What does my CV say about my work experience?",
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
            max_iterations=2,
        )
        self.assertEqual(result.status, "completed")
        # The LLM provider must have seen the system prompt on both calls.
        self.assertEqual(len(llm_provider.calls), 2)
        # First call's system prompt must contain the retrieval instruction.
        self.assertIn(
            "ALWAYS search first using search_knowledge_base",
            llm_provider.calls[0][0],
        )
        # The LLM must have requested a search tool call on the first turn.
        self.assertTrue(
            llm_provider.calls[0][1].startswith("User question:"),
            "First user prompt should contain the user question.",
        )
        # Tool was executed: at least one ToolCallRecord for search_knowledge_base.
        self.assertGreater(result.tool_calls_used, 0)
        from agents.models import ToolCallRecord
        search_records = ToolCallRecord.objects.filter(
            execution=result.execution_id,
            tool_name="search_knowledge_base",
        )
        self.assertTrue(search_records.exists())
        # Second call's user prompt must include the search tool results.
        self.assertIn("search_knowledge_base", llm_provider.calls[1][1])
        # Actual CV text from search results appears in the second prompt.
        cv_fact_in_prompt = any(
            f in llm_provider.calls[1][1]
            for f in ["Python", "Django", "FastAPI", "PostgreSQL", "5 years", "REST API"]
        )
        self.assertTrue(cv_fact_in_prompt, "CV facts from search results missing from second prompt.")
        # Final answer should reflect retrieved document content.
        self.assertEqual(
            result.final_answer,
            "Based on your CV: "
            + ", ".join(
                f for f in ["Python", "Django", "FastAPI", "PostgreSQL", "5 years", "REST API"]
                if f.lower() in llm_provider.calls[1][1].lower()
            )
            + ".",
        )

    def test_agent_run_document_question_no_upload_request(self):
        """Agent must not ask user to upload when KB has indexed documents.

        Verifies the search result drives the final answer, not a hardcoded
        upload request.
        """
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _InspectingFakeLLMProvider()

        result = services.run_agent(
            conversation=self.conversation,
            actor=self.owner,
            query_text="What is in my uploaded CV?",
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
            max_iterations=2,
        )
        self.assertEqual(result.status, "completed")
        # Search tool must have been executed.
        self.assertGreater(result.tool_calls_used, 0)
        # Actual CV text from search results appears in the second prompt.
        cv_fact_in_prompt = any(
            f in llm_provider.calls[1][1]
            for f in ["Python", "Django", "FastAPI", "PostgreSQL", "5 years", "REST API"]
        )
        self.assertTrue(cv_fact_in_prompt, "CV facts from search results missing from second prompt.")
        # Final answer must reference retrieved document content.
        self.assertIn("python", result.final_answer.lower())
        # No upload request in final answer.
        self.assertNotIn("upload", result.final_answer.lower())
        self.assertNotIn("provide", result.final_answer.lower())
        # System prompt must have contained the retrieval instruction.
        self.assertIn(
            "ALWAYS search first using search_knowledge_base",
            llm_provider.calls[0][0],
        )


# ----------------------------------------------------------------------
# 4. Approval lifecycle tests
# ----------------------------------------------------------------------


class TestApprovalLifecycle(AgentServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.approver = self.create_user("approver@example.com")
        self.org = self.create_org(self.owner)
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.owner, role="admin")
        self.create_ws_membership(self.workspace, self.approver, role="admin")
        self.create_org_membership(self.org, self.approver, role="admin")
        self.kb = self.create_kb(self.workspace, self.owner)
        self.conversation = self.create_conversation(
            self.workspace, self.kb, self.owner
        )
        self.execution = AgentExecution.objects.create(
            conversation=self.conversation,
            requesting_user=self.owner,
            workspace=self.workspace,
            knowledge_base=self.kb,
            query_text="Test query",
            status=AgentExecution.Status.RUNNING,
        )

    def test_create_approval(self):
        approval = services.create_approval(
            execution=self.execution,
            requesting_user=self.owner,
            workspace=self.workspace,
            conversation=self.conversation,
            action_type="mock_action",
            action_payload={"key": "value"},
        )
        self.assertEqual(approval.status, AgentApproval.Status.PENDING)
        self.assertEqual(approval.action_type, "mock_action")
        self.assertEqual(approval.action_payload, {"key": "value"})

    def test_approve_approval(self):
        approval = services.create_approval(
            execution=self.execution,
            requesting_user=self.owner,
            workspace=self.workspace,
            conversation=self.conversation,
            action_type="mock_action",
            action_payload={},
        )
        result = services.decide_approval(
            approval=approval,
            approving_user=self.approver,
            decision="approved",
        )
        self.assertEqual(result.status, AgentApproval.Status.APPROVED)
        self.assertEqual(result.approving_user, self.approver)
        self.assertIsNotNone(result.decided_at)

    def test_reject_approval(self):
        approval = services.create_approval(
            execution=self.execution,
            requesting_user=self.owner,
            workspace=self.workspace,
            conversation=self.conversation,
            action_type="mock_action",
            action_payload={},
        )
        result = services.decide_approval(
            approval=approval,
            approving_user=self.approver,
            decision="rejected",
        )
        self.assertEqual(result.status, AgentApproval.Status.REJECTED)

    def test_approve_already_decided(self):
        approval = services.create_approval(
            execution=self.execution,
            requesting_user=self.owner,
            workspace=self.workspace,
            conversation=self.conversation,
            action_type="mock_action",
            action_payload={},
        )
        services.decide_approval(
            approval=approval,
            approving_user=self.approver,
            decision="approved",
        )
        with self.assertRaises(ApprovalAlreadyDecidedError):
            services.decide_approval(
                approval=approval,
                approving_user=self.approver,
                decision="rejected",
            )

    def test_approve_expired(self):
        from django.utils import timezone
        approval = services.create_approval(
            execution=self.execution,
            requesting_user=self.owner,
            workspace=self.workspace,
            conversation=self.conversation,
            action_type="mock_action",
            action_payload={},
            expires_in_seconds=-1,  # already expired
        )
        # Manually expire it
        approval.expires_at = timezone.now() - timezone.timedelta(seconds=1)
        approval.save(update_fields=["expires_at"])
        with self.assertRaises(ApprovalExpiredError):
            services.decide_approval(
                approval=approval,
                approving_user=self.approver,
                decision="approved",
            )

    def test_approve_unauthorized_user(self):
        outsider = self.create_user("outsider@example.com")
        approval = services.create_approval(
            execution=self.execution,
            requesting_user=self.owner,
            workspace=self.workspace,
            conversation=self.conversation,
            action_type="mock_action",
            action_payload={},
        )
        with self.assertRaises(ApprovalUnauthorizedError):
            services.decide_approval(
                approval=approval,
                approving_user=outsider,
                decision="approved",
            )


# ----------------------------------------------------------------------
# 5. Agent API tests
# ----------------------------------------------------------------------


class TestAgentAPI(AgentServiceTestCase):
    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.viewer = self.create_user("viewer@example.com")
        self.org = self.create_org(self.owner)
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.owner, role="admin")
        self.create_ws_membership(self.workspace, self.viewer, role="viewer")
        self.create_org_membership(self.org, self.viewer, role="viewer")
        self.kb = self.create_kb(self.workspace, self.owner)
        self.kb_b = self.create_kb(self.workspace, self.owner, name="KB B", slug="kb-b")
        self.document = self.create_doc_with_chunks_and_vectors(self.kb, self.owner)
        self.conversation = self.create_conversation(
            self.workspace, self.kb, self.owner
        )
        self.execution = AgentExecution.objects.create(
            conversation=self.conversation,
            requesting_user=self.owner,
            workspace=self.workspace,
            knowledge_base=self.kb,
            query_text="Test query",
            status=AgentExecution.Status.RUNNING,
        )
        self.client = Client()

    def _login(self, user):
        self.client.login(email=user.email, password="password123")

    def test_agent_tools_endpoint(self):
        self._login(self.owner)
        resp = self.client.get(
            f"/agents/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/tools/"
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["ok"])
        tool_names = [t["name"] for t in data["tools"]]
        self.assertIn("search_knowledge_base", tool_names)
        self.assertIn("get_source_details", tool_names)

    def test_agent_run_api_success(self):
        self._login(self.owner)
        query_vec = [0.0] * 1536
        query_vec[0] = 1.0

        with patch("agents.views.get_embedding_provider") as mock_emb_func, \
             patch("agents.views.get_llm_provider") as mock_llm_func:
            mock_emb = MagicMock()
            mock_emb.embed_query.return_value = type(
                "Embedding", (), {"index": 0, "vector": query_vec}
            )()
            mock_emb_func.return_value = mock_emb

            mock_llm = MagicMock()
            mock_llm.generate.return_value = LLMResponse(
                content="Final answer.",
                model="fake-model",
                provider_id="fake-llm",
            )
            mock_llm_func.return_value = mock_llm

            resp = self.client.post(
                f"/agents/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{self.conversation.id}/agent/run/",
                data=json.dumps({"query": "Hello"}),
                content_type="application/json",
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["execution"]["final_answer"], "Final answer.")

    def test_agent_run_api_success_persists_messages(self):
        self._login(self.owner)
        query_vec = [0.0] * 1536
        query_vec[0] = 1.0

        with patch("agents.views.get_embedding_provider") as mock_emb_func, \
             patch("agents.views.get_llm_provider") as mock_llm_func:
            mock_emb = MagicMock()
            mock_emb.embed_query.return_value = type(
                "Embedding", (), {"index": 0, "vector": query_vec}
            )()
            mock_emb_func.return_value = mock_emb

            mock_llm = MagicMock()
            mock_llm.generate.return_value = LLMResponse(
                content="Final answer.",
                model="fake-model",
                provider_id="fake-llm",
            )
            mock_llm_func.return_value = mock_llm

            resp = self.client.post(
                f"/agents/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{self.conversation.id}/agent/run/",
                data=json.dumps({"query": "Hello"}),
                content_type="application/json",
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["ok"])

        # Exactly one user message and one assistant message persisted.
        user_messages = Message.objects.filter(
            conversation=self.conversation, role=Message.Role.USER
        )
        assistant_messages = Message.objects.filter(
            conversation=self.conversation, role=Message.Role.ASSISTANT
        )
        self.assertEqual(user_messages.count(), 1)
        self.assertEqual(assistant_messages.count(), 1)
        self.assertEqual(user_messages.first().content, "Hello")
        self.assertEqual(assistant_messages.first().content, "Final answer.")

    def test_agent_run_api_failure_persists_user_message_only(self):
        self._login(self.owner)

        with patch("agents.views.get_embedding_provider") as mock_emb_func, \
             patch("agents.views.get_llm_provider") as mock_llm_func:
            mock_emb = MagicMock()
            mock_emb.embed_query.return_value = type(
                "Embedding", (), {"index": 0, "vector": [0.0] * 1536}
            )()
            mock_emb_func.return_value = mock_emb

            # LLM provider fails -> agent run fails, no assistant message.
            mock_llm = MagicMock()
            mock_llm.generate.side_effect = RuntimeError("provider down")
            mock_llm_func.return_value = mock_llm

            resp = self.client.post(
                f"/agents/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{self.conversation.id}/agent/run/",
                data=json.dumps({"query": "Hello"}),
                content_type="application/json",
            )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["execution"]["status"], "failed")

        # User message persisted, no assistant message fabricated.
        user_messages = Message.objects.filter(
            conversation=self.conversation, role=Message.Role.USER
        )
        assistant_messages = Message.objects.filter(
            conversation=self.conversation, role=Message.Role.ASSISTANT
        )
        self.assertEqual(user_messages.count(), 1)
        self.assertEqual(assistant_messages.count(), 0)
        self.assertEqual(user_messages.first().content, "Hello")

    def test_agent_run_api_kb_mismatch(self):
        self._login(self.owner)
        conv_b = self.create_conversation(
            self.workspace, self.kb_b, self.owner
        )
        resp = self.client.post(
            f"/agents/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{conv_b.id}/agent/run/",
            data=json.dumps({"query": "Hello"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 403)

    def test_agent_run_api_viewer_denied(self):
        self._login(self.viewer)
        resp = self.client.post(
            f"/agents/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{self.conversation.id}/agent/run/",
            data=json.dumps({"query": "Hello"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 403)

    def test_agent_run_api_empty_query(self):
        self._login(self.owner)
        resp = self.client.post(
            f"/agents/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{self.conversation.id}/agent/run/",
            data=json.dumps({"query": "   "}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 400)

    def test_approval_decide_endpoint(self):
        self._login(self.owner)
        approval = services.create_approval(
            execution=self.execution,
            requesting_user=self.owner,
            workspace=self.workspace,
            conversation=self.conversation,
            action_type="mock_action",
            action_payload={},
        )
        resp = self.client.post(
            f"/agents/{self.org.slug}/{self.workspace.slug}/conversations/{self.conversation.id}/agent/approvals/{approval.id}/decide/",
            data=json.dumps({"decision": "approved"}),
            content_type="application/json",
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["approval"]["status"], "approved")

    # ------------------------------------------------------------------
    # Provider selection tests (Agent Mode respects env vars like chat)
    # ------------------------------------------------------------------

    def test_agent_mode_embedding_provider_selection_gemini(self):
        from knowledge.embeddings.gemini import GeminiEmbeddingProvider
        with patch.dict(os.environ, {"EMBEDDING_PROVIDER": "gemini", "GEMINI_API_KEY": "test-key"}):
            provider = get_embedding_provider()
            self.assertIsInstance(provider, GeminiEmbeddingProvider)

    def test_agent_mode_embedding_provider_selection_openai(self):
        from knowledge.embeddings.openai import OpenAIEmbeddingProvider
        with patch.dict(os.environ, {"EMBEDDING_PROVIDER": "openai", "OPENAI_API_KEY": "test-key"}):
            provider = get_embedding_provider()
            self.assertIsInstance(provider, OpenAIEmbeddingProvider)

    def test_agent_mode_llm_provider_selection_groq(self):
        from knowledge.embeddings.llm import GroqLLMProvider
        with patch.dict(os.environ, {"LLM_PROVIDER": "groq", "GROQ_API_KEY": "test-key"}):
            provider = get_llm_provider()
            self.assertIsInstance(provider, GroqLLMProvider)

    def test_agent_mode_llm_provider_selection_openai(self):
        from knowledge.embeddings.llm import OpenAILLMProvider
        with patch.dict(os.environ, {"LLM_PROVIDER": "openai", "OPENAI_API_KEY": "test-key"}):
            provider = get_llm_provider()
            self.assertIsInstance(provider, OpenAILLMProvider)

    def test_agent_mode_missing_openai_key_produces_controlled_error(self):
        with patch.dict(os.environ, {"EMBEDDING_PROVIDER": "openai", "OPENAI_API_KEY": ""}):
            with self.assertRaises(EmbeddingConfigurationError):
                get_embedding_provider()

    def test_agent_mode_missing_groq_key_produces_controlled_error(self):
        from knowledge.rag.exceptions import LLMProviderConfigurationError
        with patch.dict(os.environ, {"LLM_PROVIDER": "groq", "GROQ_API_KEY": ""}):
            with self.assertRaises(LLMProviderConfigurationError):
                get_llm_provider()

    def test_agent_run_api_success_without_openai_api_key(self):
        """Agent Mode uses Gemini+Groq providers when EMBEDDING_PROVIDER=gemini and
        LLM_PROVIDER=groq, without requiring OPENAI_API_KEY."""
        self._login(self.owner)
        query_vec = [0.0] * 1536
        query_vec[0] = 1.0

        from knowledge.providers import get_embedding_provider, get_llm_provider
        from knowledge.embeddings.gemini import GeminiEmbeddingProvider
        from knowledge.embeddings.llm import GroqLLMProvider

        # Production config: Gemini embeddings + Groq LLM, no OPENAI_API_KEY.
        with patch.dict(os.environ, {
            "EMBEDDING_PROVIDER": "gemini",
            "LLM_PROVIDER": "groq",
            "OPENAI_API_KEY": "",
            "GEMINI_API_KEY": "test-gemini-key",
            "GROQ_API_KEY": "test-groq-key",
        }):
            # Patch where the names are bound (agents.views), using the real
            # factory so genuine Gemini+Groq provider selection is exercised.
            with patch("agents.views.get_embedding_provider", side_effect=get_embedding_provider), \
                 patch("agents.views.get_llm_provider", side_effect=get_llm_provider), \
                 patch.object(GeminiEmbeddingProvider, "embed_query") as mock_embed_query, \
                 patch.object(GroqLLMProvider, "generate") as mock_generate:
                mock_embed_query.return_value = type(
                    "Embedding", (), {"index": 0, "vector": query_vec}
                )()
                mock_generate.return_value = LLMResponse(
                    content="Final answer.",
                    model="fake-model",
                    provider_id="groq",
                )

                resp = self.client.post(
                    f"/agents/{self.org.slug}/{self.workspace.slug}/{self.kb.slug}/conversations/{self.conversation.id}/agent/run/",
                    data=json.dumps({"query": "Hello"}),
                    content_type="application/json",
                )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertTrue(data["ok"])
        self.assertEqual(data["execution"]["final_answer"], "Final answer.")
        # Assert the factory-selected providers were actually used.
        mock_embed_query.assert_called_once()
        mock_generate.assert_called_once()

    # ------------------------------------------------------------------
    # Diagnostic logging tests (no real API calls)
    # ------------------------------------------------------------------

    def test_agent_run_llm_failure_logs_safe_diagnostics(self):
        """LLM provider failure logs provider, exception class, status code,
        and execution ID — but never the exception message or secrets."""
        self._login(self.owner)
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)

        class _FailingLLMProvider:
            provider_id = "groq"
            model_id = "fake-groq"

            def generate(self, *, system_prompt, user_prompt):
                exc = RuntimeError("sk-1234567890abcdef secret-key")
                exc.status_code = 401
                raise exc

        with patch("agents.services.logger") as mock_logger:
            result = services.run_agent(
                conversation=self.conversation,
                actor=self.owner,
                query_text="Hello",
                embedding_provider=emb_provider,
                llm_provider=_FailingLLMProvider(),
                max_iterations=1,
            )
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error_category, "execution_failed")
        self.assertEqual(result.error_message, "Agent execution failed.")

        # Logger must have been called with safe diagnostic fields in the
        # rendered message (not just in `extra`).
        mock_logger.error.assert_called_once()
        args, kwargs = mock_logger.error.call_args
        message = args[0]
        # All four safe fields must appear in the log message.
        self.assertIn("provider=groq", message)
        self.assertIn("exception_class=RuntimeError", message)
        self.assertIn("status_code=401", message)
        self.assertIn(f"execution_id={result.execution_id}", message)
        # Exception message (containing a fake secret) must NOT appear.
        self.assertNotIn("sk-1234567890abcdef", message)
        self.assertNotIn("secret-key", message)

    def test_agent_run_llm_failure_preserves_generic_user_error(self):
        """User-facing error stays generic even when provider raises.

        run_agent() catches AgentExecutionError internally and returns a
        failed AgentRunResult — it does not re-raise.
        """
        self._login(self.owner)
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)

        class _FailingLLMProvider:
            provider_id = "openai"
            model_id = "fake-openai"

            def generate(self, *, system_prompt, user_prompt):
                raise Exception("boom")

        result = services.run_agent(
            conversation=self.conversation,
            actor=self.owner,
            query_text="Hello",
            embedding_provider=emb_provider,
            llm_provider=_FailingLLMProvider(),
            max_iterations=1,
        )
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error_category, "execution_failed")
        self.assertEqual(result.error_message, "Agent execution failed.")
        self.assertEqual(result.final_answer, "")
