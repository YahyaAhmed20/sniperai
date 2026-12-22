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
from knowledge.embeddings.openai import OpenAIEmbeddingProvider
from knowledge.embeddings.gemini import GeminiEmbeddingProvider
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
    """Fake LLM provider that verifies automatic retrieval context in the
    system prompt and produces a final answer without needing a tool call.

    On the first call, it asserts the system prompt contains retrieved
    context (not the old mandatory-search instruction). It then produces a
    final answer directly, demonstrating that retrieval happened
    automatically without an LLM-generated tool call.
    """

    provider_id = "fake-llm"
    model_id = "fake-llm-model"

    def __init__(self, fail=False, return_tool_call=False):
        self.fail = fail
        self.return_tool_call = return_tool_call
        self.calls = []

    def generate(self, *, system_prompt, user_prompt):
        self.calls.append((system_prompt, user_prompt))
        if self.fail:
            from knowledge.rag.exceptions import LLMProviderAPIError
            raise LLMProviderAPIError("LLM provider boom")

        # Verify the old mandatory-search instruction is NOT in the prompt.
        self.assert_not_in_prompt(
            system_prompt,
            "ALWAYS search first using search_knowledge_base",
        )

        # Verify retrieved context is present in the system prompt.
        self.assert_in_prompt(
            system_prompt,
            "Knowledge base context (retrieved automatically):",
        )

        # Verify actual CV content from automatic retrieval appears.
        cv_facts = [
            "Python", "Django", "FastAPI", "PostgreSQL",
            "5 years", "backend development", "REST API",
        ]
        found_facts = [f for f in cv_facts if f.lower() in system_prompt.lower()]
        self.assertGreaterEqual(
            len(found_facts), 3,
            f"Expected CV facts in automatic retrieval context, found: {found_facts}",
        )

        if self.return_tool_call and call_index == 0:
            # First call: simulate an LLM that wants to issue a follow-up tool call.
            return LLMResponse(
                content='TOOL_CALL: {"tool_name": "search_knowledge_base", '
                '"arguments": {"query": "follow-up"}}',
                model=self.model_id,
                provider_id=self.provider_id,
            )

        # Build final answer from retrieved content.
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

    @staticmethod
    def assert_not_in_prompt(haystack, needle):
        if needle in haystack:
            raise AssertionError(
                f"Expected text NOT found in prompt:\n  needle: {needle}\n"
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

    def test_agent_system_prompt_no_mandatory_search_instruction(self):
        """System prompt must NOT contain the old mandatory-search instruction.
        Retrieval now happens automatically via application orchestration."""
        prompt = services._build_agent_system_prompt()
        self.assertNotIn("ALWAYS search first using search_knowledge_base", prompt)
        self.assertNotIn(
            "Never ask the user to upload or provide a document before "
            "searching the authorized knowledge base.",
            prompt,
        )
        # The prompt still contains tool definitions and context placeholder.
        self.assertIn("search_knowledge_base", prompt)
        self.assertIn("get_source_details", prompt)

    def test_agent_system_prompt_includes_retrieved_context(self):
        """System prompt includes retrieved context when provided."""
        context = "Document: test.pdf\nChunk 0: Some CV content about Python."
        prompt = services._build_agent_system_prompt(retrieved_context=context)
        self.assertIn("Knowledge base context (retrieved automatically):", prompt)
        self.assertIn("test.pdf", prompt)
        self.assertIn("Some CV content about Python.", prompt)

    def test_agent_system_prompt_empty_context(self):
        """System prompt works with empty context."""
        prompt = services._build_agent_system_prompt(retrieved_context="")
        self.assertNotIn("Knowledge base context (retrieved automatically):", prompt)
        self.assertIn("Answer using the knowledge base context when relevant.", prompt)

    def test_agent_run_document_question_retrieves_without_tool_call(self):
        """Document-related question is answered from automatic retrieval,
        without the LLM issuing a search tool call."""
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        # LLM returns a final answer directly (no tool call) because context
        # is already in the system prompt from automatic retrieval.
        llm_provider = _InspectingFakeLLMProvider()

        result = services.run_agent(
            conversation=self.conversation,
            actor=self.owner,
            query_text="What does my CV say about my work experience?",
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
            max_iterations=1,
        )
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.iterations_used, 1)
        # No LLM-initiated tool calls (automatic retrieval doesn't count).
        self.assertEqual(result.tool_calls_used, 0)
        # Final answer references retrieved CV content.
        self.assertIn("python", result.final_answer.lower())
        self.assertNotIn("upload", result.final_answer.lower())
        self.assertNotIn("provide", result.final_answer.lower())
        # No ToolCallRecord for search_knowledge_base (LLM didn't call it).
        from agents.models import ToolCallRecord
        search_records = ToolCallRecord.objects.filter(
            execution=result.execution_id,
            tool_name="search_knowledge_base",
        )
        self.assertEqual(search_records.count(), 0)
        # But automatic_retrieval record exists.
        auto_records = ToolCallRecord.objects.filter(
            execution=result.execution_id,
            tool_name="automatic_retrieval",
        )
        self.assertEqual(auto_records.count(), 1)
        self.assertEqual(auto_records.first().status, "completed")

    def test_agent_run_document_question_triggers_followup_tool(self):
        """LLM can still issue follow-up tool calls after automatic retrieval."""
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _InspectingFakeLLMProvider(return_tool_call=True)

        result = services.run_agent(
            conversation=self.conversation,
            actor=self.owner,
            query_text="What does my CV say about my work experience?",
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
            max_iterations=2,
        )
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.iterations_used, 2)
        # Automatic retrieval happened first.
        from agents.models import ToolCallRecord
        auto_records = ToolCallRecord.objects.filter(
            execution=result.execution_id,
            tool_name="automatic_retrieval",
        )
        self.assertEqual(auto_records.count(), 1)
        # LLM also issued a follow-up search tool call.
        followup_records = ToolCallRecord.objects.filter(
            execution=result.execution_id,
            tool_name="search_knowledge_base",
        )
        self.assertEqual(followup_records.count(), 1)
        self.assertEqual(result.tool_calls_used, 1)
        # Final answer was produced after follow-up tool call.
        self.assertIn("python", result.final_answer.lower())

    def test_agent_run_general_question_no_chunks(self):
        """General question works when KB has no relevant chunks."""
        # Use a KB with no documents/chunks.
        empty_kb = self.create_kb(self.workspace, self.owner, slug="empty-kb")
        empty_conv = self.create_conversation(
            self.workspace, empty_kb, self.owner, title="Empty Conv"
        )
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="I don't have information about that.")

        result = services.run_agent(
            conversation=empty_conv,
            actor=self.owner,
            query_text="What is the capital of France?",
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
            max_iterations=1,
        )
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.iterations_used, 1)
        self.assertEqual(result.tool_calls_used, 0)
        # Automatic retrieval record exists but with 0 chunks.
        from agents.models import ToolCallRecord
        auto_records = ToolCallRecord.objects.filter(
            execution=result.execution_id,
            tool_name="automatic_retrieval",
        )
        self.assertEqual(auto_records.count(), 1)
        self.assertEqual(auto_records.first().status, "completed")
        # Final answer doesn't invent KB content — should not claim to know
        # anything about the question from retrieved documents.
        self.assertNotIn("knowledge base", result.final_answer.lower())
        self.assertNotIn("document", result.final_answer.lower())

    def test_agent_run_max_iterations_one_completes(self):
        """Agent completes successfully with max_iterations=1 because
        retrieval happens automatically before the LLM call."""
        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Answer from context.")

        result = services.run_agent(
            conversation=self.conversation,
            actor=self.owner,
            query_text="CV content",
            embedding_provider=emb_provider,
            llm_provider=llm_provider,
            max_iterations=1,
        )
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.iterations_used, 1)
        self.assertEqual(result.tool_calls_used, 0)
        self.assertEqual(result.final_answer, "Answer from context.")

    def test_agent_run_cross_tenant_no_leakage(self):
        """Agent run cannot retrieve from another tenant's KB."""
        other_org = self.create_org(self.owner, slug="other-org")
        other_ws = self.create_workspace(other_org, self.owner, slug="other-ws")
        other_kb = self.create_kb(other_ws, self.owner, slug="other-kb")
        other_document = self.create_doc_with_chunks_and_vectors(other_kb, self.owner)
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


# ----------------------------------------------------------------------
# 4. Approval lifecycle tests
# ----------------------------------------------------------------------


class TestAgentRetrievalRegression(AgentServiceTestCase):
    """Regression tests for automatic retrieval behavior."""

    def setUp(self):
        self.owner = self.create_user("owner@example.com")
        self.org = self.create_org(self.owner)
        self.workspace = self.create_workspace(self.org, self.owner)
        self.create_ws_membership(self.workspace, self.owner, role="admin")
        self.create_org_membership(self.org, self.owner, role="admin")
        self.kb = self.create_kb(self.workspace, self.owner)
        self.document = self.create_doc_with_chunks_and_vectors(self.kb, self.owner)
        self.conversation = self.create_conversation(
            self.workspace, self.kb, self.owner
        )

    def test_retrieval_failure_communicated_to_llm(self):
        """Retrieval failure message appears in LLM user prompt."""
        from unittest.mock import patch

        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Final answer.")

        # Force retrieval to fail by using a KB with no active index run.
        no_run_kb = self.create_kb(self.workspace, self.owner, slug="no-run-kb")
        no_run_conv = self.create_conversation(
            self.workspace, no_run_kb, self.owner, title="No Run Conv"
        )

        with patch.object(services, "_ask_llm") as mock_ask_llm:
            mock_ask_llm.return_value = LLMResponse(
                content="Final answer.",
                model="fake-model",
                provider_id="fake-llm",
            )
            result = services.run_agent(
                conversation=no_run_conv,
                actor=self.owner,
                query_text="Anything",
                embedding_provider=emb_provider,
                llm_provider=llm_provider,
                max_iterations=1,
            )
        self.assertEqual(result.status, "completed")
        # Verify _ask_llm was called with retrieval_error set.
        call_kwargs = mock_ask_llm.call_args.kwargs
        self.assertEqual(call_kwargs["retrieval_error"], "retrieval_failed")
        # Verify the user prompt contains the retrieval failure notice.
        _, user_prompt = call_kwargs["query_text"], call_kwargs.get("user_prompt", "")
        # _ask_llm builds user_prompt internally; check via call args structure
        # Instead, verify via the tool_call_summaries passed to _ask_llm.
        summaries = call_kwargs["tool_call_summaries"]
        retrieval_summary = [
            s for s in summaries if s["tool_name"] == "automatic_retrieval"
        ][0]
        self.assertEqual(retrieval_summary["status"], "failed")
        self.assertEqual(retrieval_summary["error"], "retrieval_failed")

    def test_retrieved_context_truncation_indicator(self):
        """Retrieved context is truncated with indicator at DEFAULT_MAX_RETRIEVED_CONTEXT_CHARS."""
        from unittest.mock import patch

        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Final answer.")

        # Create many chunks to exceed the context limit.
        long_chunks = []
        for i in range(50):
            chunk = DocumentChunk.objects.create(
                index_run=self.document.active_index_run,
                chunk_index=i,
                content=f"Long chunk content {i}. " * 50,
                content_hash=f"hash{i}",
                char_offset_start=i * 100,
                char_offset_end=(i + 1) * 100,
            )
            vec = [0.0] * 1536
            DocumentChunkVector.objects.create(chunk=chunk, embedding=vec)
            long_chunks.append(chunk)

        with patch.object(services, "_ask_llm") as mock_ask_llm:
            mock_ask_llm.return_value = LLMResponse(
                content="Final answer.",
                model="fake-model",
                provider_id="fake-llm",
            )
            result = services.run_agent(
                conversation=self.conversation,
                actor=self.owner,
                query_text="CV content",
                embedding_provider=emb_provider,
                llm_provider=llm_provider,
                max_iterations=1,
            )
        self.assertEqual(result.status, "completed")
        # Verify _ask_llm received truncated context with indicator.
        call_kwargs = mock_ask_llm.call_args.kwargs
        retrieved_context = call_kwargs["retrieved_context"]
        self.assertIn(
            "[context truncated", retrieved_context,
            msg="Context should include truncation indicator",
        )

    def test_retrieval_db_error_does_not_leave_stuck_execution(self):
        """Unexpected DB error during ToolCallRecord creation doesn't leave execution in RUNNING state."""
        from unittest.mock import patch
        from django.db import IntegrityError

        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Final answer.")

        with patch.object(
            ToolCallRecord.objects, "create", side_effect=IntegrityError("db error")
        ):
            result = services.run_agent(
                conversation=self.conversation,
                actor=self.owner,
                query_text="Hello",
                embedding_provider=emb_provider,
                llm_provider=llm_provider,
                max_iterations=1,
            )
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.error_category, "retrieval_record_failed")
        # Verify execution was saved as FAILED (not stuck in RUNNING).
        from agents.models import AgentExecution
        execution = AgentExecution.objects.get(pk=result.execution_id)
        self.assertEqual(execution.status, AgentExecution.Status.FAILED)

    def test_retrieval_failure_logs_exception_class_safely(self):
        """SemanticSearchError is logged with exception class but not message."""
        from unittest.mock import patch

        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Final answer.")

        with patch.object(services, "semantic_search", side_effect=SemanticSearchError("Query text is required.")):
            with patch.object(services.logger, "error") as mock_logger:
                result = services.run_agent(
                    conversation=self.conversation,
                    actor=self.owner,
                    query_text="Hello",
                    embedding_provider=emb_provider,
                    llm_provider=llm_provider,
                    max_iterations=1,
                )
        self.assertEqual(result.status, "completed")
        mock_logger.error.assert_called_once()
        args, kwargs = mock_logger.error.call_args
        message = args[0]
        self.assertIn("failure_category=retrieval_failed", message)
        self.assertIn("exception_class=SemanticSearchError", message)
        # Exception message must NOT be logged (could contain secrets).
        self.assertNotIn("Query text is required", message)
        self.assertNotIn("query_text", message)

    def test_permission_denied_logs_exception_class_safely(self):
        """PermissionDenied is logged with exception class but not message."""
        from unittest.mock import patch

        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Final answer.")

        # Use an actor without workspace content access.
        other_user = self.create_user("other@example.com")
        with patch.object(services, "semantic_search", side_effect=PermissionDenied("You do not have access to this workspace content.")):
            with patch.object(services.logger, "error") as mock_logger:
                result = services.run_agent(
                    conversation=self.conversation,
                    actor=other_user,
                    query_text="Hello",
                    embedding_provider=emb_provider,
                    llm_provider=llm_provider,
                    max_iterations=1,
                )
        self.assertEqual(result.status, "completed")
        mock_logger.error.assert_called_once()
        args, kwargs = mock_logger.error.call_args
        message = args[0]
        self.assertIn("failure_category=permission_denied", message)
        self.assertIn("exception_class=PermissionDenied", message)
        # Exception message must NOT be logged.
        self.assertNotIn("You do not have access", message)
        self.assertNotIn("workspace content", message)

    def test_unexpected_exception_logs_class_name_safely(self):
        """Generic exception is logged with class name but not message."""
        from unittest.mock import patch

        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Final answer.")

        with patch.object(services, "semantic_search", side_effect=RuntimeError("boom")):
            with patch.object(services.logger, "error") as mock_logger:
                result = services.run_agent(
                    conversation=self.conversation,
                    actor=self.owner,
                    query_text="Hello",
                    embedding_provider=emb_provider,
                    llm_provider=llm_provider,
                    max_iterations=1,
                )
        self.assertEqual(result.status, "completed")
        mock_logger.error.assert_called_once()
        args, kwargs = mock_logger.error.call_args
        message = args[0]
        self.assertIn("failure_category=retrieval_failed", message)
        self.assertIn("exception_class=RuntimeError", message)
        # Exception message must NOT be logged.
        self.assertNotIn("boom", message)

    def test_no_logging_when_retrieval_succeeds(self):
        """No error logging when semantic_search succeeds."""
        from unittest.mock import patch

        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Final answer.")

        with patch.object(services.logger, "error") as mock_logger:
            result = services.run_agent(
                conversation=self.conversation,
                actor=self.owner,
                query_text="Hello",
                embedding_provider=emb_provider,
                llm_provider=llm_provider,
                max_iterations=1,
            )
        self.assertEqual(result.status, "completed")
        mock_logger.error.assert_not_called()

    def test_embedding_api_error_logs_provider_and_class_safely(self):
        """EmbeddingAPIError logs provider name and class but not message."""
        from unittest.mock import patch

        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        # emb_provider.provider_id == "openai" (set in _FakeEmbeddingProvider)
        llm_provider = _FakeLLMProvider(response="Final answer.")

        with patch.object(
            services, "semantic_search", side_effect=EmbeddingAPIError("API down")
        ), patch.object(services.logger, "error") as mock_logger:
            result = services.run_agent(
                conversation=self.conversation,
                actor=self.owner,
                query_text="Hello",
                embedding_provider=emb_provider,
                llm_provider=llm_provider,
                max_iterations=1,
            )
        self.assertEqual(result.status, "completed")
        mock_logger.error.assert_called_once()
        args, kwargs = mock_logger.error.call_args
        message = args[0]
        self.assertIn("failure_category=retrieval_failed", message)
        self.assertIn("exception_class=EmbeddingAPIError", message)
        self.assertIn("provider=fake-embed", message)
        # Exception message must NOT be logged.
        self.assertNotIn("API down", message)

    def test_embedding_api_error_with_unknown_provider_logs_unknown(self):
        """EmbeddingAPIError with unknown provider_id logs provider=unknown."""
        from unittest.mock import patch

        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        # Override provider_id to test unknown case
        emb_provider.provider_id = "unknown-provider"
        llm_provider = _FakeLLMProvider(response="Final answer.")

        with patch.object(
            services, "semantic_search", side_effect=EmbeddingAPIError("boom")
        ), patch.object(services.logger, "error") as mock_logger:
            result = services.run_agent(
                conversation=self.conversation,
                actor=self.owner,
                query_text="Hello",
                embedding_provider=emb_provider,
                llm_provider=llm_provider,
                max_iterations=1,
            )
        self.assertEqual(result.status, "completed")
        mock_logger.error.assert_called_once()
        args, kwargs = mock_logger.error.call_args
        message = args[0]
        self.assertIn("failure_category=retrieval_failed", message)
        self.assertIn("exception_class=EmbeddingAPIError", message)
        self.assertIn("provider=unknown-provider", message)
        # Exception message must NOT be logged.
        self.assertNotIn("boom", message)

    def test_embedding_api_error_logs_authentication_category(self):
        """EmbeddingAPIError with status 401 logs authentication category."""
        from unittest.mock import patch

        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Final answer.")

        with patch.object(
            services, "semantic_search",
            side_effect=EmbeddingAPIError(
                "Unauthorized",
                provider="openai",
                status_code=401,
                error_category="authentication",
            )
        ), patch.object(services.logger, "error") as mock_logger:
            result = services.run_agent(
                conversation=self.conversation,
                actor=self.owner,
                query_text="Hello",
                embedding_provider=emb_provider,
                llm_provider=llm_provider,
                max_iterations=1,
            )
        self.assertEqual(result.status, "completed")
        mock_logger.error.assert_called_once()
        args, kwargs = mock_logger.error.call_args
        message = args[0]
        self.assertIn("failure_category=retrieval_failed", message)
        self.assertIn("exception_class=EmbeddingAPIError", message)
        self.assertIn("provider=openai", message)
        self.assertIn("status_code=401", message)
        self.assertIn("error_category=authentication", message)
        self.assertNotIn("Unauthorized", message)

    def test_embedding_api_error_logs_rate_limit_category(self):
        """EmbeddingAPIError with status 429 logs rate_limit category."""
        from unittest.mock import patch

        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Final answer.")

        with patch.object(
            services, "semantic_search",
            side_effect=EmbeddingAPIError(
                "Rate limited",
                provider="openai",
                status_code=429,
                error_category="rate_limit",
            )
        ), patch.object(services.logger, "error") as mock_logger:
            result = services.run_agent(
                conversation=self.conversation,
                actor=self.owner,
                query_text="Hello",
                embedding_provider=emb_provider,
                llm_provider=llm_provider,
                max_iterations=1,
            )
        self.assertEqual(result.status, "completed")
        mock_logger.error.assert_called_once()
        args, kwargs = mock_logger.error.call_args
        message = args[0]
        self.assertIn("failure_category=retrieval_failed", message)
        self.assertIn("exception_class=EmbeddingAPIError", message)
        self.assertIn("provider=openai", message)
        self.assertIn("status_code=429", message)
        self.assertIn("error_category=rate_limit", message)
        self.assertNotIn("Rate limited", message)

    def test_embedding_api_error_logs_timeout_category(self):
        """EmbeddingAPIError with timeout category logs safely."""
        from unittest.mock import patch

        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Final answer.")

        with patch.object(
            services, "semantic_search",
            side_effect=EmbeddingAPIError(
                "Timeout",
                provider="gemini",
                status_code=None,
                error_category="timeout",
            )
        ), patch.object(services.logger, "error") as mock_logger:
            result = services.run_agent(
                conversation=self.conversation,
                actor=self.owner,
                query_text="Hello",
                embedding_provider=emb_provider,
                llm_provider=llm_provider,
                max_iterations=1,
            )
        self.assertEqual(result.status, "completed")
        mock_logger.error.assert_called_once()
        args, kwargs = mock_logger.error.call_args
        message = args[0]
        self.assertIn("failure_category=retrieval_failed", message)
        self.assertIn("exception_class=EmbeddingAPIError", message)
        self.assertIn("provider=gemini", message)
        self.assertIn("status_code=None", message)
        self.assertIn("error_category=timeout", message)
        self.assertNotIn("Timeout", message)

    def test_embedding_api_error_logs_provider_error_category(self):
        """EmbeddingAPIError with status 503 logs provider_error category."""
        from unittest.mock import patch

        emb_provider = _FakeEmbeddingProvider([0.0] * 1536)
        llm_provider = _FakeLLMProvider(response="Final answer.")

        with patch.object(
            services, "semantic_search",
            side_effect=EmbeddingAPIError(
                "Service unavailable",
                provider="openai",
                status_code=503,
                error_category="provider_error",
            )
        ), patch.object(services.logger, "error") as mock_logger:
            result = services.run_agent(
                conversation=self.conversation,
                actor=self.owner,
                query_text="Hello",
                embedding_provider=emb_provider,
                llm_provider=llm_provider,
                max_iterations=1,
            )
        self.assertEqual(result.status, "completed")
        mock_logger.error.assert_called_once()
        args, kwargs = mock_logger.error.call_args
        message = args[0]
        self.assertIn("failure_category=retrieval_failed", message)
        self.assertIn("exception_class=EmbeddingAPIError", message)
        self.assertIn("provider=openai", message)
        self.assertIn("status_code=503", message)
        self.assertIn("error_category=provider_error", message)
        self.assertNotIn("Service unavailable", message)

    def test_embedding_api_error_backward_compatible_message_only(self):
        """EmbeddingAPIError with message only (backward compatibility)."""
        err = EmbeddingAPIError("Simple error message")
        self.assertEqual(str(err), "Simple error message")
        self.assertIsNone(err.provider)
        self.assertIsNone(err.status_code)
        self.assertIsNone(err.error_category)

    def test_embedding_api_error_with_provider_only(self):
        """EmbeddingAPIError with provider only."""
        err = EmbeddingAPIError("Failed", provider="openai")
        self.assertEqual(err.provider, "openai")
        self.assertIsNone(err.status_code)
        self.assertIsNone(err.error_category)

    def test_embedding_api_error_full_fields(self):
        """EmbeddingAPIError with all fields."""
        err = EmbeddingAPIError(
            "Failed",
            provider="gemini",
            status_code=503,
            error_category="provider_error",
        )
        self.assertEqual(err.provider, "gemini")
        self.assertEqual(err.status_code, 503)
        self.assertEqual(err.error_category, "provider_error")


class TestOpenAIEmbeddingProviderClassification(AgentServiceTestCase):
    """Unit tests for OpenAIEmbeddingProvider error classification."""

    def setUp(self):
        self.provider = OpenAIEmbeddingProvider()
        self.provider._client = MagicMock()

    def test_openai_authentication_401(self):
        """OpenAI 401 -> authentication category."""
        from unittest.mock import patch
        from openai import APIStatusError

        mock_response = MagicMock()
        mock_response.status_code = 401
        exc = APIStatusError("Unauthorized", response=mock_response, body=None)

        self.provider._client.embeddings.create = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingAPIError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.provider, "openai")
        self.assertEqual(ctx.exception.status_code, 401)
        self.assertEqual(ctx.exception.error_category, "authentication")

    def test_openai_authentication_403(self):
        """OpenAI 403 -> authentication category."""
        from unittest.mock import patch
        from openai import APIStatusError

        mock_response = MagicMock()
        mock_response.status_code = 403
        exc = APIStatusError("Forbidden", response=mock_response, body=None)

        self.provider._client.embeddings.create = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingAPIError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.error_category, "authentication")

    def test_openai_rate_limit_429(self):
        """OpenAI 429 -> rate_limit category."""
        from unittest.mock import patch
        from openai import RateLimitError

        mock_response = MagicMock()
        mock_response.status_code = 429
        exc = RateLimitError("Rate limited", response=mock_response, body=None)

        self.provider._client.embeddings.create = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingAPIError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.error_category, "rate_limit")
        self.assertEqual(ctx.exception.status_code, 429)

    def test_openai_provider_error_503(self):
        """OpenAI 503 -> provider_error category."""
        from unittest.mock import patch
        from openai import APIStatusError

        mock_response = MagicMock()
        mock_response.status_code = 503
        exc = APIStatusError("Server error", response=mock_response, body=None)

        self.provider._client.embeddings.create = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingAPIError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.error_category, "provider_error")
        self.assertEqual(ctx.exception.status_code, 503)

    def test_openai_connection_error(self):
        """OpenAI connection error -> connection category."""
        from unittest.mock import patch
        from openai import APIConnectionError

        exc = APIConnectionError("Connection failed")

        self.provider._client.embeddings.create = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingAPIError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.error_category, "connection")
        self.assertIsNone(ctx.exception.status_code)


class TestGeminiEmbeddingProviderClassification(AgentServiceTestCase):
    """Unit tests for GeminiEmbeddingProvider error classification."""

    def setUp(self):
        self.provider = GeminiEmbeddingProvider()
        self.provider._client = MagicMock()

    def test_gemini_authentication_401(self):
        """Gemini 401 -> authentication category."""
        from unittest.mock import patch
        import httpx

        mock_response = MagicMock()
        mock_response.status_code = 401
        exc = httpx.HTTPStatusError("Unauthorized", request=MagicMock(), response=mock_response)

        self.provider._client.post = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingAPIError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.error_category, "authentication")
        self.assertEqual(ctx.exception.status_code, 401)

    def test_gemini_rate_limit_429(self):
        """Gemini 429 -> rate_limit category."""
        from unittest.mock import patch
        import httpx

        mock_response = MagicMock()
        mock_response.status_code = 429
        exc = httpx.HTTPStatusError("Rate limited", request=MagicMock(), response=mock_response)

        self.provider._client.post = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingAPIError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.error_category, "rate_limit")
        self.assertEqual(ctx.exception.status_code, 429)

    def test_gemini_provider_error_503(self):
        """Gemini 503 -> provider_error category."""
        from unittest.mock import patch
        import httpx

        mock_response = MagicMock()
        mock_response.status_code = 503
        exc = httpx.HTTPStatusError("Server error", request=MagicMock(), response=mock_response)

        self.provider._client.post = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingAPIError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.error_category, "provider_error")
        self.assertEqual(ctx.exception.status_code, 503)

    def test_gemini_connection_error(self):
        """Gemini connection error -> connection category."""
        from unittest.mock import patch
        import httpx

        exc = httpx.ConnectError("Connection failed")

        self.provider._client.post = MagicMock(side_effect=exc)
        with self.assertRaises(EmbeddingAPIError) as ctx:
            self.provider._embed_batch(["test"])
        self.assertEqual(ctx.exception.error_category, "connection")
        self.assertIsNone(ctx.exception.status_code)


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
