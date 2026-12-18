from django.conf import settings
from django.db import models


class AgentExecution(models.Model):
    """A single agent run tied to a conversation and requesting user."""

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        RUNNING = "running", "Running"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"
        EXPIRED = "expired", "Expired"

    conversation = models.ForeignKey(
        "conversations.Conversation",
        on_delete=models.CASCADE,
        related_name="agent_executions",
        help_text="The conversation this agent run belongs to.",
    )
    requesting_user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.PROTECT,
        related_name="agent_executions",
        help_text="The user who initiated the agent run.",
    )
    workspace = models.ForeignKey(
        "organizations.Workspace",
        on_delete=models.CASCADE,
        related_name="agent_executions",
        help_text="The workspace this agent run is scoped to.",
    )
    knowledge_base = models.ForeignKey(
        "knowledge.KnowledgeBase",
        on_delete=models.CASCADE,
        related_name="agent_executions",
        help_text="The knowledge base this agent run is scoped to.",
    )
    query_text = models.TextField(blank=False)
    status = models.CharField(
        max_length=20, choices=Status.choices, default=Status.PENDING
    )
    max_iterations = models.PositiveIntegerField(default=10)
    max_tool_calls = models.PositiveIntegerField(default=20)
    iterations_used = models.PositiveIntegerField(default=0)
    tool_calls_used = models.PositiveIntegerField(default=0)
    started_at = models.DateTimeField(auto_now_add=True)
    completed_at = models.DateTimeField(null=True, blank=True)
    final_answer = models.TextField(blank=True)
    error_category = models.CharField(max_length=50, blank=True)

    class Meta:
        ordering = ["-started_at"]
        verbose_name = "agent execution"
        verbose_name_plural = "agent executions"
        indexes = [
            models.Index(
                fields=["conversation", "-started_at"],
                name="agent_exec_conv_started_idx",
            ),
            models.Index(
                fields=["workspace", "-started_at"],
                name="agent_exec_ws_started_idx",
            ),
            models.Index(
                fields=["status", "-started_at"],
                name="agent_exec_status_started_idx",
            ),
        ]

    def __str__(self):
        return f"AgentExecution {self.id} ({self.status})"


class ToolCallRecord(models.Model):
    """A single tool call within an agent execution."""

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        COMPLETED = "completed", "Completed"
        FAILED = "failed", "Failed"
        REJECTED = "rejected", "Rejected"

    execution = models.ForeignKey(
        AgentExecution,
        on_delete=models.CASCADE,
        related_name="tool_call_records",
    )
    tool_name = models.CharField(max_length=100, blank=False)
    arguments = models.JSONField(blank=False, default=dict)
    status = models.CharField(
        max_length=20, choices=Status.choices, default=Status.PENDING
    )
    result = models.JSONField(blank=True, null=True)
    error_category = models.CharField(max_length=50, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["created_at"]
        verbose_name = "tool call record"
        verbose_name_plural = "tool call records"
        indexes = [
            models.Index(
                fields=["execution", "created_at"],
                name="tool_call_exec_created_idx",
            ),
            models.Index(
                fields=["tool_name", "status"],
                name="tool_call_tool_status_idx",
            ),
        ]

    def __str__(self):
        return f"ToolCall {self.tool_name} ({self.status})"


class AgentApproval(models.Model):
    """Human approval record for agent-proposed sensitive actions.

    Not used to execute any side-effecting tools in this phase. Demonstrates
    the approval lifecycle with a harmless mock action only.
    """

    class Status(models.TextChoices):
        PENDING = "pending", "Pending"
        APPROVED = "approved", "Approved"
        REJECTED = "rejected", "Rejected"
        EXPIRED = "expired", "Expired"

    execution = models.ForeignKey(
        AgentExecution,
        on_delete=models.CASCADE,
        related_name="approvals",
    )
    requesting_user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.PROTECT,
        related_name="agent_approvals_requested",
    )
    approving_user = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.PROTECT,
        related_name="agent_approvals_decided",
        null=True,
        blank=True,
    )
    workspace = models.ForeignKey(
        "organizations.Workspace",
        on_delete=models.CASCADE,
        related_name="agent_approvals",
    )
    conversation = models.ForeignKey(
        "conversations.Conversation",
        on_delete=models.CASCADE,
        related_name="agent_approvals",
    )
    action_type = models.CharField(max_length=100, blank=False)
    action_payload = models.JSONField(blank=False, default=dict)
    status = models.CharField(
        max_length=20, choices=Status.choices, default=Status.PENDING
    )
    created_at = models.DateTimeField(auto_now_add=True)
    decided_at = models.DateTimeField(null=True, blank=True)
    expires_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]
        verbose_name = "agent approval"
        verbose_name_plural = "agent approvals"
        indexes = [
            models.Index(
                fields=["execution", "status"],
                name="approval_exec_status_idx",
            ),
            models.Index(
                fields=["workspace", "-created_at"],
                name="approval_ws_created_idx",
            ),
        ]

    def __str__(self):
        return f"AgentApproval {self.id} ({self.status})"
