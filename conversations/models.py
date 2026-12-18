"""
Conversation and Message models for the AI Knowledge Assistant.

Conversations are tenant-scoped through Workspace → Organization and
KnowledgeBase. Messages belong to a conversation and preserve chronological
order. No API keys, provider secrets, or raw exception details are stored.
"""

from __future__ import annotations

from django.conf import settings
from django.core.exceptions import ValidationError
from django.db import models


class Conversation(models.Model):
    """A chat conversation scoped to one workspace and one knowledge base."""

    workspace = models.ForeignKey(
        "organizations.Workspace",
        on_delete=models.CASCADE,
        related_name="conversations",
        help_text="The workspace this conversation belongs to.",
    )
    knowledge_base = models.ForeignKey(
        "knowledge.KnowledgeBase",
        on_delete=models.CASCADE,
        related_name="conversations",
        help_text="The knowledge base searched during this conversation.",
    )
    created_by = models.ForeignKey(
        settings.AUTH_USER_MODEL,
        on_delete=models.PROTECT,
        related_name="conversations_created",
        help_text="The user who created this conversation.",
    )
    title = models.CharField(max_length=255, blank=False)
    is_archived = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)
    updated_at = models.DateTimeField(auto_now=True)

    class Meta:
        ordering = ["-updated_at"]
        verbose_name = "conversation"
        verbose_name_plural = "conversations"
        indexes = [
            models.Index(
                fields=["workspace", "-updated_at"],
                name="conv_workspace_updated_idx",
            ),
            models.Index(
                fields=["knowledge_base", "-updated_at"],
                name="conv_kb_updated_idx",
            ),
        ]
        constraints = [
            models.CheckConstraint(
                check=models.Q(title__gt=""),
                name="conversation_title_not_empty",
            ),
        ]

    def __str__(self):
        return f"{self.title} ({self.workspace.slug}/{self.knowledge_base.slug})"

    def clean(self):
        """Validate knowledge base/workspace consistency and immutability."""
        super().clean()

        # KnowledgeBase must belong to the same workspace.
        if self.knowledge_base_id and self.workspace_id:
            if self.knowledge_base.workspace_id != self.workspace_id:
                raise ValidationError(
                    {
                        "knowledge_base": (
                            "KnowledgeBase must belong to the same workspace."
                        )
                    }
                )

        # On updates, workspace and knowledge_base are immutable once messages exist.
        if self.pk is not None and self.messages.exists():
            try:
                existing = Conversation.objects.only(
                    "workspace_id", "knowledge_base_id"
                ).get(pk=self.pk)
            except Conversation.DoesNotExist:
                pass
            else:
                if existing.workspace_id != self.workspace_id:
                    raise ValidationError(
                        {
                            "workspace": (
                                "Workspace cannot be changed after a "
                                "conversation has messages."
                            )
                        }
                    )
                if existing.knowledge_base_id != self.knowledge_base_id:
                    raise ValidationError(
                        {
                            "knowledge_base": (
                                "Knowledge base cannot be changed after a "
                                "conversation has messages."
                            )
                        }
                    )

    def save(self, *args, **kwargs):
        self.full_clean()
        super().save(*args, **kwargs)


class Message(models.Model):
    """A single message within a conversation.

    Roles are 'user' (client-submitted) or 'assistant' (system-generated).
    Clients must never be able to submit assistant messages directly — this
    is enforced at the service and API layers.
    """

    class Role(models.TextChoices):
        USER = "user", "User"
        ASSISTANT = "assistant", "Assistant"

    conversation = models.ForeignKey(
        Conversation,
        on_delete=models.CASCADE,
        related_name="messages",
    )
    role = models.CharField(max_length=20, choices=Role.choices)
    content = models.TextField(blank=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["created_at", "id"]
        verbose_name = "message"
        verbose_name_plural = "messages"
        indexes = [
            models.Index(
                fields=["conversation", "created_at"],
                name="msg_conversation_created_idx",
            ),
        ]

    def __str__(self):
        return f"{self.role}: {self.content[:50]}"
