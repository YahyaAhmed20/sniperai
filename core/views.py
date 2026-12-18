from django.apps import apps
from django.contrib.auth.decorators import login_required
from django.db.models import Count
from django.shortcuts import render
from django.urls import reverse

from organizations.services import workspace_content_queryset


def home(request):
    """Render the AI Knowledge Assistant homepage."""
    return render(request, 'core/home.html')


@login_required
def dashboard(request):
    """Render the AI Knowledge Assistant dashboard with real metrics.

    Phase 2: Displays real statistics from existing models, scoped to the
    current user's accessible workspaces. Gracefully degrades when
    knowledge/conversations/agents apps are not available (e.g. isolated
    SQLite test settings that exclude them), showing unavailable states
    instead of fabricated data.

    Every count respects organization/workspace isolation via
    workspace_content_queryset().
    """
    user = request.user
    accessible_workspaces = workspace_content_queryset(user)

    # First accessible workspace/KB for real navigation links (no href="#").
    first_workspace = accessible_workspaces.select_related("organization").first()
    first_kb = None
    if first_workspace is not None and apps.is_installed("knowledge"):
        try:
            from knowledge.models import KnowledgeBase
            first_kb = (
                KnowledgeBase.objects.filter(
                    workspace=first_workspace, is_active=True
                )
                .order_by("name")
                .first()
            )
        except Exception:
            first_kb = None

    metrics = {}

    # Workspaces (always available via organizations app).
    metrics["workspaces_count"] = accessible_workspaces.count()

    # Knowledge bases.
    if apps.is_installed("knowledge"):
        try:
            from knowledge.models import KnowledgeBase
            kbs_qs = KnowledgeBase.objects.filter(
                workspace__in=accessible_workspaces,
                is_active=True,
            ).select_related("workspace", "workspace__organization")
            metrics["knowledge_bases_count"] = kbs_qs.count()
            metrics["knowledge_bases"] = kbs_qs.order_by("-created_at")[:5]
        except Exception:
            metrics["knowledge_bases_count"] = None
            metrics["knowledge_bases"] = []
    else:
        metrics["knowledge_bases_count"] = None
        metrics["knowledge_bases"] = []

    # Documents.
    if apps.is_installed("knowledge"):
        try:
            from knowledge.models import Document
            docs_qs = Document.objects.filter(
                knowledge_base__workspace__in=accessible_workspaces,
            ).select_related(
                "knowledge_base",
                "knowledge_base__workspace",
                "knowledge_base__workspace__organization",
                "uploaded_by",
            )
            metrics["documents_count"] = docs_qs.count()
            metrics["documents_by_status"] = list(
                docs_qs.values("status").annotate(count=Count("id"))
            )
            metrics["recent_documents"] = docs_qs.order_by("-created_at")[:5]
        except Exception:
            metrics["documents_count"] = None
            metrics["documents_by_status"] = []
            metrics["recent_documents"] = []
    else:
        metrics["documents_count"] = None
        metrics["documents_by_status"] = []
        metrics["recent_documents"] = []

    # Conversations.
    if apps.is_installed("conversations"):
        try:
            from conversations.models import Conversation
            convs_qs = Conversation.objects.filter(
                workspace__in=accessible_workspaces,
            ).select_related("knowledge_base", "workspace", "created_by")
            metrics["conversations_count"] = convs_qs.count()
            metrics["recent_conversations"] = convs_qs.order_by("-updated_at")[:5]
        except Exception:
            metrics["conversations_count"] = None
            metrics["recent_conversations"] = []
    else:
        metrics["conversations_count"] = None
        metrics["recent_conversations"] = []

    # Agent executions.
    if apps.is_installed("agents"):
        try:
            from agents.models import AgentExecution
            agents_qs = AgentExecution.objects.filter(
                workspace__in=accessible_workspaces,
            ).select_related("conversation", "requesting_user", "workspace")
            metrics["agents_count"] = agents_qs.count()
            metrics["recent_agent_executions"] = agents_qs.order_by("-started_at")[:5]
        except Exception:
            metrics["agents_count"] = None
            metrics["recent_agent_executions"] = []
    else:
        metrics["agents_count"] = None
        metrics["recent_agent_executions"] = []

    # Pending approvals.
    if apps.is_installed("agents"):
        try:
            from agents.models import AgentApproval
            approvals_qs = AgentApproval.objects.filter(
                status="pending",
                workspace__in=accessible_workspaces,
            ).select_related("execution", "requesting_user", "workspace", "conversation")
            metrics["pending_approvals_count"] = approvals_qs.count()
            metrics["pending_approvals"] = approvals_qs.order_by("-created_at")[:5]
        except Exception:
            metrics["pending_approvals_count"] = None
            metrics["pending_approvals"] = []
    else:
        metrics["pending_approvals_count"] = None
        metrics["pending_approvals"] = []

    # Navigation targets: real URLs where a workspace/KB exists, otherwise None.
    nav = {
        "knowledge_base_url": None,
        "documents_url": None,
        "conversations_url": None,
        "agents_url": None,
        "approvals_url": None,
    }

    if first_workspace is not None:
        try:
            nav["knowledge_base_url"] = reverse(
                "knowledge:list",
                kwargs={
                    "org_slug": first_workspace.organization.slug,
                    "workspace_slug": first_workspace.slug,
                },
            )
        except Exception:
            pass

    if first_kb is not None and first_workspace is not None:
        common_kwargs = {
            "org_slug": first_workspace.organization.slug,
            "workspace_slug": first_workspace.slug,
            "kb_slug": first_kb.slug,
        }
        try:
            nav["documents_url"] = reverse("knowledge:detail", kwargs=common_kwargs)
        except Exception:
            pass
        try:
            nav["conversations_url"] = reverse("conversations:chat", kwargs=common_kwargs)
        except Exception:
            pass
        try:
            nav["agents_url"] = reverse("agents:agent_tools", kwargs=common_kwargs)
        except Exception:
            pass

    # Build unified recent activity feed.
    recent_activity = []

    for doc in metrics.get("recent_documents", []):
        recent_activity.append({
            "type": "document",
            "label": "Document uploaded",
            "title": doc.original_filename,
            "subtitle": "{} \u2022 {}".format(
                doc.knowledge_base.name, doc.knowledge_base.workspace.slug
            ),
            "status": doc.status,
            "created_at": doc.created_at,
            "icon": "file-earmark-text",
        })

    for conv in metrics.get("recent_conversations", []):
        recent_activity.append({
            "type": "conversation",
            "label": "Conversation updated",
            "title": conv.title,
            "subtitle": "{} \u2022 {}".format(
                conv.knowledge_base.name, conv.workspace.slug
            ),
            "status": "archived" if conv.is_archived else "active",
            "created_at": conv.updated_at,
            "icon": "chat-right-text",
        })

    for execution in metrics.get("recent_agent_executions", []):
        recent_activity.append({
            "type": "agent",
            "label": "Agent execution",
            "title": execution.query_text[:60],
            "subtitle": "{} \u2022 {}".format(
                execution.knowledge_base.name, execution.workspace.slug
            ),
            "status": execution.status,
            "created_at": execution.started_at,
            "icon": "robot",
        })

    for approval in metrics.get("pending_approvals", []):
        recent_activity.append({
            "type": "approval",
            "label": "Pending approval",
            "title": approval.action_type,
            "subtitle": "{} \u2022 {}".format(
                approval.workspace.organization.slug, approval.workspace.slug
            ),
            "status": approval.status,
            "created_at": approval.created_at,
            "icon": "hourglass-split",
        })

    recent_activity.sort(key=lambda item: item["created_at"], reverse=True)
    recent_activity = recent_activity[:10]

    context = {
        "dashboard": True,
        "user": user,
        "accessible_workspaces": accessible_workspaces,
        "first_workspace": first_workspace,
        "first_kb": first_kb,
        "metrics": metrics,
        "nav": nav,
        "recent_activity": recent_activity,
    }

    return render(request, "core/dashboard.html", context)
