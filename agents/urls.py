from django.urls import path

from . import views

app_name = "agents"

urlpatterns = [
    path(
        "<slug:org_slug>/<slug:workspace_slug>/<slug:kb_slug>/conversations/<int:conversation_id>/agent/run/",
        views.agent_run,
        name="agent_run",
    ),
    path(
        "<slug:org_slug>/<slug:workspace_slug>/conversations/<int:conversation_id>/agent/approvals/<int:approval_id>/decide/",
        views.approval_decide,
        name="approval_decide",
    ),
    path(
        "<slug:org_slug>/<slug:workspace_slug>/<slug:kb_slug>/tools/",
        views.agent_tools,
        name="agent_tools",
    ),
]
