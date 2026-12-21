from django.urls import path

from . import views

app_name = "conversations"

urlpatterns = [
    path(
        "<slug:org_slug>/<slug:workspace_slug>/<slug:kb_slug>/conversations/",
        views.conversation_list_create,
        name="list_create",
    ),
    path(
        "<slug:org_slug>/<slug:workspace_slug>/<slug:kb_slug>/conversations/<int:conversation_id>/",
        views.conversation_detail_send,
        name="detail_send",
    ),
    path(
        "<slug:org_slug>/<slug:workspace_slug>/<slug:kb_slug>/conversations/<int:conversation_id>/archive/",
        views.conversation_archive,
        name="archive",
    ),
    path(
        "<slug:org_slug>/<slug:workspace_slug>/<slug:kb_slug>/conversations/<int:conversation_id>/delete/",
        views.conversation_delete,
        name="delete",
    ),
    path(
        "<slug:org_slug>/<slug:workspace_slug>/<slug:kb_slug>/chat/",
        views.chat_interface,
        name="chat",
    ),
]
