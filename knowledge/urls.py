from django.urls import path

from . import views

app_name = "knowledge"

urlpatterns = [
    path(
        "<slug:org_slug>/<slug:workspace_slug>/",
        views.knowledge_base_list,
        name="list",
    ),
    path(
        "<slug:org_slug>/<slug:workspace_slug>/create/",
        views.knowledge_base_create,
        name="create",
    ),
    path(
        "<slug:org_slug>/<slug:workspace_slug>/<slug:kb_slug>/upload/",
        views.document_upload,
        name="upload",
    ),
    path(
        "<slug:org_slug>/<slug:workspace_slug>/<slug:kb_slug>/download/<int:document_id>/",
        views.document_download,
        name="download",
    ),
    path(
        "<slug:org_slug>/<slug:workspace_slug>/<slug:kb_slug>/documents/<int:document_id>/",
        views.document_detail,
        name="document_detail",
    ),
    path(
        "<slug:org_slug>/<slug:workspace_slug>/<slug:kb_slug>/documents/<int:document_id>/delete/",
        views.document_delete,
        name="document_delete",
    ),
    path(
        "<slug:org_slug>/<slug:workspace_slug>/<slug:kb_slug>/documents/<int:document_id>/retry/",
        views.document_retry,
        name="document_retry",
    ),
    path(
        "<slug:org_slug>/<slug:workspace_slug>/<slug:kb_slug>/update/",
        views.knowledge_base_update,
        name="update",
    ),
    path(
        "<slug:org_slug>/<slug:workspace_slug>/<slug:kb_slug>/delete/",
        views.knowledge_base_delete,
        name="delete",
    ),
    path(
        "<slug:org_slug>/<slug:workspace_slug>/<slug:kb_slug>/",
        views.knowledge_base_detail,
        name="detail",
    ),
]
