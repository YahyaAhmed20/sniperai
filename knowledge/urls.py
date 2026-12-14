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
        "<slug:org_slug>/<slug:workspace_slug>/<slug:kb_slug>/",
        views.knowledge_base_detail,
        name="detail",
    ),
]
