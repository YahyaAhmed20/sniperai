import os

from django import forms
from django.core.exceptions import ValidationError

from .models import KnowledgeBase

ALLOWED_DOCUMENT_EXTENSIONS = {".pdf", ".txt", ".md"}
MAX_DOCUMENT_SIZE = 10 * 1024 * 1024  # 10 MB


class KnowledgeBaseForm(forms.Form):
    name = forms.CharField(max_length=255, required=True)
    slug = forms.SlugField(max_length=255, required=True)
    description = forms.CharField(required=False, widget=forms.Textarea)

    def __init__(self, *args, workspace=None, **kwargs):
        self.workspace = workspace
        super().__init__(*args, **kwargs)

    def clean_name(self):
        name = (self.cleaned_data.get("name") or "").strip()
        if not name:
            raise ValidationError("Name is required.")
        return name

    def clean_slug(self):
        slug = (self.cleaned_data.get("slug") or "").strip()
        if self.workspace is None:
            raise ValidationError("Workspace is required.")
        if not slug:
            raise ValidationError("Slug is required.")
        if KnowledgeBase.objects.filter(workspace=self.workspace, slug=slug).exists():
            raise ValidationError(
                "A knowledge base with this slug already exists in this workspace."
            )
        return slug

    def clean_description(self):
        return (self.cleaned_data.get("description") or "").strip()


class DocumentUploadForm(forms.Form):
    file = forms.FileField(required=True)

    def clean_file(self):
        uploaded_file = self.cleaned_data["file"]

        # Reject empty files
        if uploaded_file.size == 0:
            raise ValidationError("Empty files are not allowed.")

        # Validate extension (not browser MIME type)
        _, ext = os.path.splitext(uploaded_file.name)
        ext = ext.lower()
        if ext not in ALLOWED_DOCUMENT_EXTENSIONS:
            raise ValidationError(
                f"Unsupported file extension '{ext}'. "
                f"Allowed extensions: {', '.join(sorted(ALLOWED_DOCUMENT_EXTENSIONS))}."
            )

        # Validate maximum size
        if uploaded_file.size > MAX_DOCUMENT_SIZE:
            raise ValidationError("File exceeds maximum size of 10 MB.")

        return uploaded_file
