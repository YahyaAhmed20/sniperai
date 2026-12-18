from django.contrib import admin

from .models import AgentApproval, AgentExecution, ToolCallRecord


@admin.register(AgentExecution)
class AgentExecutionAdmin(admin.ModelAdmin):
    list_display = ("id", "status", "workspace", "knowledge_base", "started_at")
    list_filter = ("status", "workspace", "knowledge_base")
    search_fields = ("query_text", "final_answer")
    readonly_fields = ("started_at", "completed_at")


@admin.register(ToolCallRecord)
class ToolCallRecordAdmin(admin.ModelAdmin):
    list_display = ("id", "execution", "tool_name", "status", "created_at")
    list_filter = ("status", "tool_name")
    search_fields = ("tool_name", "error_category")


@admin.register(AgentApproval)
class AgentApprovalAdmin(admin.ModelAdmin):
    list_display = (
        "id",
        "status",
        "execution",
        "action_type",
        "created_at",
        "decided_at",
    )
    list_filter = ("status", "action_type")
    search_fields = ("action_type",)
