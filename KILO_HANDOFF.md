# KILO Handoff — Agent Mode Knowledge Base Retrieval

## Status: In Progress — Not Ready for Production Deployment

## Completed

### Deterministic Automatic KB Retrieval (`agents/services.py`)
- `run_agent()` now performs Knowledge Base retrieval **before** the LLM loop, via application orchestration — not dependent on the LLM issuing a `search_knowledge_base` TOOL_CALL.
- Retrieval uses the conversation's `knowledge_base` and `actor` exclusively; no model-supplied KB ID is accepted.
- `semantic_search()` is called with `query_text`, `knowledge_base`, `actor`, `embedding_provider`, `limit=5`.
- Existing permission checks (`can_access_workspace_content` via `_get_authorized_conversation` / `_verify_write_access`) remain in place.

### Bounded Retrieved Context (`agents/services.py`)
- `DEFAULT_MAX_RETRIEVED_CONTEXT_CHARS = 2000` constant added.
- Context built chunk-by-chunk; stops before exceeding limit.
- If truncated, appends `"... [context truncated to 2000 characters]"` indicator — LLM knows data was cut, not silently missing.
- Full chunk content (document filename, chunk index, content, similarity) passed to LLM in system prompt — not reduced to 200-char summary.

### Retrieval Failure Handling (`agents/services.py`)
- `SemanticSearchError`, `PermissionDenied`, and general exceptions caught; `retrieval_error` set accordingly.
- Retrieval failure communicated to LLM in user prompt: *"Knowledge base retrieval failed: the system was unable to search indexed documents. Answer from your own knowledge without claiming document-based facts."*
- `ToolCallRecord` created with `tool_name="automatic_retrieval"` (not counted against `tool_calls_used` or `iterations_used`).
- `ToolCallRecord.objects.create()` wrapped in try/except — DB errors set execution to `FAILED` with `error_category="retrieval_record_failed"`, never left in `RUNNING`.
- Failed retrieval status recorded in `tool_call_summaries` for audit.

### System Prompt Update (`agents/services.py`)
- `_build_agent_system_prompt()` now accepts `retrieved_context` parameter.
- Old mandatory-search instruction ("ALWAYS search first using search_knowledge_base") removed.
- Context section included when `retrieved_context` is non-empty.

### Tests (`agents/tests.py`)
- `_InspectingFakeLLMProvider` updated: no longer asserts old mandatory-search instruction; asserts retrieved context presence; supports `return_tool_call` for follow-up tool call tests.
- `test_agent_system_prompt_no_mandatory_search_instruction` — old instruction text removed.
- `test_agent_system_prompt_includes_retrieved_context` — context appears in system prompt.
- `test_agent_system_prompt_empty_context` — empty context handled.
- `test_agent_run_document_question_retrieves_without_tool_call` — CV question answered from automatic retrieval, no LLM tool call, `max_iterations=1`.
- `test_agent_run_document_question_triggers_followup_tool` — LLM can issue follow-up tool calls after automatic retrieval.
- `test_agent_run_general_question_no_chunks` — general question works with empty KB, no KB content invented.
- `test_agent_run_max_iterations_one_completes` — `max_iterations=1` completes successfully.
- `test_agent_run_cross_tenant_no_leakage` — cross-tenant access denied.
- `TestAgentRetrievalRegression` (3 new tests):
  - `test_retrieval_failure_communicated_to_llm` — `retrieval_error` passed to `_ask_llm`.
  - `test_retrieved_context_truncation_indicator` — truncation indicator present.
  - `test_retrieval_db_error_does_not_leave_stuck_execution` — DB error sets execution to `FAILED`.

## Tested (Local Checks Only)

| Check | Result |
|-------|--------|
| `python manage.py check` | Passes (0 silenced issues) |
| `py_compile agents/services.py` | OK |
| `py_compile agents/tests.py` | OK |
| `git diff --check` | Clean (only LF/CRLF warnings) |

## Not Executed

| Item | Reason |
|------|--------|
| Full Django tests | Blocked — SQLite test database creation fails with `sqlite3.OperationalError: near "WITH": syntax error` (PostgreSQL-specific migration). Requires PostgreSQL in CI/production. |
| Production deployment | Not performed. |
| Migrations | Not run (prohibited). |
| Commit / Push | Not performed (uncommitted changes only). |
| Railway configuration changes | Not performed. |

## Next Milestone

**Full Django test suite execution on isolated PostgreSQL**

### Exact Implementation Task

Run the complete test suite for the `agents` app against a PostgreSQL test database:

```bash
DATABASE_URL="postgresql://<user>:<password>@<host>:<port>/<test_db>" \
python manage.py test agents
```

This must verify all tests pass, including:
- `TestAgentExecution` (15 tests)
- `TestAgentRetrievalRegression` (3 new tests)
- `TestApprovalLifecycle`
- `TestAgentAPI`
- `TestToolRegistry`
- `TestReadOnlyTools`

If all pass, the implementation is ready for production deployment review.

## Files Changed (Uncommitted)

- `agents/services.py` (+187, -37)
- `agents/tests.py` (+409, -122)
- `terraform/main.tf` (+~60, 0) — ECR repository resource with lifecycle policy
- `terraform/outputs.tf` (+10, 0) — ECR repository URL and name outputs (fixed conditional reference to use length() check)
- `terraform/variables.tf` (+70, 0) — ECR variables (create_ecr, ecr_repository_name, ecr_tag_mutability, ecr_image_scan_on_push, ecr_lifecycle_*)
- `.github/workflows/ci.yml` (+~90, 0) — CI/CD: Docker build + ECR push, Trufflehog secret scan, pip-audit dependency scan

## Completed Milestones

### M1: Agent Mode Deterministic KB Retrieval — COMPLETED
- Application-orchestrated retrieval before LLM loop
- Bounded retrieved context with truncation indicator
- Retrieval failure handling and LLM user prompt communication
- ToolCallRecord audit with exception safety
- Mandatory-search system prompt removed

### M2: Cloud & DevOps — ECR + Terraform — COMPLETED (local only)
- `aws_ecr_repository` resource added to `terraform/main.tf`
- `image_tag_mutability` set to `IMMUTABLE` by default
- Image scanning on push enabled by default
- Lifecycle policy with two rules: expire by image count and expire by age
- ECR repository URL and name outputs added to `terraform/outputs.tf`
- ECR variables added to `terraform/variables.tf` (create_ecr, ecr_repository_name, ecr_tag_mutability, ecr_image_scan_on_push, ecr_lifecycle_max_image_age_days, ecr_lifecycle_max_image_count, ecr_lifecycle_tag_status)

### M2 Review Fixes — COMPLETED
- Fixed conditional reference in `terraform/outputs.tf`: ECR outputs now use `length(aws_ecr_repository.app) > 0 ? ... : null` instead of `var.create_ecr ? ... : null` to avoid index-out-of-range error when `create_ecr = false`
- Fixed alignment in `terraform/main.tf`: `image_tag_mutability` and `scan_on_push` now properly aligned with `terraform fmt` conventions

### M3: Cloud & DevOps — GitHub Actions CI/CD + ECR — COMPLETED (local only)
- `.github/workflows/ci.yml` extended with:
  - Docker image build with commit-SHA tag (`${{ github.sha }}`)
  - Amazon ECR login using `aws-actions/amazon-ecr-login@v2` (secrets: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION)
  - Docker image push to ECR using immutable commit-SHA tag (`${ECR_REPOSITORY_URL}:${IMAGE_TAG}`)
  - TruffleHog secret scanning (`trufflesecurity/trufflehog@main`)
  - pip-audit dependency scanning
  - Deployment explicitly disabled (no deploy steps)
  - Docker push job gated on test, secret-scan, and dependency-scan passing
  - Push only runs on `push` events (not pull_request)

### M3: Cloud & DevOps — GitHub Actions CI/CD + ECR — COMPLETED (local only)
- `.github/workflows/ci.yml` extended with:
  - Docker image build with commit-SHA tag (`${{ github.sha }}`)
  - Amazon ECR login using `aws-actions/amazon-ecr-login@v2` (secrets: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION)
  - Docker image push to ECR using immutable commit-SHA tag (`${ECR_REPOSITORY_URL}:${IMAGE_TAG}`)
  - TruffleHog secret scanning (`trufflesecurity/trufflehog@main`)
  - pip-audit dependency scanning
  - Deployment explicitly disabled (no deploy steps)
  - Docker push job gated on test, secret-scan, and dependency-scan passing
  - Push only runs on `push` events (not pull_request)

### M4: Agent Mode Diagnostic Logging for Retrieval Failures — COMPLETED (local only)
- `agents/services.py`: `_ask_llm`/`run_agent` automatic retrieval exception handlers now log safe diagnostics:
  - `SemanticSearchError` → logs `failure_category=retrieval_failed`, `exception_class=SemanticSearchError`
  - `PermissionDenied` → logs `failure_category=permission_denied`, `exception_class=PermissionDenied`
  - Generic `Exception` → logs `failure_category=retrieval_failed`, `exception_class=<class name>`
  - Exception message (`str(exc)`) is NEVER logged — prevents API keys/secrets leakage
- `agents/tests.py` — Added 4 new tests:
  - `test_retrieval_failure_logs_exception_class_safely` — SemanticSearchError logged with class but not message
  - `test_permission_denied_logs_exception_class_safely` — PermissionDenied logged with class but not message
  - `test_unexpected_exception_logs_class_name_safely` — Generic exception logged with class name but not message
  - `test_no_logging_when_retrieval_succeeds` — No error logging on successful retrieval

## Next Milestone

**Full Django test suite execution on isolated PostgreSQL**

### Exact Implementation Task

Run the complete test suite for the `agents` app against a PostgreSQL test database:

```bash
DATABASE_URL="postgresql://<user>:<password>@<host>:<port>/<test_db>" \
python manage.py test agents
```

This must verify all tests pass, including:
- `TestAgentExecution` (15 tests)
- `TestAgentRetrievalRegression` (3 new tests)
- `TestAgentRetrievalLogging` (4 new diagnostic logging tests)
- `TestApprovalLifecycle`
- `TestAgentAPI`
- `TestToolRegistry`
- `TestReadOnlyTools`

If all pass, the implementation is ready for production deployment review.

## Not Executed

| Item | Reason |
|------|--------|
| Full Django tests | Blocked — SQLite test database creation fails with `sqlite3.OperationalError: near "WITH": syntax error` (PostgreSQL-specific migration). Requires PostgreSQL in CI/production. |
| Production deployment | Not performed. |
| Migrations | Not run (prohibited). |
| Commit / Push | Not performed (uncommitted changes only). |
| Railway configuration changes | Not performed. |
| Terraform plan/apply | Not run (prohibited — no AWS credentials or API access). |
| CI/CD workflow execution | Not run (requires GitHub Secrets: AWS_ACCESS_KEY_ID, AWS_SECRET_ACCESS_KEY, AWS_REGION, ECR_REPOSITORY_URL). |

## Files Changed (Uncommitted)

- `agents/services.py` (+~15, 0) — Safe diagnostic logging in retrieval exception handlers
- `agents/tests.py` (+~100, 0) — 4 new diagnostic logging tests
- `KILO_HANDOFF.md` — Updated with M4 milestone details