# Enable pgvector extension on Railway PostgreSQL.
# Reverse is intentionally a no-op: never DROP EXTENSION automatically,
# as other tables may depend on the extension.

from django.db import migrations
from pgvector.django import VectorExtension


class SafeVectorExtension(VectorExtension):
    """Create pgvector extension without a destructive reverse.

    The default ``CreateExtension.database_backwards`` runs
    ``DROP EXTENSION IF EXISTS``, which could remove an extension still
    used by other tables. This subclass makes the reverse a no-op so the
    extension is never automatically dropped.
    """

    def database_backwards(self, app_label, schema_editor, from_state, to_state):
        # Intentional no-op: never drop the pgvector extension on reverse.
        pass


class Migration(migrations.Migration):

    dependencies = [
        ("knowledge", "0004_documentindexrun_embedding_completed_at_and_more"),
    ]

    operations = [
        SafeVectorExtension(),
    ]
