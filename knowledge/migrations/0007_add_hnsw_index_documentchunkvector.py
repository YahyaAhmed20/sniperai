# Add HNSW index on DocumentChunkVector.embedding for cosine similarity search.
# Compatible with pgvector 0.5.1+ via pgvector.django.HnswIndex.
# Reverse is a no-op to avoid dropping indexes that may be in use.

from django.db import migrations
from pgvector.django import HnswIndex


class Migration(migrations.Migration):

    dependencies = [
        ("knowledge", "0006_documentchunkvector"),
    ]

    operations = [
        migrations.AddIndex(
            model_name="documentchunkvector",
            index=HnswIndex(
                fields=["embedding"],
                name="kb_dcv_emb_cosine_hnsw",
                opclasses=["vector_cosine_ops"],
                m=16,
                ef_construction=64,
            ),
        ),
    ]
