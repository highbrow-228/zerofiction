# Standard library imports
import uuid
from typing import Optional

# Third-party imports
from qdrant_client import QdrantClient, models

# Local imports
from common.config.qdrant import qdrant_settings
from ingestion.models import ContextChunk


# Payload fields the search filters on, with their index type
FILTERS = {
    "doc_name": models.PayloadSchemaType.KEYWORD,
    "organization": models.PayloadSchemaType.KEYWORD,
    "document_type": models.PayloadSchemaType.KEYWORD,
    "fiscal_year": models.PayloadSchemaType.INTEGER,
    "quarter": models.PayloadSchemaType.INTEGER,
    "kind": models.PayloadSchemaType.KEYWORD,
}


class ChunkStore:
    """The Qdrant collection that holds the chunks of all reports.

    A point is one chunk, its payload is the whole ContextChunk
    the point id comes from the report and the chunk's number in it
    so writing a report again overwrites its points
    """

    def __init__(self, client: Optional[QdrantClient] = None) -> None:
        self.client = client or QdrantClient(url=qdrant_settings.url)

    def ensure(self, size: int) -> None:
        """Creates the collection and its payload indexes if missing."""
        if self.client.collection_exists(qdrant_settings.collection):
            return

        self.client.create_collection(
            qdrant_settings.collection,
            vectors_config=models.VectorParams(
                size=size,
                distance=models.Distance.COSINE,
            ),
        )

        for field, schema in FILTERS.items():
            self.client.create_payload_index(
                qdrant_settings.collection,
                field,
                field_schema=schema,
            )

        # Qdrant ranks the points by BM25 over this text index
        # so hybrid search needs no second vector
        self.client.create_payload_index(
            qdrant_settings.collection,
            "embed_text",
            field_schema=models.TextIndexParams(
                type=models.TextIndexType.TEXT,
                tokenizer=models.TokenizerType.WORD,
                lowercase=True,
                scoring=True,
            ),
        )

    def replace(
        self,
        doc_name: str,
        chunks: list[ContextChunk],
        vectors: list[list[float]],
    ) -> None:
        """Writes the chunks of a report in place of its old ones."""
        ids = [
            str(uuid.uuid5(uuid.NAMESPACE_URL, f"{doc_name}:{number}"))
            for number in range(len(chunks))
        ]

        self.client.upload_points(
            qdrant_settings.collection,
            [
                models.PointStruct(
                    id=id_,
                    vector=vector,
                    payload=chunk.model_dump(mode="json"),
                )
                for id_, chunk, vector in zip(
                    ids, chunks, vectors, strict=True
                )
            ],
            wait=True,
        )

        # A report written again may have fewer chunks than before
        self.client.delete(
            qdrant_settings.collection,
            points_selector=models.Filter(
                must=[
                    models.FieldCondition(
                        key="doc_name",
                        match=models.MatchValue(value=doc_name),
                    )
                ],
                must_not=[models.HasIdCondition(has_id=ids)],
            ),
            wait=True,
        )
