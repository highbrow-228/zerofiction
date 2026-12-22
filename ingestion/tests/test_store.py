# Third-party imports
from qdrant_client import QdrantClient

# Local imports
from common.config import qdrant_settings
from ingestion.indexing.store import ChunkStore
from ingestion.models import BlockKind, ContextChunk


def chunks(doc_name: str, count: int) -> list[ContextChunk]:
    return [
        ContextChunk(
            doc_name=doc_name,
            page=number,
            section=None,
            kind=BlockKind.TEXT,
            text=f"text {number}",
            organization="3M",
            document_type="10-K annual report",
            fiscal_year=2018,
            context="[Note] topics",
            embed_text=f"3M\n\n[Note] topics\n\ntext {number}",
        )
        for number in range(count)
    ]


def vectors(count: int) -> list[list[float]]:
    return [[1.0, float(number), 0.0, 0.0] for number in range(count)]


def test_report_written_again_replaces_its_points() -> None:
    store = ChunkStore(QdrantClient(":memory:"))
    store.ensure(size=4)
    store.replace("a", chunks("a", 3), vectors(3))
    store.replace("b", chunks("b", 2), vectors(2))

    # Fewer chunks than before, the extra old point goes
    store.replace("a", chunks("a", 1), vectors(1))

    points, _ = store.client.scroll(qdrant_settings.collection, limit=10)
    names = sorted(point.payload["doc_name"] for point in points)
    assert names == ["a", "b", "b"]
    assert {point.payload["fiscal_year"] for point in points} == {2018}
