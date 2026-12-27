# Third-party imports
from qdrant_client import QdrantClient

# Local imports
from common.config.qdrant import qdrant_settings
from ingestion.enums import BlockKind
from ingestion.indexing.store import ChunkStore
from ingestion.models import ContextChunk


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


def test_report_written_again_has_its_new_chunks() -> None:
    store = ChunkStore(QdrantClient(":memory:"))
    store.ensure(size=4)
    store.replace("a", chunks("a", 1), vectors(1))
    [restated] = chunks("a", 1)
    restated.text = "Net sales, restated"

    store.replace("a", [restated], vectors(1))

    [point], _ = store.client.scroll(qdrant_settings.collection, limit=10)
    assert point.payload == {
        "doc_name": "a",
        "page": 0,
        "section": None,
        "kind": "text",
        "text": "Net sales, restated",
        "organization": "3M",
        "document_type": "10-K annual report",
        "fiscal_year": 2018,
        "quarter": None,
        "context": "[Note] topics",
        "embed_text": "3M\n\n[Note] topics\n\ntext 0",
    }


def test_report_without_chunks_leaves_no_old_points() -> None:
    store = ChunkStore(QdrantClient(":memory:"))
    store.ensure(size=4)
    store.replace("a", chunks("a", 2), vectors(2))
    store.replace("b", chunks("b", 1), vectors(1))

    store.replace("a", [], [])

    points, _ = store.client.scroll(qdrant_settings.collection, limit=10)
    assert [point.payload["doc_name"] for point in points] == ["b"]


def test_second_run_keeps_the_collection() -> None:
    client = QdrantClient(":memory:")
    store = ChunkStore(client)
    store.ensure(size=4)
    store.replace("a", chunks("a", 2), vectors(2))

    ChunkStore(client).ensure(size=4)

    assert client.count(qdrant_settings.collection).count == 2
