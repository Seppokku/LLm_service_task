from uuid import UUID

from src.infrastructure.vector_db.qdrant_gateway import QdrantGateway


def test_qdrant_point_id_is_deterministic_uuid() -> None:
    first = QdrantGateway._to_qdrant_point_id("doc-1")
    second = QdrantGateway._to_qdrant_point_id("doc-1")

    assert first == second
    assert str(UUID(first)) == first


def test_qdrant_point_id_differs_for_different_documents() -> None:
    first = QdrantGateway._to_qdrant_point_id("doc-1")
    second = QdrantGateway._to_qdrant_point_id("doc-2")

    assert first != second

