"""CLI-скрипт для предварительной загрузки документов в Qdrant."""

import asyncio
import argparse
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.application.graph.workflow import close_graph_resources, get_gateway
from src.application.services.ingestion_service import IngestionService


async def main(recreate: bool) -> None:
    gateway = get_gateway()
    if recreate:
        await gateway.recreate_collection()
    service = IngestionService(gateway)
    loaded = await service.ingest()
    print(f"Ingestion завершен. Загружено чанков: {loaded}")
    await close_graph_resources()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Загрузка документов в Qdrant")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="Пересоздать коллекцию перед загрузкой документов",
    )
    args = parser.parse_args()
    asyncio.run(main(recreate=args.recreate))

