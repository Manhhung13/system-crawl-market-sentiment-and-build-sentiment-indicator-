"""Build entity_aspects and model_input from article_entities."""
from __future__ import annotations

import argparse
import logging

from src.nlp.aspect_extractor import extract_aspects
from src.nlp.sentiment_input_builder import build_model_input
from src.storage.db import (
    fetch_article_entities_without_aspects,
    upsert_entity_aspects,
)
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


def build_aspects_for_entities(limit: int | None = None) -> int:
    """Extract aspects and upsert entity_aspects."""
    entities = fetch_article_entities_without_aspects(limit=limit)

    logger.info("Loaded article_entities_without_aspects=%s", len(entities))

    aspect_rows: list[dict] = []

    for entity in entities:
        aspects = extract_aspects(entity["context"],max_aspects=2,allow_general=True)

        for aspect_result in aspects:
            model_input = build_model_input(
                ticker=entity["ticker"],
                aspect=aspect_result.aspect,
                context=entity["context"],
            )

            aspect_rows.append(
                {
                    "entity_id": entity["id"],
                    "aspect": aspect_result.aspect,
                    "aspect_keywords": aspect_result.keywords,
                    "model_input": model_input,
                }
            )

    saved = upsert_entity_aspects(aspect_rows)

    logger.info(
        "Build entity_aspects complete entities=%s aspects_saved=%s",
        len(entities),
        saved,
    )

    return saved


def main() -> None:
    setup_logging()

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    build_aspects_for_entities(limit=args.limit)


if __name__ == "__main__":
    main()