"""Build article_entities from relevant articles."""
from __future__ import annotations

import argparse
import logging

from src.nlp.context_builder import build_entity_contexts
from src.nlp.entity_linker import find_entities_in_sentences, make_alias_records
from src.nlp.sentence_splitter import build_full_text, split_sentences
from src.storage.db import (
    fetch_relevant_articles,
    fetch_ticker_aliases,
    upsert_article_entities,
)
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


def _to_ticker_set(value) -> set[str] | None:
    """Convert PostgreSQL text[] or None to set[str]."""
    if not value:
        return None

    if isinstance(value, list):
        return {str(x).upper() for x in value if x}

    if isinstance(value, tuple):
        return {str(x).upper() for x in value if x}

    if isinstance(value, str):
        cleaned = value.strip("{}")
        if not cleaned:
            return None
        return {x.strip().upper() for x in cleaned.split(",") if x.strip()}

    return None


def build_entities_for_articles(limit: int | None = None, window: int = 1) -> int:
    """Build and upsert article_entities."""
    articles = fetch_relevant_articles(limit=limit)
    alias_rows = fetch_ticker_aliases()
    aliases = make_alias_records(alias_rows)

    logger.info("Loaded articles=%s aliases=%s", len(articles), len(aliases))

    total_entities = 0

    for article in articles:
        article_id = article["article_id"]

        full_text = build_full_text(
            article.get("title"),
            article.get("sapo"),
            article.get("content"),
        )

        sentences = split_sentences(full_text)

        if not sentences:
            continue

        # Use detected_tickers as a narrowing hint.
        # If None, scan all aliases.
        restrict_tickers = _to_ticker_set(article.get("detected_tickers"))

        mentions = find_entities_in_sentences(
            sentences=sentences,
            aliases=aliases,
            restrict_tickers=restrict_tickers,
        )

        # If article_relevance had no ticker but decision is relevant,
        # fallback to scanning all aliases.
        if not mentions and restrict_tickers:
            mentions = find_entities_in_sentences(
                sentences=sentences,
                aliases=aliases,
                restrict_tickers=None,
            )

        contexts = build_entity_contexts(
            article_id=article_id,
            sentences=sentences,
            mentions=mentions,
            window=window,
        )

        rows = [
            {
                "article_id": ctx.article_id,
                "ticker": ctx.ticker,
                "entity_text": ctx.entity_text,
                "alias_type": ctx.alias_type,
                "alias_weight": ctx.alias_weight,
                "sentence_index": ctx.sentence_index,
                "context": ctx.context,
                "relevance_weight": ctx.relevance_weight,
            }
            for ctx in contexts
        ]

        saved = upsert_article_entities(rows)
        total_entities += saved

        logger.info(
            "article_id=%s sentences=%s mentions=%s contexts=%s saved=%s",
            article_id,
            len(sentences),
            len(mentions),
            len(contexts),
            saved,
        )

    logger.info("Build article_entities complete total_saved=%s", total_entities)
    return total_entities


def main() -> None:
    setup_logging()

    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--window", type=int, default=1)
    args = parser.parse_args()

    build_entities_for_articles(limit=args.limit, window=args.window)


if __name__ == "__main__":
    main()