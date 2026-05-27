"""Run financial relevance filter on unprocessed articles."""
from __future__ import annotations

import logging

from sqlalchemy import text

from src.preprocessing.relevance_filter import score_article_relevance
from src.storage.db import get_engine, load_ticker_aliases, query_dataframe, upsert_article_relevance
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)

STATUS_BY_DECISION = {
    "process_sentiment": "relevant",
    "review_later": "review",
    "skip_sentiment": "skipped",
}


def main() -> None:
    setup_logging()
    engine = get_engine()
    aliases = load_ticker_aliases(engine).to_dict(orient="records")
    articles = query_dataframe(
        """
        SELECT a.*
        FROM articles a
        LEFT JOIN article_relevance r ON a.article_id = r.article_id
        WHERE r.article_id IS NULL
        ORDER BY a.crawl_at DESC
        """,
        engine=engine,
    )
    logger.info("Scoring %s articles", len(articles))

    with engine.begin() as conn:
        for article in articles.to_dict(orient="records"):
            result = score_article_relevance(article, aliases)
            upsert_article_relevance(result, engine=engine)
            status = STATUS_BY_DECISION[result["decision"]]
            conn.execute(text("UPDATE articles SET status = :status WHERE article_id = :article_id"), {"status": status, "article_id": article["article_id"]})
    logger.info("Relevance filter complete")


if __name__ == "__main__":
    main()
