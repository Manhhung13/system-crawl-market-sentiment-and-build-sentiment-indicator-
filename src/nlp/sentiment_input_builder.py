"""Build model input strings for targeted/aspect-based sentiment."""
from __future__ import annotations

from src.preprocessing.text_cleaner import clean_text


def build_model_input(
    ticker: str,
    context: str,
    aspect: str | None = None,
) -> str:
    """Build standardized model input.

    Format:
        [STOCK] FPT [/STOCK] [ASPECT] lợi nhuận [/ASPECT] [TEXT] ... [/TEXT]
    """
    ticker = clean_text(ticker)
    context = clean_text(context)
    aspect = clean_text(aspect)

    if aspect:
        return (
            f"[STOCK] {ticker} [/STOCK] "
            f"[ASPECT] {aspect} [/ASPECT] "
            f"[TEXT] {context} [/TEXT]"
        )

    return f"[STOCK] {ticker} [/STOCK] [TEXT] {context} [/TEXT]"