"""Streamlit dashboard for Market Sentiment explainability and validation."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

load_dotenv()

st.set_page_config(
    page_title="Market Sentiment Dashboard",
    page_icon="📈",
    layout="wide",
)


# =========================================================
# DB CONNECTION
# =========================================================

@st.cache_resource
def get_engine() -> Engine:
    """Create SQLAlchemy engine from .env."""
    host = os.getenv("DB_HOST", "localhost")
    port = os.getenv("DB_PORT", "5433")
    name = os.getenv("DB_NAME", "market_sentiment")
    user = os.getenv("DB_USER", "postgres")
    password = os.getenv("DB_PASSWORD", "postgres")
    timezone = os.getenv("DB_TIMEZONE", "Asia/Ho_Chi_Minh")

    url = f"postgresql+psycopg2://{user}:{password}@{host}:{port}/{name}"

    return create_engine(
        url,
        pool_pre_ping=True,
        connect_args={"options": f"-c timezone={timezone}"},
    )


def read_sql(sql: str, params: dict[str, Any] | None = None) -> pd.DataFrame:
    """Read SQL safely."""
    engine = get_engine()
    return pd.read_sql(text(sql), engine, params=params)


def table_exists(table_or_view: str) -> bool:
    """Check if table/view exists."""
    sql = """
    SELECT EXISTS (
        SELECT 1
        FROM information_schema.tables
        WHERE table_schema = 'public'
          AND table_name = :name
    ) AS exists
    """
    try:
        df = read_sql(sql, {"name": table_or_view})
        return bool(df["exists"].iloc[0])
    except Exception:
        return False


# =========================================================
# DATA LOADERS
# =========================================================

@st.cache_data(ttl=120)
def load_daily_sentiment() -> pd.DataFrame:
    if not table_exists("daily_sentiment_index"):
        return pd.DataFrame()

    return read_sql(
        """
        SELECT
            date,
            ticker,
            sector,
            sentiment_index,
            final_sentiment,
            article_count,
            positive_count,
            neutral_count,
            negative_count,
            avg_confidence,
            trust_level,
            score_method,
            created_at
        FROM daily_sentiment_index
        ORDER BY date ASC, ticker ASC
        """
    )


@st.cache_data(ttl=120)
def load_evidence(ticker: str | None = None, limit: int = 200) -> pd.DataFrame:
    if not table_exists("sentiment_evidence_view"):
        return pd.DataFrame()

    if ticker and ticker != "ALL":
        return read_sql(
            """
            SELECT
                title,
                url,
                category,
                published_at_vn,
                ticker,
                company_name,
                sector,
                entity_text,
                aspect,
                aspect_keywords,
                aspect_score,
                sentiment_label,
                sentiment_score,
                confidence,
                prob_negative,
                prob_neutral,
                prob_positive,
                context,
                model_version,
                created_at
            FROM sentiment_evidence_view
            WHERE ticker = :ticker
            ORDER BY created_at DESC
            LIMIT :limit
            """,
            {"ticker": ticker, "limit": limit},
        )

    return read_sql(
        """
        SELECT
            title,
            url,
            category,
            published_at_vn,
            ticker,
            company_name,
            sector,
            entity_text,
            aspect,
            aspect_keywords,
            aspect_score,
            sentiment_label,
            sentiment_score,
            confidence,
            prob_negative,
            prob_neutral,
            prob_positive,
            context,
            model_version,
            created_at
        FROM sentiment_evidence_view
        ORDER BY created_at DESC
        LIMIT :limit
        """,
        {"limit": limit},
    )


@st.cache_data(ttl=120)
def load_market_validation() -> pd.DataFrame:
    if not table_exists("sentiment_market_forward_dataset"):
        return pd.DataFrame()

    return read_sql(
        """
        SELECT *
        FROM sentiment_market_forward_dataset
        ORDER BY date ASC, ticker ASC
        """
    )


@st.cache_data(ttl=120)
def load_aspect_market_validation() -> pd.DataFrame:
    if not table_exists("sentiment_aspect_market_dataset"):
        return pd.DataFrame()

    return read_sql(
        """
        SELECT *
        FROM sentiment_aspect_market_dataset
        ORDER BY date ASC, ticker ASC, aspect ASC
        """
    )


@st.cache_data(ttl=120)
def load_market_prices_summary() -> pd.DataFrame:
    if not table_exists("market_prices"):
        return pd.DataFrame()

    return read_sql(
        """
        SELECT
            ticker,
            MIN(date) AS min_date,
            MAX(date) AS max_date,
            COUNT(*) AS row_count
        FROM market_prices
        GROUP BY ticker
        ORDER BY ticker
        """
    )


@st.cache_data(ttl=120)
def load_validation_csv_reports() -> dict[str, pd.DataFrame]:
    """Load validation CSV outputs if available."""
    output_dir = Path(os.getenv("MARKET_VALIDATION_OUTPUT_DIR", "data/processed/validation"))
    reports: dict[str, pd.DataFrame] = {}

    if not output_dir.exists():
        return reports

    for file in output_dir.glob("*.csv"):
        try:
            reports[file.stem] = pd.read_csv(file)
        except Exception:
            pass

    return reports


@st.cache_data(ttl=120)
def load_future_date_articles() -> pd.DataFrame:
    """Detect articles whose published_at is suspiciously in the future."""
    if not table_exists("articles"):
        return pd.DataFrame()

    try:
        return read_sql(
            """
            SELECT
                title,
                published_at,
                crawl_at,
                url
            FROM articles
            WHERE published_at > CURRENT_DATE + INTERVAL '7 days'
            ORDER BY published_at DESC
            LIMIT 100
            """
        )
    except Exception:
        return pd.DataFrame()


# =========================================================
# UI HELPERS
# =========================================================

def format_pct(x: float | int | None) -> str:
    if pd.isna(x):
        return "-"
    return f"{float(x) * 100:.2f}%"


def format_score(x: float | int | None) -> str:
    if pd.isna(x):
        return "-"
    return f"{float(x):.3f}"


def format_date_value(value) -> str:
    """Format date/datetime/Timestamp safely for Streamlit."""
    if pd.isna(value):
        return "-"
    return pd.to_datetime(value).strftime("%Y-%m-%d")


def safe_int(value, default: int = 0) -> int:
    """Convert value to int safely."""
    if pd.isna(value):
        return default
    return int(value)


def sentiment_badge(label: str) -> str:
    if label == "positive":
        return "🟢 positive"
    if label == "negative":
        return "🔴 negative"
    return "⚪ neutral"


# =========================================================
# MAIN APP
# =========================================================

st.title("📈 Market Sentiment Dashboard")
st.caption(
    "Dashboard giải thích output model sentiment theo mã cổ phiếu, aspect, evidence bài báo "
    "và kiểm định với biến thị trường."
)

with st.sidebar:
    st.header("⚙️ Bộ lọc")

    if st.button("🔄 Refresh cache"):
        st.cache_data.clear()
        st.cache_resource.clear()
        st.rerun()

    st.divider()

    try:
        db_check = read_sql("SELECT NOW() AS db_now, current_setting('TimeZone') AS timezone")
        st.success("DB connected")
        st.caption(f"Timezone: {db_check['timezone'].iloc[0]}")
    except Exception as exc:
        st.error("Không kết nối được DB")
        st.exception(exc)
        st.stop()


daily_df = load_daily_sentiment()

if daily_df.empty:
    st.error(
        "Chưa có dữ liệu trong daily_sentiment_index. "
        "Hãy chạy pipeline tới bước build_sentiment_aggregates trước."
    )
    st.code(
        """
python -m src.jobs.run_full_pipeline --mode backfill --category doanh_nghiep --max-per-category 50 --timeline-pages 3 --reset-stage2
        """.strip(),
        language="bash",
    )
    st.stop()

daily_df["date"] = pd.to_datetime(daily_df["date"])

future_articles_df = load_future_date_articles()
if not future_articles_df.empty:
    with st.expander("⚠️ Cảnh báo: Có bài báo bị parse ngày tương lai", expanded=False):
        st.warning(
            "DB đang có bài báo có published_at nằm trong tương lai. "
            "Khả năng cao parser ngày CafeF bị đảo DD-MM-YYYY thành MM-DD-YYYY. "
            "Hãy sửa cafef_parser.py với dayfirst=True rồi reset/crawl lại DB."
        )
        st.dataframe(future_articles_df, use_container_width=True, hide_index=True)

available_tickers = ["ALL"] + sorted(daily_df["ticker"].dropna().unique().tolist())
available_sectors = ["ALL"] + sorted(daily_df["sector"].dropna().unique().tolist())

with st.sidebar:
    selected_ticker = st.selectbox("Ticker", available_tickers)
    selected_sector = st.selectbox("Sector", available_sectors)

    min_date = daily_df["date"].min().date()
    max_date = daily_df["date"].max().date()

    date_range = st.date_input(
        "Khoảng ngày",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range
    else:
        start_date, end_date = min_date, max_date


filtered_df = daily_df.copy()
filtered_df = filtered_df[
    (filtered_df["date"].dt.date >= start_date)
    & (filtered_df["date"].dt.date <= end_date)
]

if selected_ticker != "ALL":
    filtered_df = filtered_df[filtered_df["ticker"] == selected_ticker]

if selected_sector != "ALL":
    filtered_df = filtered_df[filtered_df["sector"] == selected_sector]

if filtered_df.empty:
    st.warning(
        "Không có dữ liệu phù hợp với bộ lọc hiện tại. "
        "Hãy chọn lại ticker, sector hoặc khoảng ngày."
    )
    st.stop()


# =========================================================
# TAB LAYOUT
# =========================================================

tab_overview, tab_ticker, tab_evidence, tab_validation, tab_data_quality = st.tabs(
    [
        "📊 Overview",
        "🔎 Ticker Detail",
        "🧾 Explain Evidence",
        "🧪 Market Validation",
        "🛠 Data Quality",
    ]
)


# =========================================================
# TAB 1: OVERVIEW
# =========================================================

with tab_overview:
    st.subheader("Tổng quan sentiment")

    latest_date = filtered_df["date"].max()
    latest_df = filtered_df[filtered_df["date"] == latest_date].copy()

    c1, c2, c3, c4, c5 = st.columns(5)

    c1.metric("Ngày mới nhất", format_date_value(latest_date))
    c2.metric("Số mã", safe_int(latest_df["ticker"].nunique()))
    c3.metric("Positive", safe_int((latest_df["final_sentiment"] == "positive").sum()))
    c4.metric("Neutral", safe_int((latest_df["final_sentiment"] == "neutral").sum()))
    c5.metric("Negative", safe_int((latest_df["final_sentiment"] == "negative").sum()))

    st.divider()

    col_left, col_right = st.columns(2)

    with col_left:
        st.markdown("### Top positive")
        top_pos = latest_df.sort_values("sentiment_index", ascending=False).head(10)

        if top_pos.empty:
            st.info("Không có dữ liệu.")
        else:
            fig = px.bar(
                top_pos,
                x="ticker",
                y="sentiment_index",
                hover_data=[
                    "sector",
                    "final_sentiment",
                    "article_count",
                    "avg_confidence",
                    "positive_count",
                    "neutral_count",
                    "negative_count",
                ],
                title="Top mã sentiment tích cực",
            )
            st.plotly_chart(fig, use_container_width=True)

    with col_right:
        st.markdown("### Top negative")
        top_neg = latest_df.sort_values("sentiment_index", ascending=True).head(10)

        if top_neg.empty:
            st.info("Không có dữ liệu.")
        else:
            fig = px.bar(
                top_neg,
                x="ticker",
                y="sentiment_index",
                hover_data=[
                    "sector",
                    "final_sentiment",
                    "article_count",
                    "avg_confidence",
                    "positive_count",
                    "neutral_count",
                    "negative_count",
                ],
                title="Top mã sentiment tiêu cực",
            )
            st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Sentiment trung bình theo ngành")

    sector_df = (
        filtered_df.groupby(["date", "sector"], as_index=False)
        .agg(
            sentiment_index=("sentiment_index", "mean"),
            article_count=("article_count", "sum"),
            avg_confidence=("avg_confidence", "mean"),
            ticker_count=("ticker", "nunique"),
        )
    )

    if sector_df.empty:
        st.info("Không có dữ liệu ngành.")
    else:
        fig = px.line(
            sector_df,
            x="date",
            y="sentiment_index",
            color="sector",
            markers=True,
            hover_data=["article_count", "avg_confidence", "ticker_count"],
            title="Sector Sentiment Over Time",
        )
        fig.add_hline(y=0, line_dash="dash")
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("### Bảng sentiment mới nhất")
    st.dataframe(
        latest_df.sort_values("sentiment_index", ascending=False),
        use_container_width=True,
        hide_index=True,
    )


# =========================================================
# TAB 2: TICKER DETAIL
# =========================================================

with tab_ticker:
    st.subheader("Chi tiết theo mã cổ phiếu")

    ticker_options = sorted(daily_df["ticker"].dropna().unique().tolist())

    if not ticker_options:
        st.warning("Không có ticker trong daily_sentiment_index.")
    else:
        default_ticker = (
            selected_ticker
            if selected_ticker != "ALL" and selected_ticker in ticker_options
            else ticker_options[0]
        )

        ticker = st.selectbox(
            "Chọn mã để phân tích",
            ticker_options,
            index=ticker_options.index(default_ticker),
            key="ticker_detail_select",
        )

        ticker_df = daily_df[daily_df["ticker"] == ticker].sort_values("date").copy()

        if ticker_df.empty:
            st.warning("Không có dữ liệu cho mã này.")
        else:
            latest_row = ticker_df.sort_values("date").iloc[-1]

            c1, c2, c3, c4, c5 = st.columns(5)
            c1.metric("Ticker", ticker)
            c2.metric("Sentiment", format_score(latest_row["sentiment_index"]))
            c3.metric("Final", sentiment_badge(str(latest_row["final_sentiment"])))
            c4.metric("Article count", safe_int(latest_row["article_count"]))
            c5.metric("Avg confidence", format_score(latest_row["avg_confidence"]))

            fig = go.Figure()

            fig.add_trace(
                go.Scatter(
                    x=ticker_df["date"],
                    y=ticker_df["sentiment_index"],
                    mode="lines+markers",
                    name="sentiment_index",
                )
            )

            fig.add_hline(y=0, line_dash="dash")
            fig.update_layout(
                title=f"Sentiment Index theo ngày - {ticker}",
                xaxis_title="Date",
                yaxis_title="Sentiment index",
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("### Breakdown positive / neutral / negative")

            count_df = ticker_df[
                [
                    "date",
                    "positive_count",
                    "neutral_count",
                    "negative_count",
                ]
            ].melt(
                id_vars="date",
                var_name="sentiment_type",
                value_name="count",
            )

            fig = px.bar(
                count_df,
                x="date",
                y="count",
                color="sentiment_type",
                title=f"Sentiment count breakdown - {ticker}",
            )
            st.plotly_chart(fig, use_container_width=True)

            st.markdown("### Dữ liệu chi tiết")
            st.dataframe(
                ticker_df.sort_values("date", ascending=False),
                use_container_width=True,
                hide_index=True,
            )


# =========================================================
# TAB 3: EXPLAIN EVIDENCE
# =========================================================

with tab_evidence:
    st.subheader("Explain Evidence: Vì sao model ra sentiment?")

    evidence_ticker = st.selectbox(
        "Chọn mã evidence",
        available_tickers,
        index=available_tickers.index(selected_ticker) if selected_ticker in available_tickers else 0,
        key="evidence_ticker_select",
    )

    evidence_limit = st.slider("Số evidence hiển thị", min_value=20, max_value=500, value=100, step=20)

    evidence_df = load_evidence(
        ticker=None if evidence_ticker == "ALL" else evidence_ticker,
        limit=evidence_limit,
    )

    if evidence_df.empty:
        st.warning(
            "Không có evidence. Kiểm tra view sentiment_evidence_view hoặc bảng entity_sentiments."
        )
    else:
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Evidence rows", safe_int(len(evidence_df)))
        e2.metric("Tickers", safe_int(evidence_df["ticker"].nunique()))
        e3.metric("Aspects", safe_int(evidence_df["aspect"].nunique()))
        e4.metric("Avg confidence", format_score(evidence_df["confidence"].mean()))

        st.markdown("### Phân bổ aspect")
        aspect_count = (
            evidence_df.groupby(["aspect", "sentiment_label"], as_index=False)
            .size()
            .rename(columns={"size": "count"})
        )

        fig = px.bar(
            aspect_count,
            x="aspect",
            y="count",
            color="sentiment_label",
            barmode="group",
            title="Số evidence theo aspect và sentiment label",
        )
        st.plotly_chart(fig, use_container_width=True)

        st.markdown("### Evidence table")

        display_cols = [
            "published_at_vn",
            "ticker",
            "company_name",
            "sector",
            "aspect",
            "sentiment_label",
            "sentiment_score",
            "confidence",
            "prob_negative",
            "prob_neutral",
            "prob_positive",
            "title",
            "context",
            "url",
        ]

        existing_cols = [col for col in display_cols if col in evidence_df.columns]

        st.dataframe(
            evidence_df[existing_cols],
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("### Xem từng evidence dễ đọc")

        for _, row in evidence_df.head(20).iterrows():
            label = row.get("sentiment_label", "")
            score = row.get("sentiment_score", None)
            conf = row.get("confidence", None)
            aspect = row.get("aspect", "")
            ticker_val = row.get("ticker", "")
            title = row.get("title", "")
            url = row.get("url", "")

            with st.expander(
                f"{ticker_val} | {aspect} | {sentiment_badge(str(label))} | score={format_score(score)} | conf={format_score(conf)}"
            ):
                st.markdown(f"**Title:** {title}")

                if url:
                    st.markdown(f"**URL:** {url}")

                st.markdown("**Context model đã đọc:**")
                st.write(row.get("context", ""))

                pcols = st.columns(3)
                pcols[0].metric("P(negative)", format_score(row.get("prob_negative")))
                pcols[1].metric("P(neutral)", format_score(row.get("prob_neutral")))
                pcols[2].metric("P(positive)", format_score(row.get("prob_positive")))


# =========================================================
# TAB 4: MARKET VALIDATION
# =========================================================

with tab_validation:
    st.subheader("Kiểm định sentiment với biến thị trường")

    market_df = load_market_validation()
    aspect_market_df = load_aspect_market_validation()
    reports = load_validation_csv_reports()

    if market_df.empty:
        st.warning(
            "Chưa có dữ liệu sentiment_market_forward_dataset. "
            "Hãy chạy market validation pipeline hoặc kiểm tra overlap giữa ngày sentiment và market_prices."
        )
        st.code(
            """
python -m src.jobs.run_market_validation_pipeline --start-date 2025-01-01 --limit-tickers 60
            """.strip(),
            language="bash",
        )
    else:
        market_df["date"] = pd.to_datetime(market_df["date"])

        v1, v2, v3, v4 = st.columns(4)
        v1.metric("Validation rows", safe_int(len(market_df)))
        v2.metric("Tickers", safe_int(market_df["ticker"].nunique()))
        v3.metric("Sectors", safe_int(market_df["sector"].nunique()))
        v4.metric("Avg confidence", format_score(market_df["avg_confidence"].mean()))

        if len(market_df) < 30:
            st.warning(
                f"Sample size hiện chỉ có {len(market_df)} dòng. "
                "Correlation/hit-rate chưa đủ mạnh để kết luận thống kê. "
                "Nên crawl/fetch thêm mã và thêm dữ liệu lịch sử."
            )

        st.markdown("### Sentiment vs Forward Return")

        target_col = st.selectbox(
            "Chọn target kiểm định",
            ["forward_return_1d", "forward_return_3d", "forward_return_5d"],
            index=1,
        )

        if target_col in market_df.columns:
            fig = px.scatter(
                market_df,
                x="sentiment_index",
                y=target_col,
                color="final_sentiment",
                hover_data=["date", "ticker", "sector", "article_count", "avg_confidence"],
                title=f"Sentiment Index vs {target_col}",
            )
            fig.add_hline(y=0, line_dash="dash")
            fig.add_vline(x=0, line_dash="dash")
            st.plotly_chart(fig, use_container_width=True)

            clean = market_df[["sentiment_index", target_col]].dropna()
            corr = clean["sentiment_index"].corr(clean[target_col]) if len(clean) >= 3 else None

            st.metric(
                f"Correlation sentiment_index với {target_col}",
                format_score(corr),
            )

        st.markdown("### Return trung bình theo sentiment group")

        if "group_return_by_sentiment" in reports and not reports["group_return_by_sentiment"].empty:
            st.dataframe(
                reports["group_return_by_sentiment"],
                use_container_width=True,
                hide_index=True,
            )
        else:
            group_df = (
                market_df.groupby("final_sentiment", as_index=False)
                .agg(
                    sample_size=("ticker", "count"),
                    avg_sentiment_index=("sentiment_index", "mean"),
                    avg_forward_return_1d=("forward_return_1d", "mean"),
                    avg_forward_return_3d=("forward_return_3d", "mean"),
                    avg_forward_return_5d=("forward_return_5d", "mean"),
                )
            )
            st.dataframe(group_df, use_container_width=True, hide_index=True)

        st.markdown("### Hit-rate")

        if "hit_rate" in reports and not reports["hit_rate"].empty:
            hit_df = reports["hit_rate"].copy()
            st.dataframe(hit_df, use_container_width=True, hide_index=True)
        else:
            st.info("Chưa có hit_rate.csv.")

        st.markdown("### Aspect-level validation")

        if aspect_market_df.empty:
            st.info("Chưa có dữ liệu aspect-level validation.")
        else:
            aspect_target = st.selectbox(
                "Target aspect validation",
                ["forward_return_1d", "forward_return_3d", "forward_return_5d"],
                index=1,
                key="aspect_target_select",
            )

            fig = px.scatter(
                aspect_market_df,
                x="aspect_sentiment_score",
                y=aspect_target,
                color="aspect",
                hover_data=["date", "ticker", "sector", "sample_count", "avg_confidence"],
                title=f"Aspect sentiment vs {aspect_target}",
            )
            fig.add_hline(y=0, line_dash="dash")
            fig.add_vline(x=0, line_dash="dash")
            st.plotly_chart(fig, use_container_width=True)

            if "aspect_correlation" in reports and not reports["aspect_correlation"].empty:
                st.dataframe(
                    reports["aspect_correlation"],
                    use_container_width=True,
                    hide_index=True,
                )


# =========================================================
# TAB 5: DATA QUALITY
# =========================================================

with tab_data_quality:
    st.subheader("Data Quality & Coverage")

    q1, q2 = st.columns(2)

    with q1:
        st.markdown("### Market price coverage")

        price_summary = load_market_prices_summary()

        if price_summary.empty:
            st.warning("Chưa có dữ liệu market_prices.")
        else:
            st.dataframe(price_summary, use_container_width=True, hide_index=True)

    with q2:
        st.markdown("### Sentiment coverage")

        sentiment_summary = (
            daily_df.groupby("ticker", as_index=False)
            .agg(
                min_date=("date", "min"),
                max_date=("date", "max"),
                sentiment_rows=("date", "count"),
                avg_sentiment=("sentiment_index", "mean"),
                avg_confidence=("avg_confidence", "mean"),
                article_count=("article_count", "sum"),
            )
            .sort_values("sentiment_rows", ascending=False)
        )

        st.dataframe(sentiment_summary, use_container_width=True, hide_index=True)

    st.markdown("### Overlap sentiment + market")

    market_validation_df = load_market_validation()

    if market_validation_df.empty:
        st.warning(
            "Overlap giữa daily_sentiment_index và market_features đang bằng 0 hoặc rất thấp."
        )
    else:
        overlap_summary = (
            market_validation_df.groupby("ticker", as_index=False)
            .agg(
                min_date=("date", "min"),
                max_date=("date", "max"),
                rows=("date", "count"),
            )
            .sort_values("rows", ascending=False)
        )
        st.dataframe(overlap_summary, use_container_width=True, hide_index=True)

    st.markdown("### Bài bị nghi parse sai ngày tương lai")

    future_articles_df = load_future_date_articles()

    if future_articles_df.empty:
        st.success("Không phát hiện bài báo có published_at nằm quá xa trong tương lai.")
    else:
        st.warning(
            "Có bài báo có published_at nằm trong tương lai. "
            "Cần sửa parser ngày CafeF và crawl lại."
        )
        st.dataframe(future_articles_df, use_container_width=True, hide_index=True)

    st.markdown("### SQL kiểm tra nhanh")

    st.code(
        """
SELECT COUNT(*) FROM daily_sentiment_index;
SELECT COUNT(*) FROM sentiment_evidence_view;
SELECT COUNT(*) FROM market_prices;
SELECT COUNT(*) FROM market_features;
SELECT COUNT(*) FROM sentiment_market_forward_dataset;

SELECT ticker, MIN(date), MAX(date), COUNT(*)
FROM market_prices
GROUP BY ticker
ORDER BY ticker;

SELECT title, published_at, crawl_at, url
FROM articles
WHERE published_at > CURRENT_DATE + INTERVAL '7 days'
ORDER BY published_at DESC;
        """.strip(),
        language="sql",
    )

st.divider()
st.caption(
    "Sentiment index phản ánh sắc thái tin tức, không phải khuyến nghị đầu tư. "
    "Cần xem cùng giá, thanh khoản, thị trường chung và rủi ro doanh nghiệp."
)