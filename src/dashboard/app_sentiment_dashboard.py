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
    """Check if table or view exists."""
    sql = """
    SELECT EXISTS (
        SELECT 1
        FROM information_schema.tables
        WHERE table_schema = 'public'
          AND table_name = :name

        UNION ALL

        SELECT 1
        FROM information_schema.views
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
    if pd.isna(value):
        return "-"
    return pd.to_datetime(value).strftime("%Y-%m-%d")


def safe_int(value, default: int = 0) -> int:
    if pd.isna(value):
        return default
    return int(value)


def sentiment_badge(label: str) -> str:
    if label == "positive":
        return "🟢 positive"
    if label == "negative":
        return "🔴 negative"
    return "⚪ neutral"


def apply_common_filters(
    df: pd.DataFrame,
    start_date,
    end_date,
    selected_ticker: str,
    selected_sector: str,
) -> pd.DataFrame:
    """Apply sidebar filters to any dataframe with date/ticker/sector."""
    if df.empty:
        return df

    result = df.copy()
    result["date"] = pd.to_datetime(result["date"])

    result = result[
        (result["date"].dt.date >= start_date)
        & (result["date"].dt.date <= end_date)
    ]

    if selected_ticker != "ALL" and "ticker" in result.columns:
        result = result[result["ticker"] == selected_ticker]

    if selected_sector != "ALL" and "sector" in result.columns:
        result = result[result["sector"] == selected_sector]

    return result


def calculate_directional_hit_rate(df: pd.DataFrame, target_col: str) -> tuple[float | None, int]:
    """Positive sentiment expects positive return, negative sentiment expects negative return."""
    if df.empty or target_col not in df.columns:
        return None, 0

    directional_df = df[df["final_sentiment"].isin(["positive", "negative"])].copy()
    directional_df = directional_df.dropna(subset=["final_sentiment", target_col])

    if directional_df.empty:
        return None, 0

    directional_df["hit"] = (
        ((directional_df["final_sentiment"] == "positive") & (directional_df[target_col] > 0))
        | ((directional_df["final_sentiment"] == "negative") & (directional_df[target_col] < 0))
    )

    return float(directional_df["hit"].mean()), len(directional_df)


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

filtered_df = apply_common_filters(
    daily_df,
    start_date=start_date,
    end_date=end_date,
    selected_ticker=selected_ticker,
    selected_sector=selected_sector,
)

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
            fig.add_hline(y=0, line_dash="dash")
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
            fig.add_hline(y=0, line_dash="dash")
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

    ticker_options = sorted(filtered_df["ticker"].dropna().unique().tolist())

    if not ticker_options:
        st.warning("Không có ticker phù hợp với bộ lọc.")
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

        ticker_df = filtered_df[filtered_df["ticker"] == ticker].sort_values("date").copy()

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
                height=480,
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

    evidence_ticker_options = ["ALL"] + sorted(filtered_df["ticker"].dropna().unique().tolist())

    evidence_ticker = st.selectbox(
        "Chọn mã evidence",
        evidence_ticker_options,
        index=evidence_ticker_options.index(selected_ticker)
        if selected_ticker in evidence_ticker_options
        else 0,
        key="evidence_ticker_select",
    )

    evidence_limit = st.slider(
        "Số evidence hiển thị",
        min_value=20,
        max_value=500,
        value=100,
        step=20,
    )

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

        market_filtered = apply_common_filters(
            market_df,
            start_date=start_date,
            end_date=end_date,
            selected_ticker=selected_ticker,
            selected_sector=selected_sector,
        )

        if market_filtered.empty:
            st.warning(
                "Không có dữ liệu validation phù hợp với bộ lọc hiện tại. "
                "Hãy chọn lại ticker, sector hoặc khoảng ngày."
            )
        else:
            st.markdown("### Chọn biến thị trường để kiểm định")

            target_col = st.selectbox(
                "Chọn target kiểm định",
                ["forward_return_1d", "forward_return_3d", "forward_return_5d"],
                index=1,
                help=(
                    "forward_return_1d/3d/5d là lợi suất sau 1/3/5 phiên giao dịch, "
                    "không phải 1/3/5 ngày lịch."
                ),
            )

            validation_clean = market_filtered[
                [
                    "date",
                    "ticker",
                    "sector",
                    "sentiment_index",
                    "final_sentiment",
                    "article_count",
                    "avg_confidence",
                    target_col,
                ]
            ].dropna(subset=["sentiment_index", target_col]).copy()

            st.markdown("### Tổng quan tập kiểm định sau bộ lọc")

            v1, v2, v3, v4, v5 = st.columns(5)
            v1.metric("Validation rows", safe_int(len(validation_clean)))
            v2.metric("Tickers", safe_int(validation_clean["ticker"].nunique()))
            v3.metric("Sectors", safe_int(validation_clean["sector"].nunique()))
            v4.metric("Avg confidence", format_score(validation_clean["avg_confidence"].mean()))
            v5.metric("Avg article/day", format_score(validation_clean["article_count"].mean()))

            st.caption(
                f"Bộ lọc hiện tại: ticker={selected_ticker}, sector={selected_sector}, "
                f"date={start_date} → {end_date}, target={target_col}"
            )

            if len(validation_clean) < 30:
                st.warning(
                    f"Sample size sau bộ lọc chỉ có {len(validation_clean)} dòng. "
                    "Correlation/hit-rate chưa đủ mạnh để kết luận thống kê."
                )

            corr = (
                validation_clean["sentiment_index"].corr(validation_clean[target_col])
                if len(validation_clean) >= 3
                else None
            )

            hit_rate, directional_sample = calculate_directional_hit_rate(
                validation_clean,
                target_col,
            )

            c1, c2, c3 = st.columns(3)
            c1.metric(f"Correlation với {target_col}", format_score(corr))
            c2.metric("Directional hit-rate", format_pct(hit_rate))
            c3.metric("Directional sample", safe_int(directional_sample))

            st.caption(
                "Correlation > 0 nghĩa là sentiment_index càng cao thì forward return có xu hướng càng cao. "
                "Hit-rate đo tỷ lệ positive đi cùng return dương và negative đi cùng return âm."
            )

            st.markdown("### Sentiment Index vs Forward Return")

            if validation_clean.empty:
                st.info("Không có dữ liệu sạch sau khi bỏ NULL/NaN.")
            else:
                fig = px.scatter(
                    validation_clean,
                    x="sentiment_index",
                    y=target_col,
                    color="final_sentiment",
                    size="article_count",
                    hover_data={
                        "date": True,
                        "ticker": True,
                        "sector": True,
                        "sentiment_index": ":.3f",
                        target_col: ":.3%",
                        "article_count": True,
                        "avg_confidence": ":.3f",
                        "final_sentiment": True,
                    },
                    title=f"Sentiment Index vs {target_col}",
                )

                fig.add_hline(y=0, line_dash="dash")
                fig.add_vline(x=0, line_dash="dash")

                fig.update_layout(
                    xaxis_title="Sentiment index",
                    yaxis_title=target_col,
                    legend_title="Final sentiment",
                    height=560,
                )

                st.plotly_chart(fig, use_container_width=True)

                with st.expander("Cách đọc biểu đồ"):
                    st.markdown(
                        """
- **Góc phải trên**: sentiment tích cực, return tương lai dương → tín hiệu đúng chiều.
- **Góc trái dưới**: sentiment tiêu cực, return tương lai âm → tín hiệu đúng chiều.
- **Góc phải dưới**: sentiment tích cực nhưng return âm → tín hiệu sai chiều.
- **Góc trái trên**: sentiment tiêu cực nhưng return dương → tín hiệu sai chiều.
- Điểm càng to nghĩa là ngày đó có nhiều bài báo hơn.
                        """
                    )

            st.markdown("### Return trung bình theo nhóm sentiment")

            if validation_clean.empty:
                st.info("Không có dữ liệu để tính return trung bình.")
            else:
                group_df = (
                    validation_clean.groupby("final_sentiment", as_index=False)
                    .agg(
                        sample_size=("ticker", "count"),
                        avg_sentiment_index=("sentiment_index", "mean"),
                        avg_forward_return=(target_col, "mean"),
                        median_forward_return=(target_col, "median"),
                        avg_confidence=("avg_confidence", "mean"),
                        avg_article_count=("article_count", "mean"),
                    )
                    .sort_values("avg_sentiment_index", ascending=False)
                )

                g1, g2 = st.columns([1, 1])

                with g1:
                    st.dataframe(group_df, use_container_width=True, hide_index=True)

                with g2:
                    fig_group = px.bar(
                        group_df,
                        x="final_sentiment",
                        y="avg_forward_return",
                        hover_data=[
                            "sample_size",
                            "avg_sentiment_index",
                            "median_forward_return",
                            "avg_confidence",
                            "avg_article_count",
                        ],
                        title=f"Avg {target_col} theo nhóm sentiment",
                    )
                    fig_group.add_hline(y=0, line_dash="dash")
                    fig_group.update_layout(
                        xaxis_title="Final sentiment",
                        yaxis_title=f"Avg {target_col}",
                        height=420,
                    )
                    st.plotly_chart(fig_group, use_container_width=True)

            st.markdown("### Diễn biến sentiment và forward return theo thời gian")

            if validation_clean.empty:
                st.info("Không có dữ liệu để vẽ time series.")
            else:
                time_df = (
                    validation_clean.groupby("date", as_index=False)
                    .agg(
                        sentiment_index=("sentiment_index", "mean"),
                        forward_return=(target_col, "mean"),
                        article_count=("article_count", "sum"),
                    )
                    .sort_values("date")
                )

                fig_time = go.Figure()

                fig_time.add_trace(
                    go.Scatter(
                        x=time_df["date"],
                        y=time_df["sentiment_index"],
                        mode="lines+markers",
                        name="Avg sentiment_index",
                        yaxis="y1",
                    )
                )

                fig_time.add_trace(
                    go.Scatter(
                        x=time_df["date"],
                        y=time_df["forward_return"],
                        mode="lines+markers",
                        name=f"Avg {target_col}",
                        yaxis="y2",
                    )
                )

                fig_time.update_layout(
                    title=f"Sentiment và {target_col} theo thời gian",
                    xaxis=dict(title="Date"),
                    yaxis=dict(title="Sentiment index"),
                    yaxis2=dict(
                        title=target_col,
                        overlaying="y",
                        side="right",
                    ),
                    height=480,
                    legend=dict(orientation="h"),
                )

                st.plotly_chart(fig_time, use_container_width=True)

            st.markdown("### Một số tín hiệu đúng/sai chiều nổi bật")

            if validation_clean.empty:
                st.info("Không có dữ liệu để hiển thị tín hiệu.")
            else:
                signal_df = validation_clean.copy()
                signal_df["direction_result"] = "neutral_or_ignored"

                signal_df.loc[
                    (signal_df["final_sentiment"] == "positive") & (signal_df[target_col] > 0),
                    "direction_result",
                ] = "hit_positive"

                signal_df.loc[
                    (signal_df["final_sentiment"] == "negative") & (signal_df[target_col] < 0),
                    "direction_result",
                ] = "hit_negative"

                signal_df.loc[
                    (signal_df["final_sentiment"] == "positive") & (signal_df[target_col] < 0),
                    "direction_result",
                ] = "miss_positive"

                signal_df.loc[
                    (signal_df["final_sentiment"] == "negative") & (signal_df[target_col] > 0),
                    "direction_result",
                ] = "miss_negative"

                show_cols = [
                    "date",
                    "ticker",
                    "sector",
                    "sentiment_index",
                    "final_sentiment",
                    target_col,
                    "direction_result",
                    "article_count",
                    "avg_confidence",
                ]

                st.dataframe(
                    signal_df[show_cols]
                    .sort_values(target_col, ascending=False)
                    .head(100),
                    use_container_width=True,
                    hide_index=True,
                )

            st.markdown("### Aspect-level validation")

            if aspect_market_df.empty:
                st.info("Chưa có dữ liệu aspect-level validation.")
            else:
                aspect_market_df["date"] = pd.to_datetime(aspect_market_df["date"])

                aspect_filtered = apply_common_filters(
                    aspect_market_df,
                    start_date=start_date,
                    end_date=end_date,
                    selected_ticker=selected_ticker,
                    selected_sector=selected_sector,
                )

                aspect_target = st.selectbox(
                    "Target aspect validation",
                    ["forward_return_1d", "forward_return_3d", "forward_return_5d"],
                    index=["forward_return_1d", "forward_return_3d", "forward_return_5d"].index(target_col),
                    key="aspect_target_select",
                )

                aspect_clean = aspect_filtered.dropna(
                    subset=["aspect_sentiment_score", aspect_target]
                ).copy()

                if aspect_clean.empty:
                    st.info("Không có dữ liệu aspect phù hợp với bộ lọc hiện tại.")
                else:
                    fig_aspect = px.scatter(
                        aspect_clean,
                        x="aspect_sentiment_score",
                        y=aspect_target,
                        color="aspect",
                        size="sample_count",
                        hover_data={
                            "date": True,
                            "ticker": True,
                            "sector": True,
                            "sample_count": True,
                            "avg_confidence": ":.3f",
                            "aspect_sentiment_score": ":.3f",
                            aspect_target: ":.3%",
                        },
                        title=f"Aspect sentiment vs {aspect_target}",
                    )

                    fig_aspect.add_hline(y=0, line_dash="dash")
                    fig_aspect.add_vline(x=0, line_dash="dash")
                    fig_aspect.update_layout(
                        xaxis_title="Aspect sentiment score",
                        yaxis_title=aspect_target,
                        height=560,
                    )

                    st.plotly_chart(fig_aspect, use_container_width=True)

                    aspect_corr_rows = []

                    for aspect, group in aspect_clean.groupby("aspect"):
                        clean_group = group.dropna(
                            subset=["aspect_sentiment_score", aspect_target]
                        )

                        corr_val = (
                            clean_group["aspect_sentiment_score"].corr(clean_group[aspect_target])
                            if len(clean_group) >= 3
                            else None
                        )

                        aspect_corr_rows.append(
                            {
                                "aspect": aspect,
                                "sample_size": len(clean_group),
                                "correlation": corr_val,
                                "avg_aspect_sentiment": clean_group["aspect_sentiment_score"].mean(),
                                "avg_forward_return": clean_group[aspect_target].mean(),
                                "avg_confidence": clean_group["avg_confidence"].mean(),
                            }
                        )

                    aspect_corr = pd.DataFrame(aspect_corr_rows).sort_values(
                        "correlation",
                        ascending=False,
                        na_position="last",
                    )

                    st.markdown("### Tương quan theo aspect sau bộ lọc")
                    st.dataframe(aspect_corr, use_container_width=True, hide_index=True)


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

SELECT
    date,
    ticker,
    sentiment_index,
    article_count,
    EXTRACT(DOW FROM date) AS dow
FROM daily_sentiment_index
WHERE EXTRACT(DOW FROM date) IN (0, 6)
ORDER BY date DESC;

SELECT
    title,
    published_at,
    crawl_at,
    url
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