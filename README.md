# Market Sentiment Demo - End-to-End

Project demo xây hệ thống Market Sentiment cho thị trường tài chính Việt Nam.

Hệ thống thực hiện:

````text
CafeF news
→ crawl bài viết
→ lưu PostgreSQL
→ relevance filter
→ entity linking theo mã cổ phiếu
→ aspect extraction
→ gọi FastAPI model fine-tune
→ lưu sentiment output
→ aggregate sentiment theo mã/ngày
→ lấy dữ liệu giá thị trường
→ kiểm định tương quan sentiment với biến thị trường
→ dashboard/explainability

## 1. Cài môi trường

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
````

## 2. Chạy PostgreSQL

```bash
docker compose up -d
cp .env.example .env
```

Trên Windows PowerShell:

```powershell
copy .env.example .env
```

## 3. Khởi tạo DB và master data

```bash
python -m src.jobs.init_db
python -m src.master_data.build_ticker_master
python -m src.master_data.aliases_builder
```

## 4. Crawl CafeF

```bash
python -m src.jobs.crawl_backfill --max-per-category 100
```

Crawl một chuyên mục:

```bash
python -m src.jobs.crawl_backfill --category doanh_nghiep --max-per-category 50
```

## 5. Chạy relevance filter

```bash
python -m src.jobs.run_relevance_filter
```

python -m src.jobs.build_article_entities --window 1
python -m src.jobs.build_entity_aspects

## 6. QA report

```bash
python -m src.jobs.qa_report
```

## Market data validation

Fetch dữ liệu giá:

````bash
python -m src.jobs.fetch_market_data --start-date 2025-01-01 --tickers FPT,VCB,HPG

Build biến thị trường:

python -m src.jobs.build_market_features

Chạy kiểm định:

python -m src.jobs.run_market_validation_pipeline --start-date 2025-01-01 --tickers FPT,VCB,HPG
chạy full pipeline
python -m src.jobs.run_full_pipeline --mode backfill --category doanh_nghiep --max-per-category 50 --timeline-pages 3 --reset-stage2
python -m src.jobs.run_full_pipeline --mode backfill --max-per-category 50 --timeline-pages 5 --reset-stage2
chạy full pipeline đánh giá
python -m src.jobs.run_full_pipeline --mode backfill --max-per-category 3500 --timeline-pages 100 --reset-stage2 --run-market-validation --market-start-date 2025-01-01 --market-tickers ACB,BCM,BID,BSR,CTG,DGC,FPT,GAS,GVR,HDB,HPG,LPB,MBB,MSN,MWG,PLX,SAB,SHB,SSB,SSI,STB,TCB,TPB,VCB,VHM,VIB,VIC,VJC,VNM,VPB
chạy dashboard
streamlit run .\src\dashboard\app_sentiment_dashboard.py
Output mong đợi:

```text
===== QA REPORT =====
Tổng số bài: 300
Số bài theo category:
doanh_nghiep              100
thi_truong_chung_khoan    100
ngan_hang                  80
bao_cao_phan_tich          20

Số bài theo decision:
process_sentiment    160
review_later          60
skip_sentiment         80
````

## Ghi chú kỹ thuật

- Crawler có retry, timeout, user-agent và delay.
- Parser ưu tiên BeautifulSoup selector, fallback sang trafilatura nếu content quá ngắn.
- Upsert theo URL để chạy lại không bị trùng.
- Relevance filter phân bài thành `process_sentiment`, `review_later`, `skip_sentiment`.
- Tuần 2 có thể mở rộng từ bảng `articles` và `article_relevance` sang entity linking + context extraction.
