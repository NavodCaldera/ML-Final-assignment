# Data Source Notes

## Chosen source: CBSL Daily Price Reports

The Central Bank of Sri Lanka (CBSL) publishes a Daily Price Report on each working day. Each report is a PDF of
wholesale and retail prices for selected food commodities (rice, vegetables, other staples, fish, fruit) at markets
such as Pettah, Dambulla, Peliyagoda and Negombo.

Reports are at
`https://www.cbsl.gov.lk/sites/default/files/cbslweb_documents/statistics/pricerpt/<file>`, and the file name has changed
over time:

| Period (seen) | File name pattern | Example |
|---|---|---|
| 2017 | `Daily%20Price%20Report%20-%20DD%20MM%20YYYY.pdf` | `Daily%20Price%20Report%20-%2008%2005%202017.pdf` |
| 2018 | `price_report_YYYYMMDDe.pdf` | `price_report_20181010e.pdf` |
| 2026 | `price_report_YYYYMMDD_e.pdf` | `price_report_20261001_e.pdf` |

The downloader will try every pattern for each date and record which one worked.

### Checked on 4 Dec 2026
- With a browser User-Agent, `price_report_20261001_e.pdf` and `price_report_20181010e.pdf` returned
  **HTTP 200, `application/pdf`**.
- An automated web fetcher got **HTTP 403**, so the site blocks some bots. The downloader therefore sends a browser
  User-Agent and waits 1 s between requests.
- **Not yet checked**: the table layout, the exact markets and commodities, and whether the layout changes between
  years. This is the next task (`docs/PLAN.md`, task 2).

### Licence and attribution
CBSL is the original publisher of the data. The compiled dataset will credit CBSL and link to the source reports. CBSL's
terms of use must be checked before publishing (open item).

## Alternatives considered

| Source | Why not chosen |
|---|---|
| UGC university admission Z-score cut-offs (yearly PDFs, course × district) | Reachable and highly relevant, but the tables are wide and course names change between years. Riskier to parse in the time available. |
| Department of Census and Statistics paddy statistics (district × Yala/Maha season) | Only about 1k rows; too small for a meaningful gain over a baseline. |
| ikman.lk house listings 2021 | Already used in an earlier assignment; this project needs a newly collected dataset. |
| data.gov.lk open data portal | Mostly small yearly aggregates, and licences are often not stated. |
