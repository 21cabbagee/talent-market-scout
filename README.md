# Talent Market Scout

An automated talent market intelligence agent built with LangGraph, Google Gemini, and the Adzuna Jobs API.

## Adzuna API v1 Specification

### Search Endpoint

```http
GET https://api.adzuna.com/v1/api/jobs/{country}/search/{page}
```

- `{country}`: 2-letter lowercase ISO country code (e.g., `in`, `us`, `gb`, `ca`, `au`).
- `{page}`: 1-indexed page number (`>= 1`).

### Query Parameters

| Parameter | Description |
| --- | --- |
| `app_id` | Adzuna Developer Application ID (`ADZUNA_APP_ID`). |
| `app_key` | Adzuna Developer Application Key (`ADZUNA_APP_KEY`). |
| `what` | Job title or keyword search query. |
| `where` | Target city, region, or location string. |
| `max_days_old` | Maximum posting age in days (e.g., `30`). |
| `results_per_page` | Number of postings per page (maximum `50`). |
| `content-type` | Set to `application/json`. |

### Response `results[]` Fields

Each object in the `results` array provides the following fields consumed by `normalize_adzuna_job`:

| Field | Type / Format | Notes |
| --- | --- | --- |
| `id` | `string` | Unique Adzuna posting identifier. |
| `title` | `string` | Job title. |
| `company.display_name` | `string` | Employer display name. |
| `location.display_name` | `string` | Normalized location label. |
| `created` | `string` (ISO 8601) | Timestamp when the posting was created. |
| `description` | `string` | Job description snippet or text. |
| `salary_min` | `number \| null` | Minimum disclosed/predicted salary. |
| `salary_max` | `number \| null` | Maximum disclosed/predicted salary. |
| `salary_is_predicted` | `"0"` \| `"1"` | String flag parsed to boolean (`true` if `"1"`). |
| `redirect_url` | `string` | Direct URL to the Adzuna job listing. |

## Confidence Thresholds & Analytical Caveats

### Confidence Tiers (`src/scout/brief.py`)

| Confidence | Posting Sample Size | Justification |
| --- | --- | --- |
| `High` | `>= 30` postings | Strong sample size where median pay and top-skill frequencies stabilize against single-employer skew. |
| `Medium` | `10` to `29` postings | Directional evidence suitable for benchmarking, presented with a sample-size caveat. |
| `Low` | `< 10` postings | Thin evidence; directional signal only. |

### Methodology Limitations

- **Demand-only signal:** Job postings measure active employer demand, not the size or availability of the candidate supply pool.
- **Predicted salaries excluded:** Adzuna postings marked `salary_is_predicted=True` or missing either salary bound are excluded from compensation percentiles.

## Setup & Tests

```bash
cp .env.example .env
# Fill GOOGLE_API_KEY, ADZUNA_APP_ID, ADZUNA_APP_KEY in .env
PYTHONPATH=src .venv/bin/python -m pytest -v
```
