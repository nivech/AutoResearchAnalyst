# Smoke tests

This folder is intentionally separate from `autoresearch/`.

## Web sources smoke test

Runs direct calls to the two MVP web sources:
- Wikipedia (MediaWiki search API)
- DuckDuckGo Instant Answer API

It prints HTTP status, content-type, JSON parse success/failure, and a short preview of the body on failure.

### Run

```bash
python3 smoke_tests/web_sources_smoke_test.py
```

Provide your own phrase:

```bash
python3 smoke_tests/web_sources_smoke_test.py --phrase "sleep deprivation working memory short-term effects"
```

