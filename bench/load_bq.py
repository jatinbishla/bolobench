"""Load committed results/*.json into BigQuery (table from config.yaml). Cloud call: guarded by --execute."""

from __future__ import annotations

import argparse

from bench.results import flatten_for_bq, load_results, load_to_bigquery
from common.cloud import BigQueryLoader
from common.config import get, load_config


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results-dir", default=None)
    ap.add_argument("--config", default=None)
    ap.add_argument("--execute", action="store_true", help="actually insert (default: print what would be inserted)")
    a = ap.parse_args()
    cfg = load_config(a.config)
    res = [r for r in load_results(a.results_dir or get(cfg, "paths.results_dir")) if r["kind"] == "bench"]
    loader = BigQueryLoader(get(cfg, "gcp.project"), get(cfg, "bigquery.dataset"), get(cfg, "bigquery.table"))
    if not a.execute:
        print(f"dry run: would insert {len(res)} rows into {loader.table_id}")
        for r in res[:3]:
            print({k: v for k, v in flatten_for_bq(r).items() if k != "raw_json"})
        return
    print(f"inserted {load_to_bigquery(res, loader)} rows into {loader.table_id}")


if __name__ == "__main__":
    main()
