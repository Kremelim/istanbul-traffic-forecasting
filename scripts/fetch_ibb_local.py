"""Local chunked fetcher for IBB Open Data Portal hourly traffic density CSVs.

Run this on a Turkish IP (where data.ibb.gov.tr is reachable) to shrink 36 monthly
CSVs (~4 GB raw) into a compact ~3-4 MB Parquet file (`data/ibb_corridors_raw.parquet`)
ready to upload to Google Drive or Google Colab.

Usage:
    uv run --with pandas --with pyarrow --with requests python scripts/fetch_ibb_local.py
    uv run --with pandas --with pyarrow --with requests python scripts/fetch_ibb_local.py --corridor-set expanded
    uv run --with pandas --with pyarrow --with requests python scripts/fetch_ibb_local.py --include-extras
"""

from __future__ import annotations

import argparse
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests

IBB_CKAN_URL = "https://data.ibb.gov.tr/api/3/action/package_show"
HTTP_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) COMP450-IstanbulTraffic/1.0",
    "Accept": "application/json,text/csv,*/*",
}

# Iteration #2 core urban Istanbul corridors (8 high-impact bridge, D-100, and TEM cells)
CORE_CORRIDORS = {
    "sxk9s8": "15 July Martyrs Bridge",
    "sxk9v2": "FSM Bridge",
    "sxk9s5": "D-100 Mecidiyekoy",
    "sxk965": "D-100 Halic / Cevizlibag",
    "sxk9jr": "D-100 Uzuncayir / Kadikoy",
    "sxk985": "TEM Mahmutbey / Bagcilar",
    "sxk9wp": "TEM Kavacik / Umraniye",
    "sxk9q8": "TEM Atasehir / Camlica",
}

# Phase 2 KGM-linked Istanbul expansion corridors (6 verified 743/744h IBB cells covering
# all 11 Istanbul 2026 KGM road projects alongside CORE_CORRIDORS)
KGM_EXPANSION_CORRIDORS = {
    "sxk9fc": "Hasdal Junction (O2 / D020)",
    "sxkc2g": "Cekmekoy / Sile Yolu (D020)",
    "sxk367": "Buyukcekmece (D100 / D569)",
    "sxk1b9": "Kinali / Silivri Gateway (O3 / D100)",
    "sxk6nt": "Arnavutkoy / Kuzey Marmara (O7 / D020)",
    "sxkb6g": "Tuzla / Eastern Gateway (D100 / O4)",
}

SELECTED_CORRIDORS = CORE_CORRIDORS
EXPANDED_CORRIDORS = {**CORE_CORRIDORS, **KGM_EXPANSION_CORRIDORS}

USECOLS_EXPECTED = [
    "DATE_TIME",
    "LATITUDE",
    "LONGITUDE",
    "GEOHASH",
    "MINIMUM_SPEED",
    "MAXIMUM_SPEED",
    "AVERAGE_SPEED",
    "NUMBER_OF_VEHICLES",
]


def fetch_manifest(start_year: int, end_year: int) -> pd.DataFrame:
    resp = requests.get(
        IBB_CKAN_URL,
        params={"id": "hourly-traffic-density-data-set"},
        headers=HTTP_HEADERS,
        timeout=30,
    )
    resp.raise_for_status()
    rows = []
    for res in resp.json()["result"]["resources"]:
        url = res.get("url", "")
        fname = url.split("/")[-1]
        match = re.search(r"(20\d{2})(0[1-9]|1[0-2])", fname)
        if not match:
            continue
        yr, mo = int(match.group(1)), int(match.group(2))
        if start_year <= yr <= end_year:
            rows.append(
                {
                    "year": yr,
                    "month": mo,
                    "year_month": f"{yr:04d}-{mo:02d}",
                    "resource_name": res.get("name", ""),
                    "filename": fname,
                    "url": url,
                }
            )
    return (
        pd.DataFrame(rows)
        .sort_values(["year", "month"])
        .drop_duplicates("year_month")
        .reset_index(drop=True)
    )


def stream_filter_month(
    row_dict: dict, target_geohashes: set[str], chunk_size: int = 250_000
) -> tuple[pd.DataFrame, dict]:
    url = row_dict["url"]
    ym = row_dict["year_month"]
    t0 = time.time()
    kept_parts: list[pd.DataFrame] = []
    raw_rows = 0
    swapped_coords = False

    for attempt in range(1, 4):
        try:
            kept_parts.clear()
            raw_rows = 0
            swapped_coords = False
            with requests.get(url, headers=HTTP_HEADERS, stream=True, timeout=(20, 180)) as resp:
                resp.raise_for_status()
                resp.raw.decode_content = True
                reader = pd.read_csv(
                    resp.raw,
                    chunksize=chunk_size,
                    dtype={"GEOHASH": "string", "DATE_TIME": "string"},
                    low_memory=False,
                )
                for chunk in reader:
                    chunk.columns = [c.strip().upper() for c in chunk.columns]
                    raw_rows += len(chunk)
                    if "GEOHASH" not in chunk.columns:
                        continue
                    chunk["GEOHASH"] = chunk["GEOHASH"].astype("string").str.strip()
                    sub = chunk[chunk["GEOHASH"].isin(target_geohashes)].copy()
                    if not sub.empty:
                        if "LATITUDE" in sub.columns and "LONGITUDE" in sub.columns:
                            lat_med = pd.to_numeric(sub["LATITUDE"], errors="coerce").median()
                            lon_med = pd.to_numeric(sub["LONGITUDE"], errors="coerce").median()
                            if pd.notna(lat_med) and pd.notna(lon_med) and lat_med < 35 and lon_med > 35:
                                sub["LATITUDE"], sub["LONGITUDE"] = (
                                    sub["LONGITUDE"].copy(),
                                    sub["LATITUDE"].copy(),
                                )
                                swapped_coords = True
                        present_cols = [c for c in USECOLS_EXPECTED if c in sub.columns]
                        kept_parts.append(sub[present_cols])
            break
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * attempt)

    df_month = (
        pd.concat(kept_parts, ignore_index=True)
        if kept_parts
        else pd.DataFrame(columns=USECOLS_EXPECTED)
    )
    df_month["SOURCE_MONTH"] = ym
    stats = {
        "year_month": ym,
        "filename": row_dict["filename"],
        "raw_citywide_rows": raw_rows,
        "kept_corridor_rows": len(df_month),
        "swapped_coords_fixed": swapped_coords,
        "elapsed_sec": round(time.time() - t0, 1),
        "status": "ok",
    }
    return df_month, stats


def fetch_extra_csv(package_id: str, out_path: Path) -> None:
    resp = requests.get(IBB_CKAN_URL, params={"id": package_id}, headers=HTTP_HEADERS, timeout=30)
    resp.raise_for_status()
    resources = resp.json()["result"]["resources"]
    csv_res = next((r for r in resources if str(r.get("format", "")).upper() == "CSV"), resources[0])
    url = csv_res["url"]
    with requests.get(url, headers=HTTP_HEADERS, stream=True, timeout=(20, 180)) as r:
        r.raise_for_status()
        with out_path.open("wb") as f:
            for chunk in r.iter_content(chunk_size=1024 * 256):
                if chunk:
                    f.write(chunk)
    print(f"Saved extra dataset -> {out_path} ({out_path.stat().st_size / 1024:.1f} KB)")


def main() -> int:
    parser = argparse.ArgumentParser(description="Locally fetch & filter IBB hourly corridor data for Colab.")
    parser.add_argument("--start-year", type=int, default=2022)
    parser.add_argument("--end-year", type=int, default=2024)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out-dir", type=Path, default=Path("data"))
    parser.add_argument(
        "--corridor-set",
        choices=("core", "expanded"),
        default="core",
        help="core = 8 Iteration #2 corridors; expanded = 14 corridors (8 core + 6 Istanbul KGM project corridors)",
    )
    parser.add_argument(
        "--include-extras",
        action="store_true",
        help="Also download TMC traffic announcements CSV and daily Istanbul Traffic Index CSV",
    )
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    corridors = EXPANDED_CORRIDORS if args.corridor_set == "expanded" else CORE_CORRIDORS
    target_geohashes = set(corridors.keys())
    print(f"Corridor set: {args.corridor_set} ({len(target_geohashes)} IBB geohashes)")

    manifest_df = fetch_manifest(args.start_year, args.end_year)
    print(
        f"Found {len(manifest_df)} monthly IBB files "
        f"({manifest_df['year_month'].iloc[0]} to {manifest_df['year_month'].iloc[-1]})."
    )

    all_parts: list[pd.DataFrame] = []
    audit_rows: list[dict] = []
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(stream_filter_month, row.to_dict(), target_geohashes): row["year_month"]
            for _, row in manifest_df.iterrows()
        }
        for i, fut in enumerate(as_completed(futures), 1):
            ym = futures[fut]
            try:
                df_m, st = fut.result()
                all_parts.append(df_m)
                audit_rows.append(st)
                print(
                    f"[{i:02d}/{len(manifest_df):02d}] {ym}: "
                    f"{st['raw_citywide_rows']:>9,} city rows -> "
                    f"{st['kept_corridor_rows']:>5,} kept ({st['elapsed_sec']}s)"
                )
            except Exception as exc:
                audit_rows.append({"year_month": ym, "status": f"ERROR: {exc}"})
                print(f"[{i:02d}/{len(manifest_df):02d}] {ym}: FAILED ({exc})")

    raw_df = pd.concat(all_parts, ignore_index=True) if all_parts else pd.DataFrame()
    manifest_audit = manifest_df.merge(pd.DataFrame(audit_rows), on=["year_month", "filename"], how="left")

    parquet_name = (
        "ibb_corridors_expanded_raw.parquet"
        if args.corridor_set == "expanded"
        else "ibb_corridors_raw.parquet"
    )
    parquet_path = args.out_dir / parquet_name
    manifest_path = args.out_dir / "ibb_resource_manifest.csv"
    raw_df.to_parquet(parquet_path, index=False)
    manifest_audit.to_csv(manifest_path, index=False, encoding="utf-8-sig")

    print(
        f"\nDone in {time.time() - t0:.1f}s!\n"
        f"  Parquet : {parquet_path} ({len(raw_df):,} rows, {parquet_path.stat().st_size / (1024 * 1024):.2f} MB)\n"
        f"  Manifest: {manifest_path} ({len(manifest_audit)} months)"
    )

    if args.include_extras:
        print("\nDownloading supplementary IBB datasets...")
        fetch_extra_csv(
            "ulasim-yonetim-merkezi-trafik-duyurulari-verisi",
            args.out_dir / "ibb_traffic_announcements.csv",
        )
        fetch_extra_csv(
            "istanbul-trafik-indeksi",
            args.out_dir / "ibb_traffic_index.csv",
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
