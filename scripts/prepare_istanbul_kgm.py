"""Prepare the clean, Istanbul-only 2026 KGM road investment dataset for Phase 2 integration.

Reads `data/kgm_projects_final_with_traffic.csv` (compiled by Muhammed Alperen Ozdemir from
SBB 2026 Public Investment Program + OSM + KGM 2025 Traffic Maps), filters strictly to
Istanbul KGM road projects (dropping non-Istanbul provinces and 2 non-road TRT items),
standardizes budgets to Million TL, parses engineering scope from `KARAKTERISTIGI`, and
attaches verified 11/11 highway codes plus active IBB geohash mappings (8 core corridors
+ 6 verified KGM-expansion corridors).

Outputs:
    - data/kgm_istanbul_2026_projects.csv       (11 clean Istanbul road projects)
    - data/kgm_istanbul_2026_highway_links.csv  (exploded project x highway link table)

Usage:
    uv run --with pandas python scripts/prepare_istanbul_kgm.py
"""

from __future__ import annotations

import re
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW_KGM = ROOT / "data" / "kgm_projects_final_with_traffic.csv"
OUT_PROJECTS = ROOT / "data" / "kgm_istanbul_2026_projects.csv"
OUT_LINKS = ROOT / "data" / "kgm_istanbul_2026_highway_links.csv"

# Verified manual mapping for all 11 Istanbul KGM road projects -> verified highway codes
# and active 6-char IBB geohashes (verified 743/744h coverage in IBB 2024-10 data).
ISTANBUL_KGM_MAPPING: dict[str, dict] = {
    "1993E04-335": {
        "verified_highways": "D020, O2, O7",
        "primary_ibb_geohash": "sxk9fc",
        "primary_ibb_corridor": "Hasdal Junction (O2 / D020)",
        "secondary_ibb_geohashes": "sxk6nt, sxk9v2",
        "corridor_tier": "kgm_expansion",
        "junction_lat": 41.0971,
        "junction_lon": 28.9545,
        "mapping_notes": "Hasdal-Kemerburgaz-Yassioren corridor; starts directly at O2/D020 Hasdal Junction.",
    },
    "2013E04-1771": {
        "verified_highways": "O7, D020, O3",
        "primary_ibb_geohash": "sxk6nt",
        "primary_ibb_corridor": "Arnavutkoy / Kuzey Marmara (O7 / D020)",
        "secondary_ibb_geohashes": "sxk9fc",
        "corridor_tier": "kgm_expansion",
        "junction_lat": 41.1630,
        "junction_lon": 28.7677,
        "mapping_notes": "Previously missing in raw KGM join; mapped to Northern Marmara (O7)/Arnavutkoy connector axis.",
    },
    "2013E04-208105": {
        "verified_highways": "D020, D605",
        "primary_ibb_geohash": "sxkc2g",
        "primary_ibb_corridor": "Cekmekoy / Sile Yolu (D020)",
        "secondary_ibb_geohashes": "sxk9wp",
        "corridor_tier": "kgm_expansion",
        "junction_lat": 41.0202,
        "junction_lon": 29.2181,
        "mapping_notes": "Eastern extension of D020 (Sile-Agva-Kandira-Kaynarca); Istanbul feeder captured at Cekmekoy D020.",
    },
    "2014E04-2003": {
        "verified_highways": "D020, O1, O2, O7",
        "primary_ibb_geohash": "sxkc2g",
        "primary_ibb_corridor": "Cekmekoy / Sile Yolu (D020)",
        "secondary_ibb_geohashes": "sxk9wp, sxk9q8",
        "corridor_tier": "kgm_expansion",
        "junction_lat": 41.0202,
        "junction_lon": 29.2181,
        "mapping_notes": "Istanbul-Sile Highway (D020); feeds directly into TEM Umraniye/Atasehir and O7.",
    },
    "2017E04-207907": {
        "verified_highways": "D100, O3",
        "primary_ibb_geohash": "sxk1b9",
        "primary_ibb_corridor": "Kinali / Silivri Gateway (O3 / D100)",
        "secondary_ibb_geohashes": "sxk367",
        "corridor_tier": "kgm_expansion",
        "junction_lat": 41.0971,
        "junction_lon": 28.1525,
        "mapping_notes": "Previously missing in raw KGM join; Kinali-Corlu western intercity corridor via O3/D100.",
    },
    "2019E04-208134": {
        "verified_highways": "D020, D567, O3",
        "primary_ibb_geohash": "sxk1b9",
        "primary_ibb_corridor": "Kinali / Silivri Gateway (O3 / D100)",
        "secondary_ibb_geohashes": "sxk367",
        "corridor_tier": "kgm_expansion",
        "junction_lat": 41.0971,
        "junction_lon": 28.1525,
        "mapping_notes": "Kinali-Cerkezkoy-Saray-Kirklareli axis originating at Kinali western gateway.",
    },
    "2019E04-208262": {
        "verified_highways": "D100",
        "primary_ibb_geohash": "sxk367",
        "primary_ibb_corridor": "Buyukcekmece (D100 / D569)",
        "secondary_ibb_geohashes": "sxk1b9",
        "corridor_tier": "kgm_expansion",
        "junction_lat": 41.0202,
        "junction_lon": 28.5809,
        "mapping_notes": "Previously missing in raw KGM join; historic bridge restoration along Buyukcekmece D100 crossing.",
    },
    "2022E04-207854": {
        "verified_highways": "D100, D569, O3",
        "primary_ibb_geohash": "sxk367",
        "primary_ibb_corridor": "Buyukcekmece (D100 / D569)",
        "secondary_ibb_geohashes": "sxk1b9",
        "corridor_tier": "kgm_expansion",
        "junction_lat": 41.0202,
        "junction_lon": 28.5809,
        "mapping_notes": "Buyukcekmece-Catalca state connector linking D100/D569 and O3.",
    },
    "2022E04-208211": {
        "verified_highways": "D100, D020, O7",
        "primary_ibb_geohash": "sxkb6g",
        "primary_ibb_corridor": "Tuzla / Eastern Gateway (D100 / O4)",
        "secondary_ibb_geohashes": "sxkc2g",
        "corridor_tier": "kgm_expansion",
        "junction_lat": 40.8444,
        "junction_lon": 29.3060,
        "mapping_notes": "Multi-province bridge bundle including Istanbul's Tuzla Deresi Bridge on eastern D100 corridor.",
    },
    "2022E04-208301": {
        "verified_highways": "D100, O3",
        "primary_ibb_geohash": "sxk367",
        "primary_ibb_corridor": "Buyukcekmece (D100 / D569)",
        "secondary_ibb_geohashes": "sxk1b9",
        "corridor_tier": "kgm_expansion",
        "junction_lat": 41.0202,
        "junction_lon": 28.5809,
        "mapping_notes": "Previously missing in raw KGM join; 41 km Kinali-Buyukcekmece D100/O3 state road corridor.",
    },
    "2026E04-281185": {
        "verified_highways": "O2",
        "primary_ibb_geohash": "sxk9wp",
        "primary_ibb_corridor": "TEM Kavacik / Umraniye",
        "secondary_ibb_geohashes": "sxk9q8, sxk9v2",
        "corridor_tier": "core",
        "junction_lat": 41.0861,
        "junction_lon": 29.0973,
        "mapping_notes": "Previously missing in raw KGM join; directly on our core IBB TEM Umraniye/Kavacik corridor (O2).",
    },
}


def parse_tr_tl(val) -> float | None:
    if pd.isna(val):
        return None
    s = str(val).strip()
    if not s or s in {"-", "nan", "None"}:
        return None
    # SBB raw values use '.' as thousands separator (e.g., 19.808.686.000)
    m = re.match(r"^([\d.]+)", s)
    if not m:
        return None
    digits = m.group(1).replace(".", "")
    return float(digits) if digits else None


def parse_scope(text: str) -> dict[str, float | None]:
    s = str(text or "")
    km_vals = [float(x.replace(".", "").replace(",", ".")) for x in re.findall(r"(\d+(?:[.,]\d+)?)\s*km", s, re.I)]
    tunnel_m = [
        float(x.replace(".", "").replace(",", "."))
        for x in re.findall(r"Tünel[^\d]{0,15}\(?\s*(\d+(?:[.,]\d+)?)\s*m", s, re.I)
    ]
    bridge_m = [
        float(x.replace(".", "").replace(",", "."))
        for x in re.findall(r"(?:Köprü|Viyadük)[^\d]{0,15}\(?\s*(\d+(?:[.,]\d+)?)\s*m", s, re.I)
    ]
    return {
        "road_km": sum(km_vals) if km_vals else None,
        "tunnel_m": sum(tunnel_m) if tunnel_m else 0.0,
        "bridge_viaduct_m": sum(bridge_m) if bridge_m else 0.0,
    }


def main() -> int:
    df = pd.read_csv(RAW_KGM)

    # Filter strictly to Istanbul KGM road projects (E04 = highway/road; excludes E11 TRT comms)
    is_ist = df["YERI"].astype(str).str.contains("stanbul", case=False, na=False)
    is_road = df["PROJE_NO"].astype(str).str.contains("E04-", case=False, na=False)
    ist = df[is_ist & is_road].copy().reset_index(drop=True)

    rows = []
    link_rows = []
    for _, r in ist.iterrows():
        pno = str(r["PROJE_NO"]).strip()
        cost_tl = parse_tr_tl(r["PROJE_TUTARI_TOPLAM"])
        spend_tl = parse_tr_tl(r["HARCAMA_2025_TOPLAM"])
        # In raw PDF extraction, domestic 2026 budget shifted into YATIRIM_2026_DIS_KREDI when TOPLAM is NaN
        alloc_tl = parse_tr_tl(r["YATIRIM_2026_TOPLAM"])
        if alloc_tl is None:
            alloc_tl = parse_tr_tl(r["YATIRIM_2026_DIS_KREDI"])

        cost_mtl = round(cost_tl / 1e6, 3) if cost_tl is not None else None
        spend_mtl = round(spend_tl / 1e6, 3) if spend_tl is not None else None
        alloc_mtl = round(alloc_tl / 1e6, 3) if alloc_tl is not None else None
        progress = round(spend_tl / cost_tl, 4) if (cost_tl and spend_tl is not None) else None
        is_iz = int(alloc_tl is not None and alloc_tl <= 10_000)

        years = re.findall(r"(19\d{2}|20\d{2})", str(r["BASLAMA_BITIS_YILI"]))
        start_yr = int(years[0]) if len(years) >= 1 else None
        end_yr = int(years[1]) if len(years) >= 2 else None
        dur_yr = (end_yr - start_yr) if (start_yr and end_yr) else None

        scope = parse_scope(r["KARAKTERISTIGI"])
        mp = ISTANBUL_KGM_MAPPING.get(pno, {})
        verified_hw = mp.get("verified_highways", "")

        rec = {
            "PROJE_NO": pno,
            "PROJE_ADI": str(r["PROJE_ADI"]).strip(),
            "YERI": str(r["YERI"]).strip(),
            "KARAKTERISTIGI": str(r["KARAKTERISTIGI"]).strip(),
            "start_year": start_yr,
            "end_year": end_yr,
            "planned_duration_yr": dur_yr,
            "cost_mtl": cost_mtl,
            "spend_2025_mtl": spend_mtl,
            "alloc_2026_mtl": alloc_mtl,
            "spend_progress_ratio": progress,
            "is_iz_odenek": is_iz,
            "funding_status_2026": "Iz Odenek (Standby)" if is_iz else "Active 2026 Budget",
            "road_km": scope["road_km"],
            "tunnel_m": scope["tunnel_m"],
            "bridge_viaduct_m": scope["bridge_viaduct_m"],
            "raw_kgm_highways": r["CONNECTED_HIGHWAYS"] if pd.notna(r["CONNECTED_HIGHWAYS"]) else None,
            "raw_kgm_has_traffic": bool(pd.notna(r["AVG_DAILY_VEHICLES"])),
            "raw_kgm_avg_daily_veh": r["AVG_DAILY_VEHICLES"] if pd.notna(r["AVG_DAILY_VEHICLES"]) else None,
            "raw_kgm_max_daily_veh": r["MAX_DAILY_VEHICLES"] if pd.notna(r["MAX_DAILY_VEHICLES"]) else None,
            "raw_kgm_avg_speed_kmh": r["AVG_CAR_SPEED_KMH"] if pd.notna(r["AVG_CAR_SPEED_KMH"]) else None,
            "verified_highways": verified_hw,
            "primary_ibb_geohash": mp.get("primary_ibb_geohash"),
            "primary_ibb_corridor": mp.get("primary_ibb_corridor"),
            "secondary_ibb_geohashes": mp.get("secondary_ibb_geohashes"),
            "corridor_tier": mp.get("corridor_tier"),
            "junction_lat": mp.get("junction_lat"),
            "junction_lon": mp.get("junction_lon"),
            "mapping_notes": mp.get("mapping_notes"),
        }
        rows.append(rec)

        for hw in [h.strip() for h in verified_hw.split(",") if h.strip()]:
            link_rows.append(
                {
                    "PROJE_NO": pno,
                    "PROJE_ADI": rec["PROJE_ADI"],
                    "YERI": rec["YERI"],
                    "HIGHWAY_CODE": hw,
                    "primary_ibb_geohash": rec["primary_ibb_geohash"],
                    "primary_ibb_corridor": rec["primary_ibb_corridor"],
                    "cost_mtl": cost_mtl,
                    "alloc_2026_mtl": alloc_mtl,
                    "is_iz_odenek": is_iz,
                    "raw_kgm_avg_daily_veh": rec["raw_kgm_avg_daily_veh"],
                    "raw_kgm_avg_speed_kmh": rec["raw_kgm_avg_speed_kmh"],
                }
            )

    out_df = pd.DataFrame(rows).sort_values(["is_iz_odenek", "alloc_2026_mtl"], ascending=[True, False])
    links_df = pd.DataFrame(link_rows)

    out_df.to_csv(OUT_PROJECTS, index=False, encoding="utf-8-sig")
    links_df.to_csv(OUT_LINKS, index=False, encoding="utf-8-sig")

    print(f"Saved {len(out_df)} verified Istanbul KGM road projects -> {OUT_PROJECTS}")
    print(f"Saved {len(links_df)} project-highway links -> {OUT_LINKS}")
    print(f"  Raw KGM traffic coverage : {out_df['raw_kgm_has_traffic'].sum()}/{len(out_df)}")
    print(f"  Verified IBB mapping     : {out_df['primary_ibb_geohash'].notna().sum()}/{len(out_df)}")
    print(f"  Active 2026 funded       : {(out_df['is_iz_odenek'] == 0).sum()} | Iz Odenek: {(out_df['is_iz_odenek'] == 1).sum()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
