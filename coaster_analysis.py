"""Reproducible analysis of the bundled roller-coaster dataset."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

NUMERIC = ("speed_mph", "height_ft", "Inversions_clean", "Gforce_clean")
KEY = ("coaster_name", "Location", "opening_date_clean")
CATEGORICAL = ("Type_Main", "Manufacturer", "Location", "Status", "coaster_name")


def analyze(raw: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    required = set(NUMERIC + KEY + CATEGORICAL + ("height_unit", "height_value"))
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    clean = raw.drop_duplicates().reset_index(drop=True)
    # Repeated ride identities may be relocations, reopenings, or variations.
    # Keep them; report as candidates rather than assuming fuzzy duplicates.
    key = clean.loc[:, KEY].astype("string").apply(lambda c: c.str.strip().str.casefold())
    complete = key.notna().all(axis=1) & key.fillna("").ne("").all(axis=1)
    possible = int(key.loc[complete].duplicated(keep=False).sum())
    for field in NUMERIC:
        values = pd.to_numeric(clean[field], errors="coerce")
        clean[field] = values.where(np.isfinite(values))
    # The bundled derived height_ft is unpopulated for feet-tagged records.
    # Normalize both declared units from the parsed source measurement.
    height = pd.to_numeric(clean["height_value"], errors="coerce")
    factor = clean["height_unit"].astype("string").str.strip().str.lower().map(
        {"ft": 1.0, "m": 1.0 / 0.3048}
    )
    old_coverage = int(clean["height_ft"].gt(0).sum())
    clean["height_ft"] = (height * factor).where(np.isfinite(height * factor))
    for field in ("speed_mph", "height_ft"):
        clean[field] = clean[field].where(clean[field].gt(0))
    nums = clean.loc[:, NUMERIC]
    present = nums.notna().astype("int64")
    sizes = present.T.dot(present)
    corr = nums.corr(method="pearson", min_periods=3)
    p = corr.loc["height_ft", "speed_mph"]
    paired = nums[["height_ft", "speed_mph"]].dropna()
    spearman = paired.rank().corr(min_periods=3).iloc[0, 1]
    sensitivity = None
    if len(paired) >= 4:
        max_index = paired["height_ft"].idxmax()
        without_largest = paired.drop(index=max_index)
        r = without_largest.corr(min_periods=3).iloc[0, 1]
        sensitivity = {
            "omitted_ride": str(clean.loc[max_index, "coaster_name"]),
            "omitted_height_ft": round(float(paired.loc[max_index, "height_ft"]), 2),
            "pairwise_n": len(without_largest),
            "pearson_r": None if pd.isna(r) else round(float(r), 4),
        }
    summary = {
        "input_rows": int(len(raw)),
        "input_columns": int(len(raw.columns)),
        "exact_duplicate_rows_removed": int(len(raw)-len(clean)),
        "retained_rows": int(len(clean)),
        "supplied_positive_height_coverage": old_coverage,
        "normalized_positive_height_coverage": int(clean["height_ft"].notna().sum()),
        "rows_flagged_for_shared_complete_ride_key": possible,
        "missing_by_analysis_column": {
            c: int(clean[c].isna().sum()) for c in dict.fromkeys(NUMERIC + CATEGORICAL)
        },
        "height_speed": {
            "pairwise_n": int(sizes.loc["height_ft", "speed_mph"]),
            "pearson_r": None if pd.isna(p) else round(float(p), 4),
            "spearman_rho": None if pd.isna(spearman) else round(float(spearman), 4),
            "sensitivity_excluding_single_largest_paired_height": sensitivity,
        },
        "fastest_recorded_ride": (
            str(clean.loc[clean["speed_mph"].idxmax(), "coaster_name"])
            if clean["speed_mph"].notna().any() else None
        ),
        "median_recorded_speed_mph": (
            round(float(clean["speed_mph"].median()), 2) if clean["speed_mph"].notna().any() else None
        ),
    }
    return clean, corr, sizes, summary


def write_outputs(clean: pd.DataFrame, corr: pd.DataFrame, sizes: pd.DataFrame, summary: dict, output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    corr.to_csv(output / "pearson_r.csv", float_format="%.4f")
    sizes.to_csv(output / "pairwise_n.csv")
    for field in ("Status", "Location", "Manufacturer", "Type_Main"):
        clean[field].value_counts(dropna=False).rename("rows").to_csv(output / f"{field.lower()}_counts.csv")
    (output / "data_quality.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    both = clean[["height_ft", "speed_mph"]].dropna()
    fig, (scatter, heat) = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    scatter.scatter(both["height_ft"], both["speed_mph"], color="#146c94", alpha=.55, edgecolors="none", s=22)
    scatter.set_xscale("log")
    scatter.set(title=f"Height and speed (paired n={len(both)})", xlabel="Height in feet (log axis)", ylabel="Speed (mph)")
    hm = heat.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")
    labels = ("Speed", "Height", "Inversions", "G-force")
    heat.set_xticks(range(len(labels)), labels, rotation=30, ha="right")
    heat.set_yticks(range(len(labels)), labels)
    for i in range(len(labels)):
        for j in range(len(labels)):
            r = corr.iat[i, j]
            rendered = f"{r:.2f}" if pd.notna(r) else "n/a"
            heat.text(j, i, f"{rendered}\nn={sizes.iat[i, j]}", ha="center", va="center",
                      fontsize=8, color="white" if pd.notna(r) and abs(r) > .65 else "#151b23")
    heat.set_title("Pearson r and paired sample size")
    fig.colorbar(hm, ax=heat, label="Pearson r")
    fig.savefig(output / "coaster_relationships.png", dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    payload = analyze(pd.read_csv(args.dataset))
    write_outputs(*payload, args.out)
    print(json.dumps(payload[-1], indent=2))


if __name__ == "__main__":
    main()
