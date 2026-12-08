"""
check_duplicates.py - check whether a case's slices were patched twice (task 1 of the
"duplicate patches in case 19" slide).

Follows the slide's three steps:
  1 Count    patches in every stain-slice of the case
  2 Compare  find slices with equal counts, then compare their patches directly:
             - same image sizes in the same order?   (cheap, from the patches table)
             - byte-identical PNG files?             (definitive: MD5 of every PNG)
             The MD5 check also catches duplicates whose counts differ.
  3 Report   print a summary and write <out>/duplicates_case<id>.csv listing every
             duplicate pair, so the extra copies can be deleted next quarter.

Read-only: it opens the PNGs to hash them but never changes or deletes anything.

Usage (from Presentation2_base_code, team environment active):
    python check_duplicates.py --case 19
    python check_duplicates.py --case 19 --all_cases_counts     # also: equal counts in every case
    python check_duplicates.py --all                            # every case (run via check_duplicates.sbatch)

--all writes, to <out>/ (default metadata/duplicates/):
    all_summary_by_case.csv     one row per case: patches, duplicate copies, % of the case, worst slice
    all_summary_by_slice.csv    one row per stain-slice that has duplicates, with the typical gap
                                between a patch and its copy (e.g. 24 = the same stretch patched twice)
    all_delete_list.csv         every extra copy (the first copy of each image is kept)
    all_cross_slice.csv         images that appear in more than one slice or case
    all_patch_hashes.csv        MD5 of every patch (reused by later runs with --reuse_hashes)
"""
import argparse
import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import pandas as pd


def md5(path, chunk=1 << 20):
    try:
        h = hashlib.md5()
        with open(path, "rb") as f:
            for b in iter(lambda: f.read(chunk), b""):
                h.update(b)
        return h.hexdigest()
    except OSError:
        return None  # unreadable file: reported separately


def hash_all(paths, workers):
    t0, out = time.time(), []
    with ThreadPoolExecutor(max_workers=workers) as ex:
        for i, h in enumerate(ex.map(md5, paths), 1):
            out.append(h)
            if i % 10000 == 0:
                print(f"  {i:,} / {len(paths):,} hashed ({time.time() - t0:.0f}s)", flush=True)
    return out


def run_all(a):
    """Within-slice duplicates (and images shared across slices/cases) for every case."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    hash_file = out / "all_patch_hashes.csv"

    df = pd.read_parquet(a.patches)
    df = df[df["exclude_reason"].isna() & df["png_path"].notna()].copy()
    cols = ["patch_id", "case_id", "stain", "slice_id", "patch_idx", "png_path"]
    df = df[cols].sort_values(["case_id", "stain", "slice_id", "patch_idx"]).reset_index(drop=True)

    if a.reuse_hashes and hash_file.exists():
        old = pd.read_csv(hash_file, usecols=["patch_id", "md5"])
        df = df.merge(old, on="patch_id", how="left")
        todo = df["md5"].isna()
        print(f"reusing {int((~todo).sum()):,} hashes from {hash_file}")
    else:
        df["md5"] = None
        todo = pd.Series(True, index=df.index)
    if todo.any():
        print(f"hashing {int(todo.sum()):,} PNG files with {a.workers} threads ...")
        df.loc[todo, "md5"] = hash_all(df.loc[todo, "png_path"].tolist(), a.workers)
    unreadable = df[df["md5"].isna()]
    df.to_csv(hash_file, index=False)
    df = df[df["md5"].notna()]

    # within-slice duplicates: the same image twice in one stain-slice
    key = ["case_id", "stain", "slice_id", "md5"]
    df["copies"] = df.groupby(key)["patch_id"].transform("size")
    dup = df[df["copies"] > 1].copy()
    dup["keep"] = ~dup.duplicated(key, keep="first")  # first patch (lowest number) is kept
    first_idx = dup.groupby(key)["patch_idx"].transform("min")
    dup["gap_to_first"] = dup["patch_idx"] - first_idx
    delete = dup[~dup["keep"]]

    # slices
    if len(dup):
        sl = (dup.groupby(["case_id", "stain", "slice_id"])
              .agg(patches_in_dup_groups=("patch_id", "size"),
                   extra_copies=("keep", lambda k: int((~k).sum())),
                   largest_group=("copies", "max"),
                   typical_gap=("gap_to_first", lambda g: int(g[g > 0].mode().iloc[0]) if (g > 0).any() else 0))
              .reset_index())
        sl_n = df.groupby(["case_id", "stain", "slice_id"]).size().rename("slice_patches").reset_index()
        sl = sl.merge(sl_n, on=["case_id", "stain", "slice_id"])
        sl["pct_of_slice"] = (100 * sl["extra_copies"] / sl["slice_patches"]).round(1)
        sl = sl.sort_values("extra_copies", ascending=False)
    else:
        sl = pd.DataFrame(columns=["case_id", "stain", "slice_id", "extra_copies"])

    # cases
    case = df.groupby("case_id").agg(n_patches=("patch_id", "size"),
                                     n_stain_slices=("slice_id", lambda s: 0)).drop(columns="n_stain_slices")
    case["n_stain_slices"] = df.groupby(["case_id", "stain", "slice_id"]).size().groupby(level=0).size()
    case["extra_copies"] = delete.groupby("case_id").size().reindex(case.index, fill_value=0)
    case["slices_with_duplicates"] = sl.groupby("case_id").size().reindex(case.index, fill_value=0) \
        if len(sl) else 0
    case["pct_extra"] = (100 * case["extra_copies"] / case["n_patches"]).round(2)
    if len(sl):
        worst = sl.sort_values("extra_copies", ascending=False).drop_duplicates("case_id").set_index("case_id")
        case["worst_slice"] = (worst["stain"] + "/" + worst["slice_id"]).reindex(case.index)
        case["worst_slice_copies"] = worst["extra_copies"].reindex(case.index).fillna(0).astype(int)
    case = case.reset_index().sort_values("extra_copies", ascending=False)

    # images shared between different slices or different cases (should not happen)
    uniq = df.drop_duplicates(["md5", "case_id", "stain", "slice_id"])
    places = pd.DataFrame({
        "n_slices": uniq.groupby("md5").size(),
        "n_cases": uniq.groupby("md5")["case_id"].nunique(),
    }).rename_axis(None).reset_index().rename(columns={"index": "md5"})  # md5 as a plain column
    shared = places[places["n_slices"] > 1]
    cross = df[df["md5"].isin(shared["md5"])].merge(shared, on="md5", how="left") \
        .sort_values(["md5", "case_id", "stain", "slice_id"])

    # write
    case.to_csv(out / "all_summary_by_case.csv", index=False)
    sl.to_csv(out / "all_summary_by_slice.csv", index=False)
    delete[["patch_id", "case_id", "stain", "slice_id", "patch_idx", "gap_to_first", "md5", "png_path"]] \
        .to_csv(out / "all_delete_list.csv", index=False)
    cross[["patch_id", "case_id", "stain", "slice_id", "patch_idx", "md5", "n_slices", "n_cases"]] \
        .to_csv(out / "all_cross_slice.csv", index=False)

    # report
    n, nd = len(df), len(delete)
    affected = case[case["extra_copies"] > 0]
    print(f"\nALL CASES: {n:,} patches in {case.shape[0]} cases")
    print(f"  extra copies (same image twice in one slice): {nd:,} ({100 * nd / n:.2f}% of all patches)")
    print(f"  cases affected: {len(affected)} of {case.shape[0]}  |  "
          f"stain-slices affected: {len(sl)}")
    if len(sl):
        gaps = sl.loc[sl["typical_gap"] > 0, "typical_gap"]
        print(f"  typical gap between a patch and its copy: median {gaps.median():.0f} patches "
              f"(same stretch of tissue patched twice)")
        big = sl[sl["largest_group"] > 3]
        if len(big):
            print(f"  {len(big)} slices have an image repeated more than 3 times "
                  f"(often a blank/background square - worth a look)")
    print(f"  images shared between different slices or cases: {cross['md5'].nunique():,}")
    if len(unreadable):
        print(f"  unreadable PNGs: {len(unreadable)} (listed in all_patch_hashes.csv with no md5)")
    print("\ncases with the most extra copies:")
    show = ["case_id", "n_patches", "extra_copies", "pct_extra", "slices_with_duplicates", "worst_slice",
            "worst_slice_copies"]
    print(affected[[c for c in show if c in affected]].head(15).to_string(index=False) if len(affected) else "  none")
    print(f"\nwrote {out}/all_summary_by_case.csv, all_summary_by_slice.csv, all_delete_list.csv, "
          f"all_cross_slice.csv, all_patch_hashes.csv")


def main(a):
    df = pd.read_parquet(a.patches)
    df = df[df["case_id"] == a.case].copy()
    if df.empty:
        raise SystemExit(f"case {a.case} has no patches in {a.patches}")
    df = df.sort_values(["stain", "slice_id", "patch_idx"])

    # 1 Count
    counts = df.groupby(["stain", "slice_id"]).size().rename("n_patches").reset_index()
    print(f"STEP 1 - COUNT: case {a.case} has {len(counts)} patched stain-slices, "
          f"{len(df):,} patches")
    print(counts.to_string(index=False))

    # 2 Compare
    print(f"\nhashing {len(df):,} PNG files ...")
    df["md5"] = [md5(p) for p in df["png_path"]]
    has_size = "side_px" in df.columns

    slices = {k: g for k, g in df.groupby(["stain", "slice_id"])}
    rows = []
    for (ka, ga), (kb, gb) in combinations(slices.items(), 2):
        # equal counts only matter within a stain (different stains can't be the same patching
        # run); shared images are checked across every pair, stains included
        same_count = len(ga) == len(gb) and ka[0] == kb[0]
        shared = set(ga["md5"]) & set(gb["md5"])
        if not same_count and not shared:
            continue
        same_sizes = (has_size and same_count and
                      list(ga["side_px"].round(1)) == list(gb["side_px"].round(1)))
        frac = len(shared) / max(len(ga), len(gb))
        verdict = ("DUPLICATE" if frac >= 0.95 else
                   "partial overlap" if shared else
                   "same count, different images")
        rows.append(dict(case_id=a.case, stain_a=ka[0], slice_a=ka[1], n_a=len(ga),
                         stain_b=kb[0], slice_b=kb[1], n_b=len(gb),
                         equal_count=same_count, same_size_sequence=same_sizes,
                         identical_images=len(shared), pct_identical=round(100 * frac, 1),
                         verdict=verdict))
    pairs = pd.DataFrame(rows)

    # within-slice duplicates (the same image saved twice inside one slice)
    within = df[df.duplicated(["stain", "slice_id", "md5"], keep=False)]

    # 3 Report
    Path(a.out).mkdir(parents=True, exist_ok=True)
    print("\nSTEP 2 - COMPARE: slice pairs with equal counts or shared images")
    print(pairs.to_string(index=False) if len(pairs) else "  none")
    dups = pairs[pairs["verdict"] == "DUPLICATE"] if len(pairs) else pairs
    extra = int(dups["n_b"].sum()) if len(dups) else 0

    print("\nSTEP 3 - REPORT")
    if len(dups):
        print(f"  {len(dups)} slice pairs are duplicates (>= 95% byte-identical images).")
        print(f"  Keeping one copy of each would remove {extra:,} of case {a.case}'s "
              f"{len(df):,} patches ({100 * extra / len(df):.0f}%), leaving "
              f"{len(counts) - len(dups)} unique stain-slices.")
        for r in dups.itertuples():
            print(f"    {r.stain_a}/{r.slice_a}  ==  {r.stain_b}/{r.slice_b}   "
                  f"({r.n_a} patches, {r.identical_images} identical)")
    else:
        print("  no duplicated slices found")
    if len(within):
        print(f"  also: {len(within)} patches are byte-identical to another patch in the same slice:")
        per = within.groupby(["stain", "slice_id"]).size().sort_values(ascending=False)
        for (st, sl), n in per.items():
            g = within[(within.stain == st) & (within.slice_id == sl)].sort_values("patch_idx")
            twins = g.groupby("md5")["patch_idx"].apply(lambda s: tuple(sorted(s))).tolist()
            shown = ", ".join(f"{a}={b}" for a, b, *_ in twins[:4]) + (" ..." if len(twins) > 4 else "")
            print(f"    {st}/{sl}: {n} patches in {len(twins)} groups  (patch numbers {shown})")
        within[["patch_id", "stain", "slice_id", "patch_idx", "md5"]].sort_values(["md5", "patch_idx"]) \
            .to_csv(Path(a.out) / f"within_slice_duplicates_case{a.case}.csv", index=False)
    cand = pairs[pairs["verdict"] == "same count, different images"] if len(pairs) else pairs
    if len(cand):
        print(f"  {len(cand)} pairs have equal counts but different files: likely the same slice "
              "patched twice with a different run. Open one patch from each to compare by eye.")

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / f"duplicates_case{a.case}.csv"
    pairs.to_csv(f, index=False)
    df[["patch_id", "stain", "slice_id", "patch_idx", "md5", "png_path"]] \
        .to_csv(out / f"patch_hashes_case{a.case}.csv", index=False)
    print(f"\nwrote {f}\nwrote {out / f'patch_hashes_case{a.case}.csv'}")

    if a.all_cases_counts:
        allp = pd.read_parquet(a.patches)
        allp = allp[allp["exclude_reason"].isna()]
        c = allp.groupby(["case_id", "stain", "slice_id"]).size().rename("n").reset_index()
        eq = c[c.duplicated(["case_id", "stain", "n"], keep=False) & (c["n"] > 20)]
        print(f"\nother cases with equal-count stain-slices (n > 20; worth a hash check):")
        print(eq.groupby("case_id").size().rename("slices_with_a_twin").to_string()
              if len(eq) else "  none")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--patches", default="metadata/patches_v1.parquet")
    ap.add_argument("--case", type=int, default=19)
    ap.add_argument("--out", default="metadata/duplicates")
    ap.add_argument("--all_cases_counts", action="store_true",
                    help="also list other cases that have stain-slices with equal patch counts")
    ap.add_argument("--all", action="store_true", help="check every case (within-slice duplicates)")
    ap.add_argument("--workers", type=int, default=8, help="threads for hashing (--all)")
    ap.add_argument("--reuse_hashes", action="store_true",
                    help="reuse all_patch_hashes.csv from an earlier --all run (only new patches are hashed)")
    args = ap.parse_args()
    run_all(args) if args.all else main(args)