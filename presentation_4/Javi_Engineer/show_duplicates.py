"""
show_duplicates.py - picture sheets of every group of identical patches.

Reads metadata/duplicates/all_patch_hashes.csv (written by check_duplicates.py --all)
and draws one PNG sheet per stain-slice that has duplicates. Each row of a sheet is
one group of identical images: every copy side by side, labelled with its patch number.
The first copy (the one that is kept) has a green border; the extra copies are red.

Also writes index.html (all sheets on one page, worst slices first) and a zip of the
whole folder so it can be downloaded from Quest in one file.

Nothing is deleted or changed - this only reads the PNGs.

Usage (from Presentation2_base_code):
    PY=/projects/e32998/env/bin/python
    $PY show_duplicates.py                       # every slice with duplicates
    $PY show_duplicates.py --case 57             # one case
    $PY show_duplicates.py --case 57 --slice match_2 --stain "h&e"
    $PY show_duplicates.py --top 20              # only the 20 worst slices
"""
import argparse
import html
import re
import shutil
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont

THUMB = 112        # thumbnail size in px
PAD = 6
LABEL_H = 16
ROW_LABEL_W = 150
MAX_COPIES_SHOWN = 10   # a group larger than this is cut, with "+N more" written


def font(size=12):
    for f in ["DejaVuSans.ttf", "/usr/share/fonts/dejavu/DejaVuSans.ttf",
              "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"]:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def thumb(path):
    try:
        im = Image.open(path).convert("RGB")
    except Exception:
        im = Image.new("RGB", (THUMB, THUMB), (220, 220, 220))
        ImageDraw.Draw(im).text((8, THUMB // 2 - 6), "unreadable", fill=(120, 0, 0), font=font(11))
        return im
    im.thumbnail((THUMB, THUMB))
    canvas = Image.new("RGB", (THUMB, THUMB), (255, 255, 255))
    canvas.paste(im, ((THUMB - im.width) // 2, (THUMB - im.height) // 2))
    return canvas


def draw_sheet(groups, title, out_png):
    """groups: list of DataFrames, each one group of identical patches (sorted by patch_idx)."""
    f, fb = font(11), font(14)
    widest = min(max(len(g) for g in groups), MAX_COPIES_SHOWN)
    cell_w = THUMB + PAD
    W = ROW_LABEL_W + widest * cell_w + PAD + 60
    row_h = THUMB + LABEL_H + PAD * 2
    H = 40 + len(groups) * row_h
    sheet = Image.new("RGB", (W, H), (255, 255, 255))
    d = ImageDraw.Draw(sheet)
    d.text((PAD, 10), title, fill=(0, 0, 0), font=fb)
    for r, g in enumerate(groups):
        y = 40 + r * row_h
        idxs = g["patch_idx"].tolist()
        d.text((PAD, y + 8), f"group {r + 1}", fill=(0, 0, 0), font=f)
        d.text((PAD, y + 24), f"{len(g)} identical", fill=(90, 90, 90), font=f)
        d.text((PAD, y + 40), f"md5 {g['md5'].iloc[0][:8]}", fill=(130, 130, 130), font=f)
        for c, (_, row) in enumerate(g.head(MAX_COPIES_SHOWN).iterrows()):
            x = ROW_LABEL_W + c * cell_w
            sheet.paste(thumb(row["png_path"]), (x, y + PAD))
            colour = (30, 140, 60) if c == 0 else (200, 40, 40)
            d.rectangle([x - 2, y + PAD - 2, x + THUMB + 1, y + PAD + THUMB + 1], outline=colour, width=3)
            tag = "keep" if c == 0 else "copy"
            d.text((x, y + PAD + THUMB + 3), f"patch {row['patch_idx']} ({tag})", fill=colour, font=f)
        if len(g) > MAX_COPIES_SHOWN:
            x = ROW_LABEL_W + MAX_COPIES_SHOWN * cell_w
            d.text((x, y + THUMB // 2), f"+{len(g) - MAX_COPIES_SHOWN} more", fill=(200, 40, 40), font=f)
    sheet.save(out_png)


def safe(s):
    return re.sub(r"[^A-Za-z0-9_.-]+", "-", str(s))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hashes", default="metadata/duplicates/all_patch_hashes.csv")
    ap.add_argument("--out", default="metadata/duplicates/sheets")
    ap.add_argument("--case", type=int)
    ap.add_argument("--stain")
    ap.add_argument("--slice")
    ap.add_argument("--top", type=int, help="only the N slices with the most extra copies")
    ap.add_argument("--no_zip", action="store_true")
    a = ap.parse_args()

    df = pd.read_csv(a.hashes).dropna(subset=["md5"])
    if a.case is not None:
        df = df[df["case_id"] == a.case]
    if a.stain:
        df = df[df["stain"].str.lower() == a.stain.lower()]
    if a.slice:
        df = df[df["slice_id"] == a.slice]

    key = ["case_id", "stain", "slice_id", "md5"]
    df["copies"] = df.groupby(key)["patch_id"].transform("size")
    dup = df[df["copies"] > 1].sort_values(["case_id", "stain", "slice_id", "patch_idx"])
    if dup.empty:
        print("no identical patches found for that selection")
        return

    slices = (dup.groupby(["case_id", "stain", "slice_id"])
              .agg(patches=("patch_id", "size"), groups=("md5", "nunique")).reset_index())
    slices["extra_copies"] = slices["patches"] - slices["groups"]
    slices = slices.sort_values("extra_copies", ascending=False)
    if a.top:
        slices = slices.head(a.top)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, s in enumerate(slices.itertuples(index=False), 1):
        part = dup[(dup.case_id == s.case_id) & (dup.stain == s.stain) & (dup.slice_id == s.slice_id)]
        # groups in the order they appear in the slice
        groups = [g for _, g in sorted(part.groupby("md5"), key=lambda kv: kv[1]["patch_idx"].min())]
        name = f"case{s.case_id}_{safe(s.stain)}_{safe(s.slice_id)}.png"
        title = (f"Case {s.case_id} | {s.stain} | {s.slice_id} | "
                 f"{s.extra_copies} extra copies in {s.groups} groups")
        draw_sheet(groups, title, out / name)
        runs = "; ".join("=".join(str(x) for x in g["patch_idx"]) for g in groups)
        rows.append((s, name, runs))
        print(f"[{i}/{len(slices)}] {name}  ({s.extra_copies} extra copies)")

    # index.html
    body = []
    for s, name, runs in rows:
        body.append(
            f"<h2>Case {s.case_id} &middot; {html.escape(str(s.stain))} &middot; {html.escape(str(s.slice_id))}"
            f" &mdash; {s.extra_copies} extra copies</h2>"
            f"<p class='runs'>Identical patch numbers: {html.escape(runs)}</p>"
            f"<img src='{html.escape(name)}' loading='lazy'>")
    total = int(slices["extra_copies"].sum())
    (out / "index.html").write_text(
        "<!DOCTYPE html><html><head><meta charset='utf-8'><title>Identical patches</title>"
        "<style>body{font-family:sans-serif;margin:24px;max-width:1500px}"
        "img{max-width:100%;border:1px solid #ddd}h2{font-size:16px;margin-top:32px}"
        ".runs{color:#555;font-size:13px}</style></head><body>"
        f"<h1>Identical patches</h1><p>{len(slices)} stain-slices, {total} extra copies. "
        "Green border = first copy (kept); red = extra copy. Worst slices first.</p>"
        + "".join(body) + "</body></html>")
    print(f"\nwrote {len(rows)} sheets and index.html to {out}/")

    if not a.no_zip:
        z = shutil.make_archive(str(out), "zip", root_dir=out)
        print(f"zipped to {z}  (download this one file)")


if __name__ == "__main__":
    main()