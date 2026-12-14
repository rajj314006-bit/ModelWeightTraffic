"""Regenerate the README figure using published whole-model measurements."""

from __future__ import annotations

import json
from html import escape
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INK, MUTED, TEAL, RUST = "#112e34", "#37555b", "#00685b", "#a13f15"
W, H = 920, 392


def draw(records):
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}" role="img" aria-labelledby="title desc">',
        '<title id="title">What changes near an exact checkpoint?</title>',
        '<desc id="desc">The receiver matches all 247,680 parameters at update 128. All 12,884 next-byte choices agree with the small release then. The model agrees with 72 of 192 routing decisions made by a separate 3B service.</desc>',
        '<rect width="100%" height="100%" rx="12" fill="#f5f8f6"/>',
        '<g font-family="Arial, Helvetica, sans-serif" font-variant-numeric="tabular-nums">',
    ]

    def text(x, y, s, size=16, color=INK, weight=400, anchor="start"):
        svg.append(
            f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{color}">{escape(str(s))}</text>'
        )

    def rect(x, y, w, height, color, radius=2):
        svg.append(
            f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{height}" rx="{radius}" fill="{color}"/>'
        )

    text(30, 39, "The moment a local model matches", 26, INK, 700)
    text(
        30,
        68,
        "Same receiver, same held-out requests. The two comparisons have different targets.",
        17,
        MUTED,
    )
    for x, title in [
        (30, "Update"),
        (128, "Weights"),
        (270, "Next byte vs. local release"),
        (625, "Queue vs. 3B service"),
    ]:
        text(x, 112, title, 16, MUTED, 700)
    rect(30, 124, 860, 1, "#c6d8d3", 0)
    for j, step in enumerate((112, 127, 128, 129, 144)):
        val = records[f"base_{step:03d}"]
        y = 152 + 39 * j
        if val["same"]:
            rect(16, y - 24, 888, 36, "#dceee6", 5)
        text(30, y, step, 17, INK, 700 if val["same"] else 400)
        text(
            128,
            y,
            "Exact" if val["same"] else "Different",
            16,
            TEAL if val["same"] else MUTED,
            700 if val["same"] else 400,
        )
        for x, w, count, n, color in [
            (270, 186, val["matching_bytes"], val["n_bytes"], TEAL),
            (625, 148, val["matches_teacher"], val["n_labels"], RUST),
        ]:
            rect(x, y - 13, w, 13, "#d6e1df")
            rect(x, y - 13, w * count / n, 13, color)
            text(x + w + 11, y, f"{count:,} / {n:,}", 16, color, 600)
    rect(30, 330, 860, 1, "#c6d8d3", 0)
    text(
        30,
        363,
        "At step 127, the mean Theta cosine was 0.999619. The next byte still differed at 3,878 positions.",
        16,
        MUTED,
    )
    svg.append("</g></svg>")
    return "\n".join(svg) + "\n"


if __name__ == "__main__":
    values = json.loads((ROOT / "results/byte-space.json").read_text())
    if (
        round(values["base_127"]["mean"], 6) != 0.999619
        or values["base_127"]["matching_bytes"] != 9006
    ):
        raise ValueError("Measurements changed. Review the caption.")
    (ROOT / "docs/formation.svg").write_text(draw(values), encoding="utf-8")
