"""Optional Chromium checks for the standalone research replay.

Use an existing Chromium executable and the Python Playwright package.
No network, shared browser profile, or web server is required.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from playwright.sync_api import sync_playwright

DEFAULT = Path(__file__).resolve().parents[2] / "reports" / "download-lab.html"


def check(browser, html, width, height):
    page = browser.new_page(viewport={"width": width, "height": height}, device_scale_factor=1)
    errors = []
    requests = []
    page.on("pageerror", lambda err: errors.append(str(err)))
    page.on("console", lambda msg: errors.append(msg.text) if msg.type == "error" else None)
    page.on("request", lambda req: requests.append(req.url))
    page.set_content(html, wait_until="load")
    assert not errors, errors
    assert page.locator("#certCount").inner_text() == "179"
    assert page.locator("#matrix button").count() == 192
    for name in ("proof", "transfer", "forecast", "preview"):
        page.locator("[data-page=" + name + "]").click()
        assert page.locator("#" + name).is_visible()
        assert page.evaluate("document.documentElement.scrollWidth <= window.innerWidth"), (
            width,
            name,
        )
    page.locator("[data-page=transfer]").click()
    page.locator("#source").select_option("3")
    page.locator('[data-event="2"]').click()
    assert page.locator("#fileState").inner_text() == "Digest mismatch"
    page.locator("[data-page=forecast]").click()
    page.locator("#size").select_option("pythia-31m")
    page.locator("#estimator").select_option("ridge")
    page.locator("#rows").select_option("16")
    page.locator("#step").press("End")
    assert page.locator("#trainingStep").inner_text() == "143,000"
    page.locator("[data-page=preview]").click()
    page.locator("#model").select_option("SmolLM2-135M")
    page.locator('[data-level="4"]').click()
    assert page.locator("#agreement").inner_text() == "37.0%"
    page.locator('[data-level="16"]').click()
    assert page.locator("#agreement").inner_text() == "100.0%"
    page.locator("#rate").press("End")
    assert page.locator("#timeSummary").inner_text().endswith("late.")
    page.locator("[data-page=proof]").click()
    page.locator("#order").select_option("adaptive")
    assert page.locator("#certCount").inner_text() == "181"
    page.locator("#order").select_option("natural")
    assert page.locator("#certCount").inner_text() == "149"
    page.locator("#budget").press("End")
    assert page.locator("#certCount").inner_text() == "192"
    page.locator("#matrix button").first.press("ArrowRight")
    assert page.locator("#itemNum").inner_text() == "Request 2 / 192"
    assert not requests and not errors, (requests, errors)
    page.close()
    print("PASS", width, height, "no requests")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--chromium", required=True)
    cli.add_argument("--file", type=Path, default=DEFAULT)
    args = cli.parse_args()
    with sync_playwright() as runtime:
        browser = runtime.chromium.launch(executable_path=args.chromium, headless=True)
        try:
            for w, h in [(1350, 1000), (375, 812), (768, 1040), (320, 700)]:
                check(browser, args.file.read_text(), w, h)
        finally:
            browser.close()
