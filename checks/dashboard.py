from playwright.sync_api import sync_playwright
from pathlib import Path
import csv

with sync_playwright() as pw:
    b = pw.chromium.launch()
    for width in (360, 1280):
        page = b.new_page(viewport={"width": width, "height": 950})
        errors = []
        page.on("pageerror", lambda error: errors.append(str(error)))
        page.goto(Path("docs/index.html").resolve().as_uri())
        assert page.evaluate("document.documentElement.scrollWidth<=innerWidth")
        page.click("summary")
        for model in ("dbn", "gan"):
            page.select_option("#model", model)
            page.click("#reset")
            assert page.inner_text("#acc") == "70.5%"
            assert page.inner_text("#rec") == "0.0%"
            page.set_input_files("#file", f"data/{model}_scores_80.csv")
            page.wait_for_function("document.querySelector('#model').value==='local'")
            with open("data/" + model + "_results_comparison.csv") as fp:
                record = next(csv.DictReader(fp))
            for name, key in [
                ("accuracy", "acc"),
                ("precision", "prec"),
                ("recall", "rec"),
                ("f1", "f1"),
            ]:
                assert page.inner_text("#" + key) == f"{float(record[name]):.1%}"
            page.click("#try")
            assert page.inner_text("#value") == "0.300"
            page.click("#reset")
        page.select_option("#model", "gan")
        page.set_input_files(
            "#file",
            dict(
                name="test.csv",
                mimeType="text/csv",
                buffer=b"label,score\nAttack,0.5\nAttack,0.499\nNormal,0.9\nNormal,0",
            ),
        )
        page.wait_for_function("document.querySelector('#model').value==='local'")
        for key in ["acc", "prec", "rec", "f1"]:
            assert page.inner_text("#" + key) == "50.0%"
        page.set_input_files(
            "#file",
            dict(
                name="bad.csv", mimeType="text/csv", buffer=b"label,score\nAttack,1.2"
            ),
        )
        page.wait_for_selector("#err:not(:empty)")
        assert page.inner_text("#rec") == "50.0%"
        assert not errors, errors
        print(width, "OK")
    b.close()
