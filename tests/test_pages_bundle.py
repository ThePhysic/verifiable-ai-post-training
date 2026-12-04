import json
from pathlib import Path
from urllib.parse import unquote

import pytest

from experiments.build_demo import build


def test_public_demo_contains_only_held_out_evidence_and_working_links(tmp_path):
    build(tmp_path)
    html = (tmp_path / "index.html").read_text(encoding="utf-8")
    data = json.loads(
        html.split('id="study-data" type="application/json">')[1].split("</script>")[0]
    )
    assert data["demo"]
    assert len(data["models"]) == 10
    assert all(len(model["episodes"]) == 96 for model in data["models"])
    links = {data["manifest"], data["registry"], "./evidence/metrics.json"}
    for model in data["models"]:
        links.update(model[key] for key in ("evaluation", "run", "curve_source") if key in model)
    published = {
        path.relative_to(tmp_path).as_posix() for path in tmp_path.rglob("*") if path.is_file()
    }
    assert published == {Path(unquote(link)).as_posix() for link in links} | {
        ".nojekyll",
        "index.html",
        "NOTICE.md",
        "LICENSE.txt",
        "benchmark-summary.pdf",
    }
    with pytest.raises(ValueError, match="empty destination"):
        build(tmp_path)
