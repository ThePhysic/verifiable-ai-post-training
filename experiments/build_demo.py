"""Build the Pages demo from the frozen study and selected evidence files."""

import argparse
import shutil
from pathlib import Path

from verirl.explorer import collect, render
from verirl.learning.audit import audit
from verirl.learning.study import digest, read

RELEASE = Path("experiments/release")
MANIFEST_SHA256 = "ad1c5f4b211504e85176470c139db4236db01dbd729cc46e4fc984349cb31872"


def build(output: Path) -> None:
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise ValueError("Provide an empty destination")
    if digest(read(RELEASE / "manifest.json")) != MANIFEST_SHA256:
        raise ValueError("This public demo is scoped to the frozen v1 study")
    audit(RELEASE)
    index = output / "index.html"
    evidence = output / "evidence"
    data = collect(RELEASE, RELEASE.parent / "index.html")
    registry = read(RELEASE / "registry.json")
    files = {"manifest.json", "registry.json", "metrics.json"}
    for entry in registry["variants"].values():
        files.add(entry["evaluation"])
        if "run" in entry:
            files.add(entry["run"])
            files.add(Path(entry["run"]).with_name("curve.json").as_posix())
    for relative in sorted(files):
        source = (RELEASE / relative).resolve()
        if not source.is_relative_to(RELEASE.resolve()) or source.suffix != ".json":
            raise ValueError(f"Invalid public evidence path {relative}")
        target = evidence / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)

    def public_link(link: str) -> str:
        return link.replace("./release/", "./evidence/", 1)

    for key in ("manifest", "registry"):
        data[key] = public_link(data[key])
    for model in data["models"]:
        for key in ("evaluation", "run", "curve_source"):
            if key in model:
                model[key] = public_link(model[key])
    data["demo"] = True
    index.write_text(render(data), encoding="utf-8", newline="\n")
    (output / ".nojekyll").touch()
    shutil.copyfile("reports/benchmark-summary.pdf", output / "benchmark-summary.pdf")
    shutil.copyfile("NOTICE.md", output / "NOTICE.md")
    shutil.copyfile("LICENSE", output / "LICENSE.txt")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    build(parser.parse_args().out)
