"""Package and verify only the files required for the offline presentation."""
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "AI_LAB_CT223H.zip"
paths = [ROOT / name for name in (
    "index.html", "MO_WEB.bat", "demo-web/app.js", "demo-web/styles.css",
    "demo-web/index.html", "demo-web/assets/favicon.svg",
)]
for project in ("01-tim-duong", "02-phan-loai-da", "03-logic"):
    web = ROOT / project / "web"
    paths.extend(file for file in sorted(web.rglob("*")) if file.is_file()
                 and not any(p.startswith(".") or p == "__pycache__" for p in file.relative_to(web).parts))

with ZipFile(OUTPUT, "w", ZIP_DEFLATED) as archive:
    for path in paths:
        archive.write(path, path.relative_to(ROOT))
    archive.writestr("HUONG_DAN.txt", "Giải nén toàn bộ rồi mở index.html hoặc MO_WEB.bat.\n")
with ZipFile(OUTPUT) as archive:
    assert archive.testzip() is None
    for path in paths:
        assert archive.read(path.relative_to(ROOT).as_posix()) == path.read_bytes()
    print(f"{OUTPUT.name}: {len(archive.namelist())} files verified")
