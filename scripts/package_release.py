"""Create a source-only release ZIP, with per-file hashes and no local secrets."""

import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


def included(path: Path, root: Path) -> bool:
    """Do not distribute environments, raw provider data, caches, logs or credentials."""
    relative = path.relative_to(root)
    ignored = {
        ".git",
        ".venv",
        "node_modules",
        ".next",
        "__pycache__",
        ".pytest_cache",
        ".ruff_cache",
        "build",
        "dist",
        "htmlcov",
    }
    if any(part in ignored or part.endswith(".egg-info") for part in relative.parts):
        return False
    if relative.parts[0] in {"data", "artifacts"} and path.name != ".gitkeep":
        return False
    if (
        path.name == ".env"
        or path.name.endswith(".local")
        or path.suffix in {".pyc", ".log", ".zip", ".tsbuildinfo"}
    ):
        return False
    return path.name not in {".coverage", "RELEASE_MANIFEST.json"}


def main() -> None:
    """Package and verify bytes; fail if the generated local secrets occur anywhere."""
    root = Path(__file__).resolve().parents[1]
    paths = sorted(p for p in root.rglob("*") if p.is_file() and included(p, root))
    manifest = {
        "project": "PitchPulse ML",
        "version": "1.0.0",
        "kind": "source-only; no trained weights or provider datasets",
        "files": {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
    }
    (root / "RELEASE_MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    paths.append(root / "RELEASE_MANIFEST.json")
    archive = root.parent / "PitchPulse-ML.zip"
    with ZipFile(archive, "w", ZIP_DEFLATED, compresslevel=9) as output:
        for path in paths:
            entry = ZipInfo(
                "pitchpulse-ml/" + path.relative_to(root).as_posix(), date_time=(2026, 11, 28, 0, 0, 0)
            )
            entry.compress_type = ZIP_DEFLATED
            output.writestr(entry, path.read_bytes())
    secrets = []
    if (root / ".env").exists():
        for line in (root / ".env").read_text(encoding="utf-8").splitlines():
            if line.startswith(("POSTGRES_PASSWORD=", "ADMIN_TOKEN=")):
                secrets.append(line.split("=", 1)[1].encode())
    with ZipFile(archive) as result:
        assert result.testzip() is None
        for entry in result.infolist():
            payload = result.read(entry)
            assert not any(secret and secret in payload for secret in secrets), (
                "A local secret entered the release"
            )
            name = entry.filename.removeprefix("pitchpulse-ml/")
            if name in manifest["files"]:
                assert hashlib.sha256(payload).hexdigest() == manifest["files"][name]
    digest = hashlib.sha256(archive.read_bytes()).hexdigest()
    archive.with_suffix(".zip.sha256").write_text(digest + "  " + archive.name + "\n", encoding="ascii")
    print(
        json.dumps(
            {"archive": str(archive), "files": len(paths), "bytes": archive.stat().st_size, "sha256": digest}
        )
    )


if __name__ == "__main__":
    main()
