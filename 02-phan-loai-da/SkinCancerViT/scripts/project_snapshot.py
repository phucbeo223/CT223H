"""Build and restore a complete, checksummed project snapshot using only Python."""

import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import tarfile


SKIP_DIRS = {".git", ".venv", "__pycache__", ".ruff_cache", ".gradio", ".project-backup"}
MANIFEST = "PROJECT_SNAPSHOT.json"
PART_SIZE = 1_000_000_000


class PartsWriter:
    def __init__(self, directory):
        self.directory = directory
        self.stream = None
        self.size = 0
        self.digest = None
        self.parts = []

    def finish_part(self):
        if self.stream:
            self.stream.close()
            self.parts.append({"name": self.name, "size": self.size, "sha256": self.digest.hexdigest()})
            print(f"Completed {self.name}: {self.size:,} bytes", flush=True)
            self.stream = None

    def write(self, data):
        original_size = len(data)
        while data:
            if self.stream is None:
                self.name = f"project-snapshot.tar.gz.part{len(self.parts) + 1:03d}"
                self.stream = (self.directory / self.name).open("wb")
                self.size = 0
                self.digest = hashlib.sha256()
            block = data[:PART_SIZE - self.size]
            self.stream.write(block)
            self.digest.update(block)
            self.size += len(block)
            data = data[len(block):]
            if self.size == PART_SIZE:
                self.finish_part()
        return original_size

    def flush(self):
        if self.stream:
            self.stream.flush()


class HashReader:
    def __init__(self, stream):
        self.stream = stream
        self.digest = hashlib.sha256()

    def read(self, size=-1):
        data = self.stream.read(size)
        self.digest.update(data)
        return data


def build(root):
    output = root / ".project-backup"
    output.mkdir(exist_ok=True)
    if list(output.glob("project-snapshot.tar.gz.part*")):
        raise RuntimeError("Snapshot parts already exist; use a new staging directory before rebuilding.")
    paths = []
    for directory, folders, files in os.walk(root):
        folders[:] = sorted(name for name in folders if name not in SKIP_DIRS)
        for name in sorted(files):
            path = Path(directory) / name
            if name == ".git" or name.startswith("~$") or name.endswith((".pyc", ".pyo")):
                continue
            if path == root / MANIFEST or path.is_symlink():
                continue
            paths.append(path)
    total = sum(path.stat().st_size for path in paths)
    print(f"Snapshot: {len(paths):,} files, {total:,} bytes", flush=True)
    splitter = PartsWriter(output)
    inventory = []
    processed = 0
    with gzip.GzipFile(filename="", mode="wb", fileobj=splitter, compresslevel=1, mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w|", dereference=True) as archive:
            for path in paths:
                relative = path.relative_to(root).as_posix()
                before = path.stat()
                info = archive.gettarinfo(str(path), arcname=relative)
                if not info.isfile():
                    raise RuntimeError(f"Unsupported snapshot entry: {relative}")
                with path.open("rb") as source:
                    reader = HashReader(source)
                    archive.addfile(info, reader)
                after = path.stat()
                if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                    raise RuntimeError(f"File changed during snapshot: {relative}")
                inventory.append({"path": relative, "size": before.st_size, "sha256": reader.digest.hexdigest()})
                processed += before.st_size
                if len(inventory) % 1000 == 0 or before.st_size > 100_000_000:
                    print(f"Packed {len(inventory):,}/{len(paths):,} files; {processed / 2**30:.2f}/{total / 2**30:.2f} GiB", flush=True)
    splitter.finish_part()
    manifest = {
        "format": "split-tar-gzip-v1",
        "repository": "https://github.com/phucbeo223/SkinCancerViT-Research",
        "release": "project-snapshot-2026-11-28",
        "excluded_directories": sorted(SKIP_DIRS),
        "excluded_files": [".git", "~$*", "*.pyc", "*.pyo", MANIFEST, "symbolic links"],
        "file_count": len(inventory),
        "total_file_bytes": total,
        "parts": splitter.parts,
        "files": inventory,
    }
    (root / MANIFEST).write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Finished: {len(splitter.parts)} parts; manifest written to {MANIFEST}", flush=True)


def restore(root, assets, destination):
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    # Check every part before modifying the destination.
    for part in manifest["parts"]:
        path = assets / part["name"]
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while block := stream.read(1024 * 1024):
                digest.update(block)
        actual = digest.hexdigest()
        if path.stat().st_size != part["size"] or actual != part["sha256"]:
            raise RuntimeError(f"Snapshot part failed verification: {path.name}")
        print(f"Verified {path.name}", flush=True)
    destination.mkdir(parents=True, exist_ok=True)
    # Keep compressed parts as separate files and expose them as one read stream.
    class PartsReader:
        def __init__(self):
            self.paths = iter(assets / part["name"] for part in manifest["parts"])
            self.stream = None

        def read(self, size):
            blocks = []
            while size:
                if self.stream is None:
                    path = next(self.paths, None)
                    if path is None:
                        break
                    self.stream = path.open("rb")
                block = self.stream.read(size)
                if not block:
                    self.stream.close()
                    self.stream = None
                    continue
                blocks.append(block)
                size -= len(block)
            return b"".join(blocks)

    expected = {entry["path"]: entry for entry in manifest["files"]}
    restored = set()
    with tarfile.open(fileobj=PartsReader(), mode="r|gz") as archive:
        for member in archive:
            if member.name not in expected or not member.isfile():
                raise RuntimeError(f"Unexpected archive entry: {member.name}")
            path = (destination / member.name).resolve()
            if not path.is_relative_to(destination.resolve()):
                raise RuntimeError(f"Unsafe archive path: {member.name}")
            path.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            with archive.extractfile(member) as source, path.open("wb") as target:
                while block := source.read(1024 * 1024):
                    target.write(block)
                    digest.update(block)
            entry = expected[member.name]
            if path.stat().st_size != entry["size"] or digest.hexdigest() != entry["sha256"]:
                raise RuntimeError(f"Restored file failed verification: {member.name}")
            restored.add(member.name)
            if len(restored) % 1000 == 0:
                print(f"Restored {len(restored):,}/{len(expected):,} files", flush=True)
    if restored != set(expected):
        raise RuntimeError("Snapshot is missing expected files")
    print(f"Restored and verified all {len(restored):,} files to {destination}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["build", "restore"])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--assets", type=Path, default=Path(".project-backup"))
    parser.add_argument("--destination", type=Path, default=Path("restored-project"))
    args = parser.parse_args()
    if args.action == "build":
        build(args.root.resolve())
    else:
        restore(args.root.resolve(), args.assets.resolve(), args.destination.resolve())
