#!/usr/bin/env python3
"""Build a larger, diverse, clean English corpus for Foundation 004.

Downloads capped subsets (streaming, no full-dataset download) of:
  - TinyStories (roneneldan/TinyStories): simple, clean English stories.
  - WikiText-103 (Salesforce/wikitext, wikitext-103-raw-v1): Wikipedia text.
Mixes in our 7 local category .txt files at small weight, cleans text,
deduplicates lines globally, and writes train .txt files plus
corpus_manifest.json (sources, licenses, counts) into the output dir.

Default output is the Drive corpus folder when Drive is mounted
(/content/drive/MyDrive/foundation-004-data), else ./corpus.
Then train with:  python train.py --data-dir <output-dir> ...
The existing tokenizer.json in the checkpoint dir is kept by train.py,
so checkpoint/tokenizer compatibility (vocab 3417) is preserved; the new
corpus is simply encoded with that tokenizer.

Examples (Colab):
  !pip install -q datasets
  !python prepare_corpus.py --tinystories-mb 50 --wikitext-mb 50
Local-only test (no download):
  python prepare_corpus.py --local-only --output-dir /tmp/corpus-test
"""
import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

SOURCES = [
    {
        "name": "tinystories",
        "dataset": "roneneldan/TinyStories",
        "config": None,
        "split": "train",
        "field": "text",
        "file": "10-tinystories.txt",
        "license": "CDLA-Sharing-1.0 (verify on the dataset card: "
                   "https://huggingface.co/datasets/roneneldan/TinyStories)",
    },
    {
        "name": "wikitext103",
        "dataset": "Salesforce/wikitext",
        "config": "wikitext-103-raw-v1",
        "split": "train",
        "field": "text",
        "file": "20-wikitext103.txt",
        "license": "CC BY-SA 3.0 and GFDL (verify on the dataset card: "
                   "https://huggingface.co/datasets/Salesforce/wikitext)",
    },
]

_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_SPACES = re.compile(r"[ \t]+")


def clean_line(line: str) -> str:
    """Basic cleaning: drop control chars, collapse spaces, trim."""
    line = _CONTROL.sub("", line)
    line = line.replace("\u00a0", " ")
    line = _SPACES.sub(" ", line).strip()
    return line


def clean_text(text: str):
    """Yield cleaned, non-empty lines from a block of text."""
    for raw in text.splitlines():
        line = clean_line(raw)
        # Skip WikiText section headings like "= = History = =" and stubs.
        if len(line) < 3:
            continue
        if line.startswith("=") and line.endswith("="):
            continue
        yield line


class DedupWriter:
    """Writes lines to a file, skipping globally-seen duplicate lines."""

    def __init__(self, path, seen):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fh = open(self.path, "w", encoding="utf-8")
        self.seen = seen
        self.lines = 0
        self.chars = 0
        self.bytes_written = 0
        self.duplicates = 0

    def write_line(self, line: str) -> bool:
        key = hashlib.sha1(line.lower().encode("utf-8")).hexdigest()
        if key in self.seen:
            self.duplicates += 1
            return False
        self.seen.add(key)
        data = line + "\n"
        self.fh.write(data)
        self.lines += 1
        self.chars += len(data)
        self.bytes_written += len(data.encode("utf-8"))
        return True

    def close(self):
        self.fh.close()

    def stats(self):
        return {"file": self.path.name, "lines": self.lines,
                "chars": self.chars, "bytes": self.bytes_written,
                "duplicate_lines_skipped": self.duplicates}


def stream_source(source, cap_bytes, writer):
    """Stream one HF dataset until cap_bytes of cleaned text is written."""
    try:
        from datasets import load_dataset
    except ImportError:
        raise SystemExit(
            "ERROR: the 'datasets' package is not installed, so the corpus "
            "cannot be downloaded. Install it first:\n"
            "  pip install datasets\n"
            "Then re-run prepare_corpus.py. (Use --local-only to build a "
            "corpus from only the local .txt files, with no download.)")
    kwargs = {"split": source["split"], "streaming": True}
    if source["config"]:
        ds = load_dataset(source["dataset"], source["config"], **kwargs)
    else:
        ds = load_dataset(source["dataset"], **kwargs)
    docs = 0
    for row in ds:
        text = row.get(source["field"]) or ""
        if not text.strip():
            continue
        docs += 1
        for line in clean_text(text):
            writer.write_line(line)
            if writer.bytes_written >= cap_bytes:
                return docs
    return docs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", default="",
                    help="corpus output folder (default: Drive "
                         "foundation-004-data if mounted, else ./corpus)")
    ap.add_argument("--tinystories-mb", type=float, default=50.0,
                    help="cap for TinyStories subset, MB of cleaned text")
    ap.add_argument("--wikitext-mb", type=float, default=50.0,
                    help="cap for WikiText-103 subset, MB of cleaned text")
    ap.add_argument("--local-data-dir",
                    default=str(Path(__file__).parent / "data"),
                    help="folder with our 7 local category .txt files")
    ap.add_argument("--local-repeat", type=int, default=1,
                    help="times to include local files (small weight; "
                         "dedup means repeats after the first are skipped)")
    ap.add_argument("--local-only", action="store_true",
                    help="skip downloads; build from local files only")
    args = ap.parse_args()

    out = Path(args.output_dir) if args.output_dir else (
        Path("/content/drive/MyDrive/foundation-004-data")
        if Path("/content/drive/MyDrive").exists() else Path("corpus"))
    out.mkdir(parents=True, exist_ok=True)
    print(f"corpus output dir: {out}")

    seen = set()
    manifest = {"created_at": datetime.now(timezone.utc).isoformat(),
                "output_dir": str(out), "sources": []}

    # 1) Our 7 local files first, small weight.
    local_files = sorted(Path(args.local_data_dir).glob("*.txt"))
    if local_files:
        writer = DedupWriter(out / "00-local-categories.txt", seen)
        for _ in range(max(1, args.local_repeat)):
            for f in local_files:
                for line in clean_text(f.read_text(encoding="utf-8",
                                                   errors="replace")):
                    writer.write_line(line)
        writer.close()
        entry = {"name": "local-categories",
                 "source": str(args.local_data_dir),
                 "files": [f.name for f in local_files],
                 "license": "Original text written for this project",
                 **writer.stats()}
        manifest["sources"].append(entry)
        print(f"local: {entry['lines']:,} lines, {entry['chars']:,} chars, "
              f"{entry['duplicate_lines_skipped']:,} duplicates skipped")
    else:
        print(f"WARNING: no local .txt files in {args.local_data_dir}")

    # 2) Downloaded subsets, capped.
    caps = {"tinystories": args.tinystories_mb,
            "wikitext103": args.wikitext_mb}
    if not args.local_only:
        for source in SOURCES:
            cap_mb = caps[source["name"]]
            if cap_mb <= 0:
                print(f"{source['name']}: cap 0 MB, skipped")
                continue
            writer = DedupWriter(out / source["file"], seen)
            try:
                docs = stream_source(source, int(cap_mb * 1024 * 1024), writer)
            except SystemExit:
                writer.close()
                raise
            except Exception as e:  # network / dataset card / auth errors
                writer.close()
                raise SystemExit(
                    f"ERROR downloading {source['dataset']}: {e}\n"
                    "Check internet access in Colab and that the dataset is "
                    "public, then re-run. Nothing was half-claimed: the "
                    "manifest is only written on success. Use --local-only "
                    "or a 0 MB cap to skip a source.")
            writer.close()
            entry = {"name": source["name"], "dataset": source["dataset"],
                     "config": source["config"], "split": source["split"],
                     "license": source["license"], "documents_seen": docs,
                     "cap_mb": cap_mb, **writer.stats()}
            manifest["sources"].append(entry)
            print(f"{source['name']}: {entry['lines']:,} lines, "
                  f"{entry['chars']:,} chars, "
                  f"{entry['duplicate_lines_skipped']:,} duplicates skipped")

    manifest["totals"] = {
        "lines": sum(s["lines"] for s in manifest["sources"]),
        "chars": sum(s["chars"] for s in manifest["sources"]),
        "bytes": sum(s["bytes"] for s in manifest["sources"]),
        "duplicate_lines_skipped": sum(
            s["duplicate_lines_skipped"] for s in manifest["sources"]),
    }
    manifest_path = out / "corpus_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\ncorpus done: {manifest['totals']['lines']:,} lines, "
          f"{manifest['totals']['chars']:,} chars total")
    print(f"manifest: {manifest_path}")
    print(f"train with: python train.py --data-dir {out} --steps 2000 "
          "--batch-size 8 --accum 4 --early-stop-patience 5")
    return 0


if __name__ == "__main__":
    sys.exit(main())
