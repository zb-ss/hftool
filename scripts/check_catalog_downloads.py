"""Maintainer check: do catalog download patterns keep the files each loader reads?

For every packaged catalog entry this fetches the Hugging Face file list at the entry's
revision, applies the entry's ignore patterns plus the default ignores, sums the download,
flags entries whose size differs from ``size_gb`` by more than the tolerance and checks that
the weight files the loader needs are still kept.

It needs network access and is not run in CI. Usage::

    python scripts/check_catalog_downloads.py [--tolerance 0.25] [--model NAME] [--list-files]
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

RepoFile = Tuple[str, int]

DEFAULT_TOLERANCE = 0.25
# A diffusers entry whose model_index.json could not be read is unchecked, so it counts as flagged.
SKIPPED_COMPONENT_CHECK = "component check skipped: model_index.json could not be fetched"

_SHARD = r"-\d{5}-of-\d{5}"
_WEIGHT_BASES = r"(diffusion_pytorch_model|model|pytorch_model)"
_PLAIN_WEIGHT = re.compile(rf"^{_WEIGHT_BASES}({_SHARD})?\.(safetensors|bin)$")
_SHARD_ONLY = re.compile(rf"^model{_SHARD}\.safetensors$")
_BIN_SHARD_ONLY = re.compile(rf"^pytorch_model{_SHARD}\.bin$")


@dataclass
class EntryReport:
    """Result of checking one catalog entry."""

    task: str
    key: str
    repo_id: str
    catalog_gb: float
    actual_gb: float
    size_off: bool
    problems: List[str] = field(default_factory=list)
    notes: List[str] = field(default_factory=list)


def _matches(path: str, pattern: str) -> bool:
    """Match like huggingface_hub filter_repo_objects: a trailing slash means 'everything below'."""
    if pattern.endswith("/"):
        pattern += "*"
    return fnmatch.fnmatch(path, pattern)


def filter_files(files: Iterable[RepoFile], ignore_patterns: Sequence[str]) -> List[RepoFile]:
    """Return the files that survive the ignore patterns (matched on the full repo path)."""
    return [f for f in files if not any(_matches(f[0], p) for p in ignore_patterns)]


def download_size_gb(files: Iterable[RepoFile]) -> float:
    """Total size of the files in GiB."""
    return sum(size for _, size in files) / 1024**3


def is_size_off(actual_gb: float, catalog_gb: float, tolerance: float) -> bool:
    """True when the computed size deviates from the catalog size by more than the tolerance."""
    if catalog_gb <= 0:
        return actual_gb > 0
    return abs(actual_gb - catalog_gb) / catalog_gb > tolerance


def suggested_size_gb(actual_gb: float) -> float:
    """Catalog size convention: one decimal at or above 1.0 GiB, two decimals below."""
    return round(actual_gb, 1) if actual_gb >= 1.0 else round(actual_gb, 2)


def _variant_pattern(variant: str) -> "re.Pattern[str]":
    v = re.escape(variant)
    return re.compile(rf"^{_WEIGHT_BASES}(\.{v}({_SHARD})?|{_SHARD}\.{v})\.(safetensors|bin)$")


def _weight_groups(names: Iterable[str], pattern: "re.Pattern[str]") -> Dict[Tuple[str, str], List[str]]:
    groups: Dict[Tuple[str, str], List[str]] = {}
    for name in names:
        match = pattern.match(name)
        if match:
            groups.setdefault((match.group(1), match.groups()[-1]), []).append(name)
    return groups


def _index_candidates(group: Sequence[str], variant: Optional[str]) -> List[str]:
    """Names a sharded group's index file can have (empty for a single-file group)."""
    shard = re.compile(_SHARD)
    if not any(shard.search(n) for n in group):
        return []
    stem = shard.sub("", group[0])
    candidates = [f"{stem}.index.json"]
    if variant and f".{variant}." in stem:  # older diffusers: model.safetensors.index.fp16.json
        candidates.append(stem.replace(f".{variant}.", ".", 1) + f".index.{variant}.json")
    return candidates


def _components(model_index: Dict[str, Any]) -> List[str]:
    return [
        key for key, value in model_index.items()
        if not key.startswith("_") and isinstance(value, list) and len(value) == 2
        and all(isinstance(v, str) for v in value)
    ]


def diffusers_component_problems(
    model_index: Optional[Dict[str, Any]],
    all_files: Sequence[RepoFile],
    kept_files: Sequence[RepoFile],
    variant: Optional[str],
) -> List[str]:
    """Check that model_index.json and every component's config and weights are kept."""
    all_paths = {p for p, _ in all_files}
    kept_paths = {p for p, _ in kept_files}
    if "model_index.json" not in kept_paths:
        return ["model_index.json is not kept"]
    problems: List[str] = []
    variant_re = _variant_pattern(variant) if variant else None
    for component in _components(model_index or {}):
        prefix = f"{component}/"
        if f"{prefix}config.json" in all_paths and f"{prefix}config.json" not in kept_paths:
            problems.append(f"{component}: config.json is not kept")
        names = [p[len(prefix):] for p in all_paths if p.startswith(prefix) and "/" not in p[len(prefix):]]
        plain = _weight_groups(names, _PLAIN_WEIGHT)
        if variant_re is not None:
            candidates = _weight_groups(names, variant_re)
            if plain and not candidates:
                problems.append(f"{component}: no {variant} variant weights in the repository")
                continue
        else:
            candidates = plain
        if not candidates:
            continue
        kept_names = {p[len(prefix):] for p in kept_paths if p.startswith(prefix)}
        all_names = set(names)

        def usable(group: List[str]) -> bool:
            if not all(n in kept_names for n in group):
                return False
            indexes = [i for i in _index_candidates(group, variant) if i in all_names]
            return not indexes or any(i in kept_names for i in indexes)

        if not any(usable(group) for group in candidates.values()):
            problems.append(f"{component}: weight files or their shard index are not kept")
    return problems


def transformers_weight_problems(all_files: Sequence[RepoFile], kept_files: Sequence[RepoFile]) -> List[str]:
    """Check that a complete weight group (and config.json) of a transformers repo is kept."""
    root = {p for p, _ in all_files if "/" not in p}
    kept = {p for p, _ in kept_files}
    problems: List[str] = []
    if "config.json" in root and "config.json" not in kept:
        problems.append("config.json is not kept")

    def sharded(pattern: "re.Pattern[str]", index: str) -> List[str]:
        shards = sorted(n for n in root if pattern.match(n))
        return [*shards, index] if shards and index in root else []

    safetensors = [g for g in (["model.safetensors"] if "model.safetensors" in root else [],
                               sharded(_SHARD_ONLY, "model.safetensors.index.json")) if g]
    bins = [g for g in (["pytorch_model.bin"] if "pytorch_model.bin" in root else [],
                        sharded(_BIN_SHARD_ONLY, "pytorch_model.bin.index.json")) if g]
    groups = safetensors or bins
    if not groups:
        return [*problems, "no root weight files found in the repository"]
    if not any(all(n in kept for n in group) for group in groups):
        kind = "safetensors" if safetensors else "pytorch_model.bin"
        problems.append(f"no complete {kind} weight group is kept")
    return problems


def check_entry(
    info: Any,
    all_files: Sequence[RepoFile],
    model_index: Optional[Dict[str, Any]],
    tolerance: float,
    default_ignores: Sequence[str],
    task: str = "",
    key: str = "",
) -> EntryReport:
    """Check one catalog entry against its repository file list."""
    kept = filter_files(all_files, [*info.ignore_patterns, *default_ignores])
    actual = download_size_gb(kept)
    report = EntryReport(
        task=task, key=key, repo_id=info.repo_id, catalog_gb=info.size_gb, actual_gb=actual,
        size_off=is_size_off(actual, info.size_gb, tolerance),
    )
    model_type = info.model_type.value
    if model_type == "diffusers":
        if model_index is None:
            report.problems.append(SKIPPED_COMPONENT_CHECK)
        else:
            report.problems += diffusers_component_problems(
                model_index, all_files, kept, info.load_defaults.get("variant"))
    elif model_type == "transformers":
        report.problems += transformers_weight_problems(all_files, kept)
    return report


# --- network part -----------------------------------------------------------------------------


def _fetch_files(api: Any, repo_id: str, revision: Optional[str]) -> Tuple[str, List[RepoFile]]:
    model = api.model_info(repo_id, revision=revision, files_metadata=True)
    files = [(s.rfilename, s.size or 0) for s in model.siblings or []]
    return model.sha or (revision or ""), files


def _fetch_model_index(repo_id: str, revision: Optional[str], token: Optional[str]) -> Optional[Dict[str, Any]]:
    """Return the repository's model_index.json, or None when it cannot be read (the check is then flagged)."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import HfHubHTTPError, LocalEntryNotFoundError

    try:
        path = hf_hub_download(repo_id, "model_index.json", revision=revision, token=token)
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (HfHubHTTPError, LocalEntryNotFoundError, OSError, ValueError) as exc:
        # Gated, private or missing repository, offline Hub, unreadable file: reported, not hidden.
        print(f"    model_index.json unavailable for {repo_id}: {type(exc).__name__}", file=sys.stderr)
        return None


def _format_report(report: EntryReport) -> str:
    deviation = (report.actual_gb - report.catalog_gb) / report.catalog_gb * 100 if report.catalog_gb else 0.0
    flagged = report.size_off or bool(report.problems)
    parts = [
        report.task, report.key, report.repo_id, f"catalog={report.catalog_gb}",
        f"computed={report.actual_gb:.2f}", f"dev={deviation:+.0f}%",
        f"suggest={suggested_size_gb(report.actual_gb)}", "FLAG" if flagged else "OK",
    ]
    line = " | ".join(parts)
    extras = [*report.problems, *report.notes]
    return line + (" | " + "; ".join(extras) if extras else "")


def unknown_models(requested: Sequence[str], seen: Iterable[str]) -> List[str]:
    """Requested --model names that matched no catalog entry."""
    found = set(seen)
    return [name for name in requested if name not in found]


def _parse_args(argv: Optional[Sequence[str]]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Check catalog download patterns against the Hub file lists.")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--model", action="append", default=[], help="catalog key to check (repeatable)")
    parser.add_argument("--list-files", action="store_true", help="print kept and skipped files")
    parser.add_argument("--dump-file-lists", metavar="PATH", help="merge Hub file lists into this JSON file")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parse_args(argv)
    # Audit the checkout this script lives in, not another installed copy of hftool.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from huggingface_hub import HfApi

    from hftool.core.download import DEFAULT_IGNORE_PATTERNS, get_hf_token
    from hftool.core.models import MODEL_REGISTRY

    token = get_hf_token()
    api = HfApi(token=token)
    cache: Dict[Tuple[str, Optional[str]], Tuple[str, List[RepoFile]]] = {}
    dump: Dict[str, Any] = {}
    failed = flagged = 0
    seen: set = set()
    for task, models in MODEL_REGISTRY.items():
        for key, info in models.items():
            if args.model and key not in args.model:
                continue
            seen.add(key)
            cache_key = (info.repo_id, info.revision)
            try:
                if cache_key not in cache:
                    cache[cache_key] = _fetch_files(api, info.repo_id, info.revision)
            except Exception as exc:  # report and continue with the next entry
                print(f"{task} | {key} | {info.repo_id} | lookup failed: {exc}")
                failed += 1
                continue
            sha, files = cache[cache_key]
            model_index = _fetch_model_index(info.repo_id, sha, token) if info.model_type.value == "diffusers" else None
            report = check_entry(info, files, model_index, args.tolerance, DEFAULT_IGNORE_PATTERNS, task, key)
            print(_format_report(report))
            flagged += bool(report.size_off or report.problems)
            if args.list_files:
                kept = {p for p, _ in filter_files(files, [*info.ignore_patterns, *DEFAULT_IGNORE_PATTERNS])}
                for path, size in sorted(files):
                    print(f"    {'keep' if path in kept else 'skip'}  {size / 1024**3:8.3f} GiB  {path}")
            dump[info.repo_id] = {"revision": sha, "files": [list(f) for f in files], "model_index": model_index}
    unknown = unknown_models(args.model, seen)
    if unknown:
        print(f"unknown catalog key(s): {', '.join(unknown)}", file=sys.stderr)
    if args.dump_file_lists:
        target = Path(args.dump_file_lists)
        existing = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
        existing.update(dump)
        target.write_text(json.dumps(existing, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 1 if (flagged or failed or unknown) else 0


if __name__ == "__main__":
    sys.exit(main())
