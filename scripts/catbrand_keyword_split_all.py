#!/usr/bin/env python
import argparse
import json
import os
import sys
from collections import defaultdict
from typing import Dict, List, Set, Tuple

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from catbrand_keyword_split import min_set_cover


def _get_progress(iterable, total: int, desc: str):
    try:
        from tqdm import tqdm  # type: ignore
        return tqdm(iterable, total=total, desc=desc)
    except Exception:
        return iterable


def load_all_items(path: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = []
    for row in data:
        cb = row.get("category and brand", {}).get("word", "")
        if not cb:
            continue
        words = [w.get("word") for w in row.get("words", []) if w.get("word")]
        items.append({
            "id": row.get("id"),
            "catbrand": cb,
            "keywords": list(dict.fromkeys(words)),
        })
    return items


def split_recursive(
    items: List[dict],
    used_keywords: Set[str],
    path: List[str],
    item2paths: Dict[str, List[List[str]]],
    stats: Dict[str, int],
    used_pulp_failed: bool,
) -> None:
    if not items:
        return

    if len(items) == 1:
        item2paths[items[0]["id"]].append(list(path))
        stats["total_paths"] += 1
        if used_pulp_failed:
            stats["paths_pulp_failed"] += 1
        return

    cover, mode = min_set_cover(items, used_keywords)
    if not cover:
        stats["unsplittable"] += 1
        if mode == "none_pulp_failed":
            used_pulp_failed = True
        for it in items:
            item2paths[it["id"]].append(list(path))
            stats["total_paths"] += 1
            if used_pulp_failed:
                stats["paths_pulp_failed"] += 1
        return

    stats["cover_steps"] += 1
    stats["cover_mode_exact" if mode == "exact" else "cover_mode_greedy"] += 1
    pulp_failed_here = mode == "greedy_pulp_failed"
    for kw in cover:
        subset = [it for it in items if kw in it["keywords"]]
        if not subset:
            continue
        split_recursive(
            subset,
            used_keywords | {kw},
            path + [kw],
            item2paths,
            stats,
            used_pulp_failed or pulp_failed_here,
        )


def compute_metrics(
    item2paths: Dict[str, List[List[str]]],
    item2catbrand: Dict[str, str],
) -> dict:
    depths = []
    seq_counts = []
    for item_id, paths in item2paths.items():
        cb = item2catbrand[item_id]
        for p in paths:
            # root -> catbrand (level 1) -> keywords
            depths.append(1 + len(p))
        seq_counts.append(len(paths))

    if not depths:
        return {
            "max_depth": 0,
            "avg_depth": 0.0,
            "max_sequences_per_item": 0,
            "total_paths": 0,
            "avg_sequences_per_item": 0.0,
        }

    return {
        "max_depth": max(depths),
        "avg_depth": sum(depths) / len(depths),
        "max_sequences_per_item": max(seq_counts) if seq_counts else 0,
        "total_paths": sum(seq_counts),
        "avg_sequences_per_item": sum(seq_counts) / max(1, len(seq_counts)),
    }


def write_output(path: str, items: List[dict], item2paths: Dict[str, List[List[str]]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            item_id = it["id"]
            catbrand = it["catbrand"]
            paths = item2paths.get(item_id, [])
            if not paths:
                f.write(f"{item_id} {catbrand}\n")
                continue
            for p in paths:
                if p:
                    f.write(f"{item_id} {catbrand} {' '.join(p)}\n")
                else:
                    f.write(f"{item_id} {catbrand}\n")


def load_item_title_words(plain_text_path: str) -> Dict[str, List[str]]:
    item_title_words: Dict[str, List[str]] = {}
    with open(plain_text_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or " title: " not in line:
                continue
            left = line.split(" description: ", 1)[0] if " description: " in line else line
            if " title: " in left:
                id_part, title_rest = left.split(" title: ", 1)
                item_id = id_part.strip()
                title = title_rest.split(";")[0].strip()
                item_title_words[item_id] = [w.lower() for w in title.split() if w]
    return item_title_words


def fix_shared_representations(
    item2paths: Dict[str, List[List[str]]],
    item2catbrand: Dict[str, str],
    item_title_words: Dict[str, List[str]],
    target_rate: float = 0.04,
) -> None:
    word_idx = 0
    while True:
        rep_to_items: Dict[str, set] = defaultdict(set)
        for item_id, paths in item2paths.items():
            cb = item2catbrand[item_id]
            for p in paths:
                rep = f"{cb} {' '.join(p)}" if p else cb
                rep_to_items[rep].add(item_id)

        shared_reps = {rep for rep, items in rep_to_items.items() if len(items) > 1}
        items_all_shared = {
            item_id for item_id, paths in item2paths.items()
            if paths and all(
                (f"{item2catbrand[item_id]} {' '.join(p)}" if p else item2catbrand[item_id]) in shared_reps
                for p in paths
            )
        }

        total = len(item2paths)
        rate = len(items_all_shared) / total if total else 0
        print(f"  fix round {word_idx}: {len(items_all_shared)}/{total} all-shared ({100*rate:.1f}%)")
        if rate < target_rate or word_idx >= 20:
            break

        for item_id in items_all_shared:
            words = item_title_words.get(item_id, [])
            if word_idx < len(words):
                w = words[word_idx]
                item2paths[item_id] = [p + [w] for p in item2paths[item_id]]
        word_idx += 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--plain_text", default=None,
                    help="Path to item_plain_text.txt; if provided, fixes items whose all reps are shared.")
    ap.add_argument("--target_shared_rate", type=float, default=0.04,
                    help="Stop fixing when all-shared rate drops below this value (default 0.04).")
    args = ap.parse_args()

    items = load_all_items(args.data)
    if not items:
        raise SystemExit("No items found.")

    items_by_cb: Dict[str, List[dict]] = defaultdict(list)
    for it in items:
        items_by_cb[it["catbrand"]].append(it)

    item2paths: Dict[str, List[List[str]]] = defaultdict(list)
    item2catbrand = {it["id"]: it["catbrand"] for it in items}
    stats = defaultdict(int)

    iterator = _get_progress(items_by_cb.items(), total=len(items_by_cb), desc="catbrands")
    for cb, group in iterator:
        split_recursive(group, set(), [], item2paths, stats, used_pulp_failed=False)

    if args.plain_text:
        item_title_words = load_item_title_words(args.plain_text)
        fix_shared_representations(item2paths, item2catbrand, item_title_words, args.target_shared_rate)

    metrics = compute_metrics(item2paths, item2catbrand)
    write_output(args.output, items, item2paths)

    print(f"items: {len(items)}")
    print(f"catbrands: {len(items_by_cb)}")
    print(f"output: {args.output}")
    print(f"max_depth: {metrics['max_depth']}")
    print(f"avg_depth: {metrics['avg_depth']:.6f}")
    print(f"max_sequences_per_item: {metrics['max_sequences_per_item']}")
    print(f"total_paths: {metrics['total_paths']}")
    print(f"avg_sequences_per_item: {metrics['avg_sequences_per_item']:.6f}")
    print(f"paths_pulp_failed: {stats.get('paths_pulp_failed', 0)}")
    if stats.get("unsplittable"):
        print(f"unsplittable_nodes: {stats['unsplittable']}")
    if stats.get("cover_mode_greedy") and not stats.get("cover_mode_exact"):
        print("note: used greedy set cover (pulp unavailable or no optimal solution)")


if __name__ == "__main__":
    main()
