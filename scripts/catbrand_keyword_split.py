#!/usr/bin/env python
import argparse
import json
from collections import defaultdict
from typing import Dict, List, Set, Tuple


def load_items(path: str, catbrand: str) -> List[dict]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = []
    for row in data:
        cb = row.get("category and brand", {}).get("word", "")
        if cb != catbrand:
            continue
        words = [w.get("word") for w in row.get("words", []) if w.get("word")]
        items.append({
            "id": row.get("id"),
            "catbrand": cb,
            "keywords": list(dict.fromkeys(words)),
        })
    return items


def _min_set_cover_exact(items: List[dict], used_keywords: Set[str]) -> Tuple[List[str], str]:
    try:
        import pulp  # type: ignore
    except Exception:
        return [], "pulp_unavailable"

    all_keywords = sorted({kw for it in items for kw in it["keywords"] if kw not in used_keywords})
    if not all_keywords:
        return [], "no_keywords"

    item_keywords = []
    # Filter out keywords that do not split (appear in all items)
    support = {kw: 0 for kw in all_keywords}
    for it in items:
        for kw in it["keywords"]:
            if kw in support:
                support[kw] += 1

    split_keywords = [kw for kw in all_keywords if 0 < support[kw] < len(items)]
    if not split_keywords:
        return [], "no_split_keywords"

    split_keywords = sorted(split_keywords)

    for it in items:
        kws = [kw for kw in it["keywords"] if kw in split_keywords]
        if not kws:
            return [], "no_keywords_for_item"
        item_keywords.append(kws)

    prob = pulp.LpProblem("min_set_cover", pulp.LpMinimize)
    x = pulp.LpVariable.dicts("x", split_keywords, 0, 1, cat="Binary")
    eps = 1e-6
    prob += pulp.lpSum([x[kw] * (1.0 + eps * idx) for idx, kw in enumerate(split_keywords)])

    for kws in item_keywords:
        prob += pulp.lpSum([x[kw] for kw in kws]) >= 1

    solver = pulp.PULP_CBC_CMD(msg=False)
    try:
        status = prob.solve(solver)
    except Exception:
        return [], "pulp_failed"
    if pulp.LpStatus[status] != "Optimal":
        return [], "pulp_nonoptimal"

    selected = [kw for kw in split_keywords if x[kw].value() == 1]
    return selected, "exact"


def _min_set_cover_greedy(items: List[dict], used_keywords: Set[str]) -> List[str]:
    all_keywords = sorted({kw for it in items for kw in it["keywords"] if kw not in used_keywords})
    if not all_keywords:
        return []

    keyword_to_items = {kw: set() for kw in all_keywords}
    for idx, it in enumerate(items):
        for kw in it["keywords"]:
            if kw in keyword_to_items:
                keyword_to_items[kw].add(idx)

    split_keywords = [kw for kw, ids in keyword_to_items.items() if 0 < len(ids) < len(items)]
    if not split_keywords:
        return []

    uncovered = set(range(len(items)))
    selected = []
    while uncovered:
        best_kw = None
        best_cover = set()
        for kw in split_keywords:
            if kw in selected:
                continue
            cover = keyword_to_items[kw] & uncovered
            if len(cover) > len(best_cover) or (len(cover) == len(best_cover) and cover and kw < (best_kw or "")):
                best_kw = kw
                best_cover = cover
        if not best_kw:
            break
        selected.append(best_kw)
        uncovered -= best_cover

    if uncovered:
        return []
    return selected


def min_set_cover(items: List[dict], used_keywords: Set[str]) -> Tuple[List[str], str]:
    selected, reason = _min_set_cover_exact(items, used_keywords)
    if selected:
        return selected, "exact"

    pulp_failed = reason in ("pulp_failed", "pulp_nonoptimal")
    selected = _min_set_cover_greedy(items, used_keywords)
    if selected:
        return selected, "greedy_pulp_failed" if pulp_failed else "greedy"
    return [], "none_pulp_failed" if pulp_failed else "none"


def split_recursive(
    items: List[dict],
    used_keywords: Set[str],
    path: List[str],
    item2paths: Dict[str, List[List[str]]],
    stats: Dict[str, int],
) -> None:
    if not items:
        return

    if len(items) == 1:
        item2paths[items[0]["id"]].append(list(path))
        return

    cover, mode = min_set_cover(items, used_keywords)
    if not cover:
        stats["unsplittable"] += 1
        for it in items:
            item2paths[it["id"]].append(list(path))
        return

    stats["cover_steps"] += 1
    stats["cover_mode_exact" if mode == "exact" else "cover_mode_greedy"] += 1

    for kw in cover:
        subset = [it for it in items if kw in it["keywords"]]
        if not subset:
            continue
        split_recursive(subset, used_keywords | {kw}, path + [kw], item2paths, stats)


def compute_metrics(item2paths: Dict[str, List[List[str]]]) -> dict:
    depths = [len(p) for paths in item2paths.values() for p in paths]
    if not depths:
        return {
            "max_depth": 0,
            "min_depth": 0,
            "max_sequences_per_item": 0,
            "total_paths": 0,
            "avg_sequences_per_item": 0.0,
        }

    seq_counts = [len(paths) for paths in item2paths.values()]
    return {
        "max_depth": max(depths),
        "min_depth": min(depths),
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


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--catbrand", required=True)
    ap.add_argument("--output", default=None)
    args = ap.parse_args()

    items = load_items(args.data, args.catbrand)
    if not items:
        raise SystemExit(f"No items found for catbrand: {args.catbrand}")

    item2paths: Dict[str, List[List[str]]] = defaultdict(list)
    stats = defaultdict(int)
    split_recursive(items, set(), [], item2paths, stats)

    metrics = compute_metrics(item2paths)
    out_path = args.output
    if not out_path:
        safe_cb = args.catbrand.replace(" ", "_")
        out_path = f"{safe_cb}_keyword_sequences.txt"

    write_output(out_path, items, item2paths)

    print(f"catbrand: {args.catbrand}")
    print(f"items: {len(items)}")
    print(f"output: {out_path}")
    print(f"max_depth: {metrics['max_depth']}")
    print(f"min_depth: {metrics['min_depth']}")
    print(f"max_sequences_per_item: {metrics['max_sequences_per_item']}")
    print(f"total_paths: {metrics['total_paths']}")
    print(f"avg_sequences_per_item: {metrics['avg_sequences_per_item']:.6f}")
    if stats.get("unsplittable"):
        print(f"unsplittable_nodes: {stats['unsplittable']}")
    if stats.get("cover_mode_greedy") and not stats.get("cover_mode_exact"):
        print("note: used greedy set cover (pulp unavailable or no optimal solution)")


if __name__ == "__main__":
    main()
