"""
Build an item-level keyword JSON file from item_plain_text.txt in one pass.

This script supports two representation modes:

  --catbrand_mode category_brand : "{finest_category} {brand}"
  --catbrand_mode two_finest     : "{second_finest} {finest}"

The output JSON is consumed directly by scripts/catbrand_keyword_split_all.py.
"""

import argparse
import json
import math
import re
import time
import torch
import torch.multiprocessing as mp
from collections import defaultdict
from pathlib import Path
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def load_items(path: str):
    items = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or " description: " not in line:
                continue
            left, right = line.split(" description: ", 1)
            left = left.strip()

            if "; categories: " in right:
                # Format A: item_id | desc; categories: ...; price: ...; title: ...; brand: ...; salesrank: ...
                item_id = left
                try:
                    desc, rest = right.split("; categories: ", 1)
                    categories, rest = rest.split("; price: ", 1)
                    _, rest = rest.split("; title: ", 1)
                    title, rest = rest.split("; brand: ", 1)
                    brand, _ = rest.split("; salesrank: ", 1)
                except ValueError:
                    desc = right
                    categories = title = brand = ""
            else:
                # Format B: item_id title: ...; categories: ...; brand: ... | desc; price: ...; salesrank: ...
                try:
                    id_part, rest = left.split(" title: ", 1)
                    item_id = id_part.strip()
                    title, rest = rest.split("; categories: ", 1)
                    categories, brand = rest.split("; brand: ", 1)
                    desc = right.split("; price: ", 1)[0] if "; price: " in right else right
                except ValueError:
                    item_id = left.split()[0]
                    desc = right
                    categories = title = brand = ""

            items.append({
                "id": item_id,
                "title": title.strip(),
                "description": desc.strip(),
                "categories": categories.strip(),
                "brand": brand.strip(),
            })
    return items


def get_catbrand(item: dict, mode: str) -> str:
    cats = [c.strip().lower() for c in item["categories"].split(",") if c.strip()]
    if mode == "two_finest":
        if len(cats) >= 2:
            return f"{cats[-2]} {cats[-1]}"
        elif cats:
            return cats[-1]
        return "unknown"
    else:  # category_brand
        finest = cats[-1] if cats else "unknown"
        brand = item["brand"].strip().lower() or "na"
        return f"{finest} {brand}"


# ---------------------------------------------------------------------------
# LLM prompt (identical to keyword_extractor.py)
# ---------------------------------------------------------------------------

def prepare_prompt(item: dict) -> str:
    cat_text = f"Category: {item['categories']}" if item["categories"] else ""
    brand_text = f"Brand: {item['brand']}" if item["brand"] else ""
    title_text = f"Title: {item['title']}" if item["title"] else ""
    desc = item["description"]
    if len(desc) > 150:
        desc = desc[:150] + "..."
    desc_text = f"Description: {desc}" if desc else ""

    return f"""You are an expert product keywords extractor. Your task is to extract informative keywords from this product's metadata (only from the item title and description fields) and dump useless words. Please follow ALL guidelines carefully:

GUIDELINES:
1. WORD FORM: All words must be in their base form (nouns or adjectives, no -ed, -ing, -s endings)
2. Only keep words that are informative to the product itself and useful for recommendation task. Dump generic or vague terms. For example, dump words too general "good", "nice", "fun", "unique". Also dump words such as prons ("you", "your"), determiners ("the", "a", "this"), and conjunctions ("and", "or") and be verbs ("can", "is", "are").
3. CONTENT FOCUS: such words are considered informative for products:
   a) Main product category/type (e.g., "doll", "puzzle", "car")
   b) Key function or purpose (e.g., "educational", "remote-control")
   c) Distinctive features (e.g., "wooden", "electronic", "collectible")
   d) Target audience (e.g., "toddler", "boys", "family")
   e) Unique selling point (e.g., "glow-in-dark", "interactive")
4. OUTPUT FORMAT: Provide the filtered keywords in this exact format: [word1, word2, word3, word4, word5,...]
5. NO ADDITIONAL TEXT: Do not include any explanations, thoughts, or other content.

HARD CONSTRAINTS (must follow):
1) SOURCE: Keywords must come from Title/Description only.
2) FORBIDDEN TERMS: Do NOT output any keyword that:
   - equals OR contains (as a substring, case-insensitive) any token from Category/Brand.
   - Example: if Category contains "hair" or "tools", then keywords cannot contain "hair" or "tool".
3) NO GENERIC WORDS: Do not output generic words like: good, nice, unique, product, item, tool, set, use, make, can, etc.

FORBIDDEN TOKENS (from Category/Brand):
{cat_text}
{brand_text}

SPECIAL CASE: if the keywords after filtering are less than 3, you can use the most informative words from the title and description fields regardless of the above constraint to make it at least 3.

PRODUCT INFORMATION:
{title_text}
{desc_text}

Please provide the keyword lists in this exact format: [word1, word2, word3, word4, word5, ......]:"""


# ---------------------------------------------------------------------------
# LLM output parsing (identical logic to keyword_extractor.py)
# ---------------------------------------------------------------------------

def parse_llm_output(content: str):
    words = []
    if not content:
        return words
    match = re.search(r'\[([^\]]+)\]', content)
    if match:
        inner = match.group(1)
        sep = "," if "," in inner else None
        words = [w.strip().lower().strip("\"'[]") for w in (inner.split(",") if sep else inner.split())]
    else:
        for line in content.strip().split("\n"):
            line = line.strip()
            if line.startswith("[") and line.endswith("]"):
                inner = line[1:-1]
                words = [w.strip().lower().strip("\"'") for w in (inner.split(",") if "," in inner else inner.split())]
                break
        if not words:
            words = [w.strip().lower().strip("\"'[]") for w in (content.split(",") if "," in content else content.split())]
    words = [w for w in words if w][:5]
    return words


# ---------------------------------------------------------------------------
# Per-GPU worker
# ---------------------------------------------------------------------------

def worker(rank, data_slice, output_queue, model_name, batch_size, catbrand_mode):
    torch.cuda.set_device(rank)
    device = torch.device(f"cuda:{rank}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16,
        device_map=f"cuda:{rank}",
        trust_remote_code=True,
    )
    model.eval()

    results = []
    for i in tqdm(range(0, len(data_slice), batch_size), desc=f"GPU {rank}"):
        batch = data_slice[i : i + batch_size]
        prompts = []
        for item in batch:
            msg = [{"role": "user", "content": prepare_prompt(item)}]
            text = tokenizer.apply_chat_template(
                msg, tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            prompts.append(text)

        tokenizer.padding_side = "left"
        inputs = tokenizer(
            prompts, return_tensors="pt", padding=True, truncation=True,
            return_attention_mask=True, max_length=32768,
        ).to(device)

        with torch.no_grad():
            generated = model.generate(
                **inputs,
                max_new_tokens=50,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
                early_stopping=True,
            )

        for item, in_ids, out_ids in zip(batch, inputs.input_ids, generated):
            new_ids = out_ids[len(in_ids):].tolist()
            content = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
            words = parse_llm_output(content)
            results.append({
                "id": item["id"],
                "catbrand": get_catbrand(item, catbrand_mode),
                "keywords": words,
            })

    output_queue.put((rank, results))


# ---------------------------------------------------------------------------
# BM25 re-scoring within catbrand groups
# ---------------------------------------------------------------------------

def bm25_rescore(items_in_group, k1=1.5, b=0.75):
    docs = [it["keywords"] for it in items_in_group]
    n = len(docs)
    if n == 0:
        return
    doc_lens = [len(d) for d in docs]
    avgdl = sum(doc_lens) / n if n else 0

    df = defaultdict(int)
    for doc in docs:
        for w in set(doc):
            df[w] += 1
    idf = {w: math.log(1.0 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    for item, doc, dl in zip(items_in_group, docs, doc_lens):
        tf = defaultdict(int)
        for w in doc:
            tf[w] += 1
        scores = {}
        if avgdl > 0:
            for w, f in tf.items():
                denom = f + k1 * (1.0 - b + b * dl / avgdl)
                scores[w] = idf.get(w, 0.0) * f * (k1 + 1.0) / denom
        # Sort keywords by BM25 score descending, store back
        item["keywords_scored"] = sorted(
            [(w, scores.get(w, 0.0)) for w in doc], key=lambda x: -x[1]
        )


# ---------------------------------------------------------------------------
# Build output JSON
# ---------------------------------------------------------------------------

def build_output_json(all_results, catbrand_mode):
    # Group by catbrand for BM25 re-scoring
    groups = defaultdict(list)
    for item in all_results:
        groups[item["catbrand"]].append(item)

    for group_items in groups.values():
        bm25_rescore(group_items)

    output = []
    for item in all_results:
        catbrand = item["catbrand"]
        parts = catbrand.rsplit(" ", 1)
        if catbrand_mode == "two_finest":
            finest = parts[-1] if parts else catbrand
            second = parts[0] if len(parts) > 1 else catbrand
            category_word = finest
            brand_word = "na"
        else:
            finest = parts[0] if len(parts) > 1 else catbrand
            brand_word = parts[-1] if len(parts) > 1 else "na"
            category_word = finest

        words_scored = item.get("keywords_scored", [(w, 0.0) for w in item["keywords"]])
        output.append({
            "id": item["id"],
            "words": [{"word": w, "bm25": round(s, 6)} for w, s in words_scored if w],
            "brand": {"word": brand_word, "bm25": 0},
            "category": {"word": category_word, "bm25": 10},
            "category and brand": {"word": catbrand, "bm25": 10},
        })
    return output


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, help="Path to item_plain_text.txt")
    parser.add_argument("--output", required=True, help="Output JSON path")
    parser.add_argument("--model", default="Qwen/Qwen3-32B")
    parser.add_argument("--num_gpus", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument(
        "--catbrand_mode",
        choices=["category_brand", "two_finest"],
        default="two_finest",
        help="category_brand: finest category + brand. two_finest: second-finest + finest category.",
    )
    parser.add_argument(
        "--filter_category",
        default="",
        help="If set, only process items whose finest category contains this string (case-insensitive). Useful for testing.",
    )
    args = parser.parse_args()

    print(f"Loading items from {args.input}")
    data = load_items(args.input)
    print(f"Loaded {len(data)} items")

    if args.filter_category:
        fc = args.filter_category.lower()
        data = [it for it in data if any(
            fc in c.strip().lower()
            for c in it["categories"].split(",")
        )]
        print(f"After filtering by '{args.filter_category}': {len(data)} items")

    chunk_size = math.ceil(len(data) / args.num_gpus)
    chunks = [data[i * chunk_size : (i + 1) * chunk_size] for i in range(args.num_gpus)]
    chunks = [c for c in chunks if c]

    queue = mp.Queue()
    processes = []
    t0 = time.time()
    for rank, chunk in enumerate(chunks):
        p = mp.Process(
            target=worker,
            args=(rank, chunk, queue, args.model, args.batch_size, args.catbrand_mode),
        )
        processes.append(p)
        p.start()

    all_results = []
    for _ in processes:
        rank, results = queue.get()
        print(f"GPU {rank}: received {len(results)} results")
        all_results.extend(results)
    for p in processes:
        p.join()

    print(f"LLM processing done in {time.time() - t0:.1f}s")
    print("Applying BM25 re-scoring and building output JSON...")
    output = build_output_json(all_results, args.catbrand_mode)

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False)
    print(f"Saved {len(output)} items to {args.output}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
