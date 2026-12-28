# BONSAI Pipeline

We thank the contribution of the MiniOneRec open-source project, on which our code repo is heavily based.

This subfolder contains a cleaned, minimal version of the BONSAI workflow:

1. Build item representations from `item_plain_text.txt`
2. Run supervised fine-tuning
3. Continue training with RL
4. Evaluate with constrained beam search

## Included Files

- `build_catbrand_sequences.sh`
- `sft_catbrand_tree.sh`
- `rl_catbrand_tree.sh`
- `evaluate_catbrand_tree.sh`
- `build_catbrand_json.py`
- `sft_catbrand_tree.py`
- `rl_catbrand_tree.py`
- `evaluate_catbrand_tree_beam.py`
- `LogitProcessor.py`
- `minionerec_trainer.py`
- `scripts/catbrand_keyword_split.py`
- `scripts/catbrand_keyword_split_all.py`
- `config/zero2_opt.yaml`

## Data Layout

The scripts expect the following structure under `DATA_ROOT`:

```text
DATA_ROOT/
  rec_datasets/
    <DATASET_NAME>/
  text_sft_keywords_text/
    <DATASET_NAME>/
```

The launchers auto-detect data in this order:

1. `$DATA_ROOT` if you set it
2. `./data` if it contains the expected dataset subfolders
3. `../data` or `../datasets` if available

## Workflow

Build sequences:

```bash
bash build_catbrand_sequences.sh <DATASET_NAME>
```

Run SFT:

```bash
bash sft_catbrand_tree.sh <DATASET_NAME>
```

Run RL:

```bash
bash rl_catbrand_tree.sh <DATASET_NAME>
```

Run evaluation:

```bash
bash evaluate_catbrand_tree.sh <DATASET_NAME>
```

### Evaluation protocol

The default evaluator runs two independent constrained beam searches on the
same test examples using the same checkpoint. Recall@5 and NDCG@5 use beam
width 5. Recall@10 and NDCG@10 use beam width 10. Each search scores the
first matching representation of the target item. The two rankings can differ
because beam width affects pruning.

**Correction:** The previous default evaluator computed both cutoffs from
one width-10 ranking. To compare runs, record the code version and beam
settings. The corrected evaluator does not change previously saved results.

Set `NUM_BEAMS=5` or `NUM_BEAMS=10` (Python: `--num_beams 5` or
`--num_beams 10`) to run only that cutoff. Leave it unset for all four
metrics. The default sample limit is still 1,000 rows. Set `NUM_SAMPLES=0`
to evaluate all eligible test examples.

## Notes

- The build launcher maps supported datasets to the correct representation mode.
- Set `DATA_ROOT` explicitly if you want to avoid any filesystem auto-detection.
- Logging to external services is disabled by default.
- Data files and generated outputs are intentionally excluded from this cleaned repo.
