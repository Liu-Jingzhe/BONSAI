"""Regression tests for cutoff-specific constrained decoding."""

import io
import math
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

import torch

import evaluate_catbrand_tree_beam as evaluator


class BeamEvaluationTest(unittest.TestCase):
    def run_eval(self, width=None):
        tokenizer = Mock(eos_token_id=0, eos_token="<eos>")
        tokenizer.return_value = {
            "input_ids": torch.tensor([[11, 12], [21, 22]]),
            "attention_mask": torch.ones(2, 2, dtype=torch.long),
        }
        tokenizer.batch_decode.side_effect = lambda ids, **kw: [str(row.item()) for row in ids]
        model = Mock()
        model.to.return_value = model
        calls = []

        def generate(ids, attention_mask, generation_config, logits_processor):
            k = generation_config.num_beams
            self.assertEqual(generation_config.num_return_sequences, k)
            processor = logits_processor[0]
            self.assertEqual(processor._num_beams, k)
            self.assertEqual(processor.count, 0)
            processor.count += 1
            calls.append((k, ids.tolist()))
            # First target hits twice only at width 5. Second hits at rank 10 only.
            tokens = torch.zeros(2, k, dtype=torch.long)
            if k == 5:
                tokens[0, 1:3] = torch.tensor([7, 8])
            else:
                tokens[1, 9] = 9
            return torch.cat([ids.repeat_interleave(k, dim=0), tokens.view(-1, 1)], dim=1)

        model.generate.side_effect = generate
        reps = {"a": ["7", "8"], "b": ["9"]}
        stdout = io.StringIO()
        with (
            patch.object(evaluator.torch.cuda, "is_available", return_value=False),
            patch.object(evaluator.pd, "read_csv", return_value=[]),
            patch.object(evaluator, "load_item_representations", return_value=(reps, {}, [])),
            patch.object(evaluator, "build_prompts", return_value=(["one", "two"], ["a", "b"])),
            patch.object(evaluator.AutoTokenizer, "from_pretrained", return_value=tokenizer),
            patch.object(evaluator.AutoModelForCausalLM, "from_pretrained", return_value=model),
            redirect_stdout(stdout),
        ):
            evaluator.evaluate("model", "test", "reps", num_beams=width, print_samples=1)
        return stdout.getvalue(), calls

    def test_independent_searches(self):
        output, calls = self.run_eval()
        self.assertEqual([k for k, _ in calls], [5, 10])
        self.assertEqual(calls[0][1], calls[1][1])
        self.assertIn("Recall@5: 0.500000", output)
        self.assertIn("Recall@10: 0.500000", output)
        self.assertIn(f"NDCG@5: {0.5 / math.log2(3):.6f}", output)
        self.assertIn(f"NDCG@10: {0.5 / math.log2(11):.6f}", output)
        self.assertEqual(output.count("PROMPT:"), 1)
        self.assertIn("BEAM WIDTH 5:", output)
        self.assertIn("BEAM WIDTH 10:", output)

    def test_single_width(self):
        for k, other in [(5, 10), (10, 5)]:
            with self.subTest(width=k):
                output, calls = self.run_eval(k)
                self.assertEqual([width for width, _ in calls], [k])
                self.assertIn(f"Recall@{k}:", output)
                self.assertNotIn(f"@{other}:", output)


if __name__ == "__main__":
    unittest.main()
