from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path

from shared_scale import build_pool
from shared_scale import common as C


class SharedPoolSmokeTest(unittest.TestCase):
    def _write_fixture(self, root: Path) -> None:
        for spec in build_pool.input_specs():
            path = root / spec.basename
            rows = []
            # Both generators see identical problems.  Rotating the outcome by
            # generator provides multiple feasible candidates per problem.
            origin_offset = 0 if spec.origin_tag.startswith("Qwen") else 2
            for problem_index in range(30):
                problem_id = (
                    f"lcb_{problem_index}" if spec.benchmark == "lcb"
                    else f"cf_{2000 + problem_index // 5}_{chr(65 + problem_index % 5)}"
                )
                group = (
                    problem_id if spec.benchmark == "lcb"
                    else "_".join(problem_id.split("_")[:2])
                )
                for sample_index in range(2):
                    label = C.LABELS[(problem_index + sample_index + origin_offset) % len(C.LABELS)]
                    rows.append({
                        "sample_id": f"{problem_id}#s{sample_index}",
                        "problem_id": problem_id,
                        "source": spec.benchmark,
                        "group": group,
                        "problem": f"Problem {spec.benchmark} {problem_index}",
                        "code": f"# fixture solution\nprint({problem_index + sample_index})",
                        "true_label": label,
                        "truncated": False,
                    })
            C.atomic_write_jsonl(path, rows)
            summary = {
                "complete": True,
                "rerun_limit": None,
                "output_file": str(path.resolve()),
                "failure_precedence": ["runtime_error", "timeout", "wrong_answer", "passed"],
                "changed_count": 0,
            }
            C.atomic_write_json(path.with_name(path.name.replace(".records.jsonl", ".summary.json")), summary)

    def test_deterministic_stratified_pool(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            corrected = root / "corrected"
            corrected.mkdir()
            self._write_fixture(corrected)
            output_a = root / "pool_a.jsonl"
            output_b = root / "pool_b.jsonl"
            base_args = dict(
                size=20,
                seed=17,
                max_per_group=5,
                corrected_dir=str(corrected),
                original_dir=str(root / "unused"),
                input=[],
                allow_uncorrected_labels=False,
                force=False,
            )
            _, _, info_a = build_pool.build_pool(argparse.Namespace(output=str(output_a), **base_args))
            _, _, info_b = build_pool.build_pool(argparse.Namespace(output=str(output_b), **base_args))
            rows_a = C.read_jsonl(output_a)
            rows_b = C.read_jsonl(output_b)
            self.assertEqual(rows_a, rows_b)
            self.assertEqual(len(rows_a), 20)
            self.assertEqual(len({(r["benchmark"], r["problem_id"]) for r in rows_a}), 20)
            self.assertEqual(set(r["true_label"] for r in rows_a), set(C.LABELS))
            self.assertTrue(info_a["corrected_labels_verified"])
            self.assertTrue(info_b["production_ready"])
            # Different output files have byte-identical manifests.
            self.assertEqual(C.sha256_file(output_a), C.sha256_file(output_b))

    def test_missing_corrected_labels_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            originals = root / "originals"
            originals.mkdir()
            self._write_fixture(originals)
            for summary in originals.glob("*.summary.json"):
                summary.unlink()
            with self.assertRaisesRegex(RuntimeError, "refusing to build"):
                build_pool.resolve_inputs(root / "missing", originals, {}, False)


if __name__ == "__main__":
    unittest.main()
