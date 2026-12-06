"""Numeric-only import checks use synthetic bytes, never research training."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import tempfile
import unittest

import pandas as pd

from src import artifacts
from src.checkpoints import CheckpointSession
from src.evaluation.ablation_review import read_blob, selected_review, complete_bundle_tables
from src.evaluation.analysis_cache import analysis_tables
from src.evaluation.ablation_analysis import METRICS, tables_from_summary
from tools.import_ablation_review import safe_relative
from tools.import_complete_ablations import publish_new_files
from src import updated_workflow
from src.ablations import SWEEPS
from src.study_protocol import StudyProtocol


class AblationReviewTests(unittest.TestCase):
    def test_full_bundle_review_clears_superseded_missing_export_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            rows = [{"condition": "clean", "parameter": parameter, "value": value, "fold": 0,
                     "problem": "fold_0_clean", "run_id": parameter, "run": f"results/runs/{parameter}",
                     **dict.fromkeys(METRICS, .2)}
                    for parameter, value in (("baseline", None), ("uniform", None), ("alpha", 0.))]
            for row in rows:
                artifacts.save_json(root / row["run"] / "resources.json", {"actual_device": "CPU"})
            index = {"protocol": {"problems": ["fold_0_clean"]}}
            index_path = root / "results/ablations/synthetic/study.json"
            artifacts.save_json(index_path, index)
            destination = root / "analysis"
            destination.mkdir()
            pd.DataFrame([{"reason": "old truncated export"}]).to_csv(destination / "unavailable_exports.csv", index=False)
            with patch("src.evaluation.ablation_review.ablations.load_study", return_value=(index, pd.DataFrame(rows))):
                tables = analysis_tables(index_path, destination, lambda: complete_bundle_tables(index_path, root))
            self.assertTrue(tables["unavailable_exports"].empty)
            self.assertTrue(pd.read_csv(destination / "unavailable_exports.csv").empty)
            self.assertEqual(tables["coverage"].completed.sum(), 1)

    def test_import_is_idempotent_and_checks_conflicts_before_copying(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            source = root / "staging/numeric"
            source.parent.mkdir()
            source.write_bytes(b"original synthetic result")
            relative = "results/runs/synthetic/numeric"
            self.assertEqual(publish_new_files(root, {relative: source}), 1)
            self.assertEqual(publish_new_files(root, {relative: source}), 0)
            source.write_bytes(b"conflicting bytes")
            with self.assertRaisesRegex(ValueError, "Existing artifact differs"):
                publish_new_files(root, {"results/would_be_new": source, relative: source})
            self.assertFalse((root / "results/would_be_new").exists())
            self.assertEqual((root / relative).read_bytes(), b"original synthetic result")
            with self.assertRaises(ValueError):
                publish_new_files(root, {"../outside": source})

    def test_review_blob_checks_bytes_and_rejects_path_escape(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            path = root / "results/ablation_reviews/synthetic/blobs/test"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"synthetic numeric export")
            entry = {"path": path.relative_to(root).as_posix(), "sha256": artifacts._file_digest(path)}
            self.assertEqual(read_blob(root, entry), path.read_bytes())
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                read_blob(root, entry)
            with self.assertRaisesRegex(ValueError, "review namespace"):
                read_blob(root, {"path": "../outside", "sha256": entry["sha256"]})
            session = CheckpointSession()
            self.assertEqual(session.open(root / "results/runs/ablations", {"synthetic": True},
                                          allow_execution=False), (None, None))

    def test_duplicate_configuration_cannot_inflate_summary(self):
        row = {"condition": "clean", "parameter": "alpha", "value": 0., "fold": 0}
        with self.assertRaisesRegex(ValueError, "Duplicate parameter/fold"):
            tables_from_summary({"protocol": {"problems": ["fold_0_clean"]}}, pd.DataFrame([row, row]))

    def test_missing_folds_remain_visible_in_aggregates(self):
        rows = [{"condition": "clean", "parameter": parameter, "value": value, "fold": 0,
                 "problem": "fold_0_clean", "run_id": parameter, **dict.fromkeys(METRICS, .2)}
                for parameter, value in (("baseline", None), ("uniform", None), ("alpha", 0.))]
        tables = tables_from_summary({"protocol": {"problems": [f"fold_{i}_clean" for i in range(3)]}},
                                    pd.DataFrame(rows))
        self.assertEqual(int(tables["coverage"].completed.sum()), 1)
        self.assertFalse(tables["fold_summary"].complete_folds.any())
        self.assertTrue(tables["fold_summary"].n_folds.eq(1).all())

    def test_changed_primary_binding_and_unsafe_archive_members_stop_review(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            primary = root / "results/fresh_studies/synthetic/study.json"
            artifacts.save_json(primary, {"complete": True})
            review = root / "results/ablation_reviews/synthetic/study.json"
            artifacts.save_json(review, {"scope": "verified_numeric_review_only", "primary_index":
                primary.relative_to(root).as_posix(), "primary_sha256": "wrong"})
            artifacts.save_json(root / "results/ablation_reviews/latest.json", {
                "index": review.relative_to(root).as_posix(), "sha256": artifacts._file_digest(review)})
            with self.assertRaisesRegex(ValueError, "different primary study"):
                selected_review(root, primary)
        for path in ("../file", "/absolute", "C:/outside", "folder\\file"):
            with self.assertRaises(ValueError):
                safe_relative(path)

    def test_exact_full_bundles_supersede_numeric_view_without_duplicate_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            primary = root / "results/fresh_studies/synthetic/study.json"
            artifacts.save_json(primary, {"complete": True})
            row = {"problem": "fold_0_clean", "parameter": "alpha", "value": 0.,
                   "run": "results/runs/ablations/synthetic"}
            review = root / "results/ablation_reviews/synthetic/study.json"
            artifacts.save_json(review, {"scope": "verified_numeric_review_only", "primary_index":
                primary.relative_to(root).as_posix(), "primary_sha256": artifacts._file_digest(primary), "records": [row]})
            artifacts.save_json(root / "results/ablation_reviews/latest.json", {
                "index": review.relative_to(root).as_posix(), "sha256": artifacts._file_digest(review)})
            full = root / "results/ablations/synthetic/study.json"
            payload = {"protocol": {"original_report": primary.relative_to(root).as_posix()}, "records": []}
            artifacts.save_json(full, payload)
            self.assertEqual(selected_review(root, primary, full_index=full), review)
            payload["records"] = [row]
            artifacts.save_json(full, payload)
            self.assertIsNone(selected_review(root, primary, full_index=full))

    def test_explicit_partial_selection_is_bound_to_primary_and_index_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            primary = root / "results/fresh_studies/synthetic/study.json"
            artifacts.save_json(primary, {"complete": True})
            problem = SimpleNamespace(key="fold_0_clean", baseline={"path": Path("teacher")})
            study = SimpleNamespace(report_path=primary, source_fingerprint="original",
                                    ablation_problems=lambda folds: [problem])
            record = {"complete": False, "protocol": {"original_report": primary.relative_to(root).as_posix(),
                "original_source": "original", "seed": 6304, "updates": 100, "sweeps": SWEEPS,
                "problems": [problem.key], "teachers": ["teacher"]}}
            first = root / "results/ablations/first/study.json"
            second = root / "results/ablations/second/study.json"
            artifacts.save_json(first, record)
            artifacts.save_json(second, record)
            pointer = root / "results/ablations/review_selection.json"
            artifacts.save_json(pointer, {"index": second.relative_to(root).as_posix(),
                "sha256": artifacts._file_digest(second), "primary_index": primary.relative_to(root).as_posix(),
                "primary_sha256": artifacts._file_digest(primary)})
            self.assertEqual(updated_workflow._saved_ablation_index(root, study, StudyProtocol()), second)
            self.assertFalse(artifacts.load_json(second)["complete"])
            record["complete"] = True
            artifacts.save_json(second, record)
            with self.assertRaisesRegex(ValueError, "explicit ablation review selection changed"):
                updated_workflow._saved_ablation_index(root, study, StudyProtocol())


if __name__ == "__main__":
    unittest.main()
