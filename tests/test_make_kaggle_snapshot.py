import importlib.util
import tempfile
import unittest
import zipfile
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SNAPSHOT_SCRIPT = PROJECT_ROOT / "scripts" / "make_kaggle_snapshot.py"


def load_snapshot_module():
    spec = importlib.util.spec_from_file_location(
        "elasticmind_make_kaggle_snapshot",
        SNAPSHOT_SCRIPT,
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestMakeKaggleSnapshot(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.snapshot = load_snapshot_module()

    def test_engine_model_sources_included(self):
        paths = self.snapshot.collect_source_files(PROJECT_ROOT)

        self.assertIn("engine/models/model_catalog.py", paths)
        self.assertIn("engine/models/model_analyzer.py", paths)

    def test_test_model_catalog_included(self):
        paths = self.snapshot.collect_source_files(PROJECT_ROOT)

        self.assertIn("tests/test_model_catalog.py", paths)

    def test_kaggle_cpu_validation_source_included(self):
        paths = self.snapshot.collect_source_files(PROJECT_ROOT)

        self.assertIn("experiments/cloud/kaggle_cpu_validation.py", paths)
        self.assertIn(
            "experiments/cloud/kaggle_cpu_validation.py",
            self.snapshot.REQUIRED_SOURCE_FILES,
        )

    def test_all_required_source_files_are_collected(self):
        paths = self.snapshot.collect_source_files(PROJECT_ROOT)

        for required in self.snapshot.REQUIRED_SOURCE_FILES:
            with self.subTest(required=required):
                self.assertIn(required, paths)

    def test_model_artifacts_excluded(self):
        artifact_paths = (
            "models/model.gguf",
            "engine/models/model.gguf",
            "engine/models/model.safetensors",
            "engine/models/model.bin",
            "engine/models/model.pt",
            "engine/models/model.pth",
            "engine/models/model.onnx",
        )

        for path in artifact_paths:
            with self.subTest(path=path):
                self.assertTrue(self.snapshot.should_exclude(path))

    def test_engine_model_source_not_excluded_by_parent_directory(self):
        self.assertFalse(
            self.snapshot.should_exclude("engine/models/model_catalog.py")
        )
        self.assertFalse(
            self.snapshot.should_exclude("engine/models/model_analyzer.py")
        )

    def test_cache_and_secret_paths_excluded(self):
        excluded_paths = (
            "engine/models/__pycache__/model_catalog.py",
            "engine/models/model_catalog.pyc",
            "engine/models/.env",
            "configs/service-account.json",
            "experiments/cloud/reports/report.json",
            "benchmarks/waqb_smoke/result.json",
        )

        for path in excluded_paths:
            with self.subTest(path=path):
                self.assertTrue(self.snapshot.should_exclude(path))

    def test_built_snapshot_includes_model_sources_and_excludes_artifacts(self):
        with tempfile.TemporaryDirectory() as temp_name:
            temp_root = Path(temp_name)
            project = temp_root / "project"
            output_root = temp_root / "output"

            required_paths = tuple(self.snapshot.REQUIRED_SOURCE_FILES)
            for relative in required_paths:
                path = project / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("source", encoding="utf-8")

            artifact = project / "engine" / "models" / "blocked.gguf"
            artifact.write_bytes(b"model-artifact")

            summary = self.snapshot.build_snapshot(
                repo_root=project,
                output_root=output_root,
                stamp="TESTSNAPSHOT",
            )
            archive_path = Path(summary["archive_path"])

            with zipfile.ZipFile(archive_path, "r") as archive:
                names = archive.namelist()

            for relative in required_paths:
                self.assertIn(relative, names)
            self.assertNotIn("engine/models/blocked.gguf", names)
            self.assertEqual(summary["verification"]["status"], "VERIFIED")


if __name__ == "__main__":
    unittest.main()
