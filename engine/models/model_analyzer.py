
import json
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODEL_DIRECTORY = PROJECT_ROOT / "models"

SUPPORTED_FORMATS = {
    ".gguf",
    ".safetensors",
    ".bin",
    ".pt",
    ".pth"
}


class ModelAnalyzer:

    def __init__(self):
        MODEL_DIRECTORY.mkdir(parents=True, exist_ok=True)

    def analyze_model(self, model_path):

        path = Path(model_path)

        if not path.exists() or not path.is_file():
            return {"error": "Model file not found"}

        extension = path.suffix.lower()

        if extension not in SUPPORTED_FORMATS:
            return {"error": "Unsupported model file format"}

        size_bytes = path.stat().st_size
        size_gb = size_bytes / (1024 ** 3)

        # Preliminary planning heuristic, not measured RAM usage.
        estimated_weight_memory = size_gb * 1.2

        return {
            "filename": path.name,
            "format": extension.replace(".", "").upper(),
            "size_gb": round(size_gb, 3),
            "estimated_weight_memory_gb": round(
                estimated_weight_memory, 3
            ),
            "estimate_type": "Rough planning heuristic",
            "quantization": (
                "Not inspected yet"
                if extension == ".gguf"
                else "Not detected"
            ),
            "kv_cache_included": False,
            "runtime_overhead_included": False
        }

    def scan_models(self):

        results = []

        for path in MODEL_DIRECTORY.rglob("*"):

            if path.is_file() and path.suffix.lower() in SUPPORTED_FORMATS:
                results.append(self.analyze_model(path))

        return results

    def display_report(self):

        models = self.scan_models()

        print("\n========== ELASTICMIND ==========")
        print("       MODEL INTELLIGENCE")
        print("=================================")

        if not models:
            print("\nNo model files found.")
            print("Model directory:", MODEL_DIRECTORY)
            return

        print(json.dumps(models, indent=4))


if __name__ == "__main__":

    analyzer = ModelAnalyzer()
    analyzer.display_report()
