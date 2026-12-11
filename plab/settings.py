"""Edit MODELS to match the output of `ollama list`, or set the PLAB_MODELS environment variable."""
import os

MODELS = [m.strip() for m in os.environ.get("PLAB_MODELS", "llama3.2:3b,qwen2.5:7b").split(",") if m.strip()]
FAST = MODELS[0]      # small model: used for fast iteration
STRONG = MODELS[-1]   # bigger model: used for cross-checks

# Options sent to Ollama for experiments. num_predict caps output length (keeps runs short);
# num_ctx makes the context window explicit instead of relying on Ollama's default.
DEFAULT_OPTIONS = {"temperature": 0.7, "num_predict": 120, "num_ctx": 4096}
