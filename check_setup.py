"""
Setup checker for the Ops Flo AI assessment project.

Run it from the project root, with the virtual environment activated:

    python check_setup.py

It checks that this machine can run both tasks:
  1. Python version
  2. Required packages are installed
  3. The .env file has GROQ_API_KEY and GROQ_MODEL
  4. The Groq API answers a tiny test prompt
  5. The embedding model loads and turns text into vectors

The first run downloads the embedding model (about 90 MB) into the
Hugging Face cache in your home folder, so it needs an internet connection.
"""

import importlib
import os
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

# Same quiet settings as task4's embeddings.py: hide the model-loading progress
# bar and the Hugging Face notice. Must be set before those libraries are imported.
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_VERBOSITY", "error")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

PROJECT_ROOT = Path(__file__).resolve().parent
ENV_FILE = PROJECT_ROOT / ".env"

# Import name -> package name on PyPI (they are not always the same)
REQUIRED_PACKAGES = {
    "groq": "groq",
    "dotenv": "python-dotenv",
    "pydantic": "pydantic",
    "sentence_transformers": "sentence-transformers",
    "chromadb": "chromadb",
    "pytest": "pytest",
}

# Must match the embedding model used in Task 4
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
PLACEHOLDER_KEY = "your_groq_api_key_here"


def check_python_version() -> bool:
    current = sys.version_info
    print(f"  Found Python {current.major}.{current.minor}.{current.micro}")
    if current < (3, 10):
        print("  FAIL  Python 3.10 or newer is required (3.12 recommended).")
        return False
    if (current.major, current.minor) != (3, 12):
        print("  Note: this project was tested with Python 3.12.")
    return True


def check_packages() -> bool:
    all_found = True
    for import_name, pypi_name in REQUIRED_PACKAGES.items():
        try:
            importlib.import_module(import_name)
            print(f"  OK    {pypi_name} {version(pypi_name)}")
        except (ImportError, PackageNotFoundError):
            print(f"  FAIL  {pypi_name} is not installed")
            all_found = False
    return all_found


def check_env_settings() -> bool:
    from dotenv import load_dotenv

    if not ENV_FILE.exists():
        print("  FAIL  .env not found. Copy .env.example to .env and add your key.")
        return False
    load_dotenv(ENV_FILE)

    api_key = os.getenv("GROQ_API_KEY", "").strip()
    model_name = os.getenv("GROQ_MODEL", "").strip()
    settings_ok = True

    if not api_key or api_key == PLACEHOLDER_KEY:
        print("  FAIL  GROQ_API_KEY is missing or still the placeholder.")
        settings_ok = False
    else:
        print("  OK    GROQ_API_KEY is set (value hidden)")

    if not model_name:
        print("  FAIL  GROQ_MODEL is missing.")
        settings_ok = False
    else:
        print(f"  OK    GROQ_MODEL = {model_name}")

    return settings_ok


def check_groq_api() -> bool:
    from groq import Groq

    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    model_name = os.getenv("GROQ_MODEL")
    try:
        response = client.chat.completions.create(
            model=model_name,
            messages=[{"role": "user", "content": "Reply with exactly the word OK."}],
            temperature=0,
            # Reasoning models spend part of this budget "thinking" before answering
            max_completion_tokens=300,
        )
    except Exception as error:  # network, auth or model errors: show them clearly
        print(f"  FAIL  {type(error).__name__}: {error}")
        return False

    reply = (response.choices[0].message.content or "").strip()
    print(f"  OK    {model_name} replied: {reply!r}")
    return True


def check_embedding_model() -> bool:
    from sentence_transformers import SentenceTransformer

    try:
        model = SentenceTransformer(EMBEDDING_MODEL_NAME)
        vectors = model.encode(
            ["The motor bearing is overheating.", "The pump seal is leaking."]
        )
    except Exception as error:  # usually a failed download (no internet / SSL)
        print(f"  FAIL  {type(error).__name__}: {error}")
        return False

    print(f"  OK    {EMBEDDING_MODEL_NAME} loaded")
    print(f"        2 sentences -> array of shape {vectors.shape}")
    print(f"        max input length: {getattr(model, 'max_seq_length', 'unknown')} tokens")
    return True


def main() -> int:
    results = {}

    print("[1] Python version")
    results["Python version"] = check_python_version()

    print("\n[2] Packages")
    results["Packages"] = check_packages()
    if not results["Packages"]:
        print("\nInstall the packages first: pip install -r requirements.txt")
        return 1

    print("\n[3] .env settings")
    results[".env settings"] = check_env_settings()

    print("\n[4] Groq API")
    if results[".env settings"]:
        results["Groq API"] = check_groq_api()
    else:
        print("  SKIPPED  fix the .env settings first")
        results["Groq API"] = False

    print("\n[5] Embedding model")
    results["Embedding model"] = check_embedding_model()

    print("\nSummary")
    for check_name, passed in results.items():
        print(f"  {'PASS' if passed else 'FAIL'}  {check_name}")

    if all(results.values()):
        print("\nAll checks passed. This machine is ready.")
        return 0

    print("\nSome checks failed. Fix the items marked FAIL and run again.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
