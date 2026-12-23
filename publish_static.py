"""Publish the existing VisionCompare Three.js UI as a Hugging Face Static Space.

Place this file in the VisionCompare-AI project folder. It does not modify the
original frontend, GitHub repository or model files. No token is stored in code.
"""
from argparse import ArgumentParser
from html import escape
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import Request, urlopen
import json
import shutil
import tempfile

DEFAULT_API = "https://special-yodel-g4v56p6jjx5q29v9x-7860.app.github.dev"
ROOT = Path(__file__).resolve().parent

def replace_exact(s, old, new):
    if old not in s:
        raise RuntimeError(f"Expected frontend reference missing: {old}")
    return s.replace(old, new)

def prepare(root, destination, base):
    source = root / "frontend"
    if not (source / "index.html").is_file() or not (source / "app.js").is_file():
        raise FileNotFoundError("Put publish_static.py inside the VisionCompare-AI folder.")
    shutil.copytree(source, destination, dirs_exist_ok=True)
    shutil.copy2(root / "results" / "benchmark.json", destination / "benchmark.json")
    # The Python API hosts its own Swagger UI. These files are not needed here.
    for file in (destination / "vendor").glob("swagger-ui*"):
        file.unlink()
    (destination / "vendor" / "SWAGGER-LICENSE.txt").unlink(missing_ok=True)
    html_path = destination / "index.html"
    html = html_path.read_text(encoding="utf-8")
    html = replace_exact(html, 'href="/docs"', f'href="{escape(base)}/docs" target="_blank" rel="noopener"')
    html = replace_exact(html, 'href="/api/benchmark"', 'href="benchmark.json"')
    html = replace_exact(html, "Confidence bars update from the API", "Confidence bars update from the hosted API")
    html = replace_exact(html, "Academic research prototype · Confidence is not accuracy", "Academic research prototype · Live API requires the Codespace to be running")
    html_path.write_text(html, encoding="utf-8")
    js_path = destination / "app.js"
    js = js_path.read_text(encoding="utf-8")
    for endpoint in ("health", "predict"):
        js = replace_exact(js, f"fetch('/api/{endpoint}'", f"fetch({json.dumps(base + '/api/' + endpoint)}")
    js = replace_exact(js, "fetch('/api/benchmark')", "fetch('benchmark.json')")
    js = replace_exact(js, "Check server availability or run the evaluation script.", "The saved benchmark is unavailable; check the deployed benchmark.json file.")
    js = replace_exact(js, "Prediction failed: ${e.message}. Please try again.", "Prediction failed: ${e.message}. Check that the cloud backend is running and port 7860 is public.")
    js_path.write_text(js, encoding="utf-8")
    card = f"""---
title: VisionCompare AI
emoji: 🔬
colorFrom: blue
colorTo: purple
sdk: static
app_file: index.html
pinned: false
---

# VisionCompare AI

Comparison of SwiftFormer-S (ICCV 2023) and RepViT-M0.9 (CVPR 2024).
This is the Three.js frontend; the real predictions use the FastAPI backend
running in a GitHub Codespace, not a Python process inside this Static Space.

- Backend and API docs: {base}/docs
- GitHub source: https://github.com/manalkhawaja495-alt/VisionCompare-AI
- SwiftFormer model: https://huggingface.co/manal-mk/visioncompare-swiftformer
- RepViT model: https://huggingface.co/manal-mk/visioncompare-repvit

The saved benchmark is available even when the API is offline.
The live prediction service requires the Codespace to be running and its
application port to be public. Codespaces are temporary and have usage limits.
Do not upload sensitive images: this is a public academic demonstration.

The original pretrained checkpoint authors are credited in the source repository.
The performance table distinguishes published ImageNet-1K results from the
project's actual 300-image ImageNetV2 evaluation.
"""
    (destination / "README.md").write_text(card, encoding="utf-8")
    return destination

def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--api-url", default=DEFAULT_API)
    parser.add_argument("--space-name", default="visioncompare-ai")
    parser.add_argument("--confirm-public", action="store_true")
    parser.add_argument("--prepare-only", type=Path, help="Build a local preview instead of uploading")
    args = parser.parse_args()
    base = args.api_url.rstrip("/")
    parsed = urlsplit(base)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path:
        parser.error("Provide a public HTTPS backend origin without a path, credentials or query.")
    if args.prepare_only:
        dest = args.prepare_only.resolve()
        if dest.exists():
            parser.error("Choose a new preview output directory.")
        prepare(ROOT, dest, base)
        print(f"Prepared local preview at {dest}")
        return
    if not args.confirm_public:
        parser.error("Add --confirm-public when ready to publish the frontend publicly.")
    # Check the backend before publishing. No credentials are sent to the API.
    try:
        req = Request(base + "/api/health", headers={"Origin": "https://manal-mk-visioncompare-ai.hf.space"})
        with urlopen(req, timeout=25) as response:
            health = json.load(response)
            if health.get("status") != "ready":
                raise RuntimeError("The backend is not ready.")
            if response.headers.get("Access-Control-Allow-Origin") not in ("*", "https://manal-mk-visioncompare-ai.hf.space"):
                raise RuntimeError("The backend does not allow cross-origin frontend requests.")
        print("Backend health check passed:", health)
    except Exception as exc:
        raise SystemExit(f"Could not connect to the API. Make sure Codespace is running and port 7860 is public. {exc}")
    from huggingface_hub import HfApi
    api = HfApi()
    owner = api.whoami()["name"]
    repo = f"{owner}/{args.space_name}"
    info = api.space_info(repo_id=repo)
    if getattr(info, "sdk", None) != "static":
        raise SystemExit(f"{repo} is not a Static Space. Nothing was uploaded.")
    with tempfile.TemporaryDirectory(prefix="visioncompare-static-") as tmp:
        destination = prepare(ROOT, Path(tmp) / "site", base)
        api.upload_folder(
            repo_id=repo, repo_type="space", folder_path=destination,
            commit_message="Publish VisionCompare frontend connected to cloud API",
        )
    print("Frontend uploaded successfully!")
    print(f"https://huggingface.co/spaces/{repo}")
    print(f"API docs: {base}/docs")
    print("Keep the Codespace running during live demos. Reopen and restart it after idle timeout.")

if __name__ == "__main__":
    main()
