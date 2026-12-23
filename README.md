---
title: VisionCompare AI
emoji: 🔬
colorFrom: blue
colorTo: purple
sdk: docker
app_port: 7860
pinned: false
---

# VisionCompare AI

**A comparative analysis of SwiftFormer-S (ICCV 2023) and RepViT-M0.9 (CVPR 2024), with a live Three.js visualization.**

Both papers tackle efficient image classification. The project reuses the authors' publicly available pretrained weights rather than claiming to train the architectures from scratch. Both checkpoints and their licenses are included. The frontend and FastAPI backend are served by one process; deploying the Docker Space makes the website and REST API live at the same URL. The assignment's Gradio suggestion is optional; FastAPI provides a documented, directly callable API.

## 1. Run on Windows (HP or Dell)

1. Extract the ZIP. Open the `VisionCompare-AI` folder in VS Code.
2. Open Terminal (PowerShell). Python 3.10–3.12 recommended.
3. Execute these commands **inside the project folder**:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
python -m pip install -r requirements.txt
python -m uvicorn app:app --host 127.0.0.1 --port 7860
```

If activation is blocked, do not change global security settings; use `.\.venv\Scripts\python.exe -m pip install ...` and `.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 7860` instead. You can also double-click `start_windows.bat`. Allow the initial dependency installation to finish. This requires Internet and several GB of storage; the supplied weights eliminate a second model download. No Node.js is required because Three.js is vendored locally.

- Website: http://127.0.0.1:7860
- Interactive API Swagger: http://127.0.0.1:7860/docs
- Health: http://127.0.0.1:7860/api/health
- Benchmark: http://127.0.0.1:7860/api/benchmark

To stop, press Ctrl+C. To start again after installation, activate the existing environment and run only the uvicorn command. On Linux/macOS create `python3 -m venv .venv`, run `source .venv/bin/activate`, then the same pip and uvicorn commands.

## 2. How it works

- `model.py`: shared RGB preprocessing (bicubic resize, center crop 224x224, ImageNet normalization); loads the two original safetensors checkpoints, evaluates both with `torch.inference_mode()`, converts logits into probabilities using softmax, returns top 5 classes and forward-pass milliseconds. All 1,000 labels are preserved.
- `app.py`: FastAPI server; `/api/predict` accepts multipart field `file`; validates image size and decodability; calls the same pipeline; `/api/benchmark` reads measured metrics.
- `frontend/`: HTML, CSS and JavaScript, with actual Three.js WebGL scene, OrbitControls, upload, error/loading states, and live bars representing the top probability. The model motifs are conceptual, not literal internal layers or feature activations.
- `evaluate.py`: identical sample, preprocessing, top-1 and top-5 metrics for both models, CPU batch size 1, warmups, alternating inference order. The individual predictions and timings are saved in CSV.
- `weights/`: the original author-trained weights distributed by timm, configuration files and upstream licenses.
- `results/`: measured benchmark JSON and per-image predictions CSV. Paper numbers are separately labeled.
- `publish_hf.py`: optional, authenticated deployment script (does not contain credentials).
- `docs/`: report, class presentation, demo guidance and viva notes.

**Confidence vs accuracy:** confidence is the model's softmax score for one image. Accuracy is the percentage of correctly classified labeled images. A high confidence is not a guarantee of correctness.

## 3. Run the benchmark again

The papers both used ImageNet-1K. To avoid testing on a subset that may overlap their original training images, this project uses a seeded sample of the ImageNetV2 matched-frequency test set (10,000 images, same 1,000 class indices). The separate test-set paper is a dataset reference, not one of the two compared papers. Download from the authors' Hub dataset (about 1.26 GB):

https://huggingface.co/datasets/vaishaal/ImageNetV2/resolve/main/imagenetv2-matched-frequency.tar.gz

Save outside the repository and run:

```powershell
python evaluate.py --archive "C:\path\imagenetv2-matched-frequency.tar.gz" --samples 300 --seed 42
```

Use `--samples 10000` for full-set testing if time and resources permit. Results vary by hardware. The script selects the sample before seeing model predictions. Do not compare the subset accuracy directly against the published full ImageNet-1K accuracy as if it were a reproduction. The local implementation is unfused; checkpoint file size and loaded parameter count may differ from paper deployment architecture statistics. Timing excludes upload, preprocessing and softmax. The median and p95 are also saved.

## 4. Publish model repositories and live Hugging Face website (free CPU)

You need your own Hugging Face account. The project has been built to run locally; **public publication requires your own account authorization.**

1. Sign in at https://huggingface.co/ and open https://huggingface.co/settings/tokens. Create a token with permission to create/write the repositories in your account.
2. In your local VS Code terminal, inside the activated environment, run `hf auth login`. Paste the token into the private terminal prompt only; never paste it into the code, chat, report or GitHub.
3. Run `python publish_hf.py --confirm-public`. This creates two public model repositories with the original checkpoint and attribution, and a public Docker Space named `visioncompare-ai` containing the API, UI, benchmark and checkpoints. Choose `--space-name visioncompare-ai-team` if the default name conflicts. Review the script first; it updates files in repositories with those exact names if they already exist.
4. Open the Space URL printed by the script. Wait until the build says Running. Open the app and test an upload. The Space's direct app URL (open the Space in a new tab) serves `/api/predict`, `/api/health` and `/docs` on the same domain.
5. Keep the printed links in `docs/published_links.json`. Add them to the report and slides prior to final submission. The Space may sleep on free CPU and take time to wake; no paid GPU is necessary. Test the live URL before class.

If you prefer manual upload: create two public **Model** repositories and one **Docker** Space (CPU Basic), upload the relevant weights under `model.safetensors` plus config/license and a model card; upload `README.md`, `Dockerfile`, `.dockerignore`, `requirements.txt`, `app.py`, `model.py`, `weights/`, `frontend/`, and `results/benchmark.json` to the Space root. Don't upload any secrets or venv files.

## 5. GitHub repository

Create an empty public repository named `VisionCompare-AI` in your own GitHub account, then use the local Git terminal. Check `.gitignore` before adding files. The two weights are each under GitHub's 100 MB file limit. You can additionally exclude `weights/*.safetensors` if you prefer downloading from the original Hub models instead; the loader supports that fallback. The Docker Space upload should retain both weights for offline startup. Make sure the final repo has the source, README, and the tested public Space link.

```powershell
git init
git add .
git commit -m "VisionCompare AI research comparison"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/VisionCompare-AI.git
git push -u origin main
```

Use your verified username and repo URL. Authenticate through GitHub's official flow. Do not embed passwords or tokens in URLs. If Git is not installed, upload the files using GitHub's web interface. The live frontend URL is the direct Hugging Face Space app URL; a separate GitHub Pages site is unnecessary.

## 6. API example

Local PowerShell (specify `curl.exe` to avoid PowerShell alias):

```powershell
curl.exe -X POST -F "file=@frontend/samples/example-1.jpg" http://127.0.0.1:7860/api/predict
```

Or use Swagger `/docs` and click Try it out. After deployment, replace the local base URL with the direct Space app URL. Response includes labels, confidence (%), latency (ms), parameter count, weight size (MiB), and top 5 classes. The models run on CPU; results are generated by the actual checkpoint, never by canned predictions.

## 7. Sources and license

1. Shaker, A. et al. (2023). *SwiftFormer: Efficient Additive Attention for Transformer-based Real-time Mobile Vision Applications*. IEEE/CVF ICCV. DOI: https://doi.org/10.1109/ICCV51070.2023.01598 . Open paper: https://openaccess.thecvf.com/content/ICCV2023/html/Shaker_SwiftFormer_Efficient_Additive_Attention_for_Transformer-Based_Real-Time_Mobile_Vision_Applications_ICCV_2023_paper.html . Original code: https://github.com/Amshaker/SwiftFormer . Author-trained weights: https://huggingface.co/timm/swiftformer_s.dist_in1k .
2. Wang, A. et al. (2024). *RepViT: Revisiting Mobile CNN From ViT Perspective*. IEEE/CVF CVPR. DOI: https://doi.org/10.1109/CVPR52733.2024.01506 . IEEE: https://ieeexplore.ieee.org/document/10657330 . Original code: https://github.com/THU-MIG/RepViT . Author-trained weights: https://huggingface.co/timm/repvit_m0_9.dist_300e_in1k .
3. Recht, B. et al. (2019). *Do ImageNet Classifiers Generalize to ImageNet?* ICML. https://proceedings.mlr.press/v97/recht19a.html . Dataset: https://huggingface.co/datasets/vaishaal/ImageNetV2 .
4. PyTorch: https://pytorch.org/ ; timm: https://huggingface.co/docs/timm ; FastAPI: https://fastapi.tiangolo.com/ ; Three.js: https://threejs.org/ (MIT license included in frontend/vendor); Hugging Face Docker Spaces: https://huggingface.co/docs/hub/spaces-sdks-docker . Pillow: https://python-pillow.org/ ; safetensors: https://huggingface.co/docs/safetensors/ .

Both upstream model licenses are included. The original model papers and code are credited, and the project creates no new model-training claims. Sample pictures are evaluation-set excerpts for educational demonstration; original image rights remain with their owners. You are responsible for reviewing source licenses and your institution's rules before public posting. Only upload your own non-sensitive images to the public Space.

Swagger UI assets are bundled locally from https://github.com/swagger-api/swagger-ui (Apache-2.0; see `frontend/vendor/SWAGGER-LICENSE.txt`), so `/docs` does not require an external CDN.
