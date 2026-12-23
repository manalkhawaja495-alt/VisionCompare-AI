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

A comparative analysis of SwiftFormer-S (ICCV 2023) and RepViT-M0.9 (CVPR 2024), with interactive Three.js visualization.

## Project Overview

VisionCompare AI compares two lightweight deep learning architectures for efficient image classification. Both models use original pretrained ImageNet weights and classify images into 1,000 categories.

The system compares prediction confidence, inference time, model parameters, model size, and classification accuracy.

## Live Deployment Links

- GitHub Repository: https://github.com/manalkhawaja495-alt/VisionCompare-AI
- Hugging Face Space: https://huggingface.co/spaces/manal-mk/visioncompare-ai
- Live Website: https://manal-mk-visioncompare-ai.static.hf.space
- SwiftFormer Model: https://huggingface.co/manal-mk/visioncompare-swiftformer
- RepViT Model: https://huggingface.co/manal-mk/visioncompare-repvit
- Live API Documentation: https://special-yodel-g4v56p6jjx5q29v9x-7860.app.github.dev/docs

## Key Features

- Image classification using two pretrained models
- Side-by-side model comparison
- Interactive 3D visualization
- Top 5 predictions
- Prediction confidence scores
- Real-time inference measurements
- Model parameter and size comparison
- Experimental benchmark results
- FastAPI REST API
- Swagger API documentation

## Technologies Used

- Python
- PyTorch
- FastAPI
- Uvicorn
- timm
- Hugging Face
- GitHub Codespaces
- HTML, CSS and JavaScript
- Three.js

## 1. Run Locally on Windows

Open the VisionCompare-AI folder in VS Code.

Create a virtual environment and install dependencies:

```powershell
py -3 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
python -m pip install -r requirements.txt
```

Start the application:

```powershell
python -m uvicorn app:app --host 127.0.0.1 --port 7860
```

Alternatively, run:

```powershell
.\.venv\Scripts\python.exe -m uvicorn app:app --host 127.0.0.1 --port 7860
```

Local URLs:

- Website: http://127.0.0.1:7860
- API Documentation: http://127.0.0.1:7860/docs
- Health Check: http://127.0.0.1:7860/api/health
- Benchmark: http://127.0.0.1:7860/api/benchmark

Press Ctrl+C to stop the server.

## 2. Project Structure

| File or Folder | Description |
|---|---|
| app.py | FastAPI backend |
| model.py | Model loading, preprocessing and predictions |
| evaluate.py | Model performance evaluation |
| frontend/ | User interface and 3D visualization |
| weights/ | Pretrained model checkpoints and licenses |
| results/ | Experimental benchmark and predictions |
| tests/ | API testing |
| requirements.txt | Python dependencies |
| publish_hf.py | Original model and Docker deployment script |
| publish_static.py | Hugging Face Static Space deployment |
| Dockerfile | Optional Docker configuration |
| start_windows.bat | Windows startup script |

## 3. Model Architectures

### SwiftFormer-S

- Published at ICCV 2023
- Hybrid transformer architecture
- Efficient additive attention mechanism
- Designed for efficient image classification
- Uses pretrained ImageNet weights

### RepViT-M0.9

- Published at CVPR 2024
- Lightweight convolutional neural network
- Inspired by Vision Transformer design principles
- Designed for efficient mobile vision applications
- Uses pretrained ImageNet weights

## 4. Dataset and Preprocessing

Both models were originally trained on ImageNet-1K.

For comparative evaluation, this project uses a randomly selected sample of 300 images from the ImageNetV2 matched-frequency test dataset, covering 250 classes.

Both models receive identical preprocessing:

- RGB image conversion
- Resize and center crop to 224 x 224
- ImageNet normalization
- Tensor conversion

The models perform classification across 1,000 categories.

Dataset source:

https://huggingface.co/datasets/vaishaal/ImageNetV2

## 5. Experimental Results

The following results were measured on a CPU using the same 300-image test sample.

| Metric | SwiftFormer-S | RepViT-M0.9 |
|---|---:|---:|
| Top-1 Accuracy | 58.33% | 62.00% |
| Top-5 Accuracy | 82.67% | 85.33% |
| Mean Inference Time | 41.04 ms | 42.55 ms |
| Model Parameters | 6.09 M | 5.49 M |
| Checkpoint Size | 23.31 MiB | 21.20 MiB |

RepViT achieved higher classification accuracy and used fewer parameters, while SwiftFormer achieved slightly lower average inference time in this experiment.

Inference times may vary depending on hardware and runtime conditions.

These results are separate from the original research papers' published ImageNet-1K results.

## 6. Evaluation Method

The evaluation uses:

- 300 test images
- Random seed 42
- Identical preprocessing for both models
- CPU-based inference
- Batch size of 1
- Warm-up runs
- Alternating inference order
- Top-1 and Top-5 accuracy measurements
- Forward-pass inference timing

The complete benchmark results are stored in:

- results/benchmark.json
- results/predictions.csv

To repeat the evaluation, download the ImageNetV2 matched-frequency archive and run:

```powershell
python evaluate.py --archive "C:\path\imagenetv2-matched-frequency.tar.gz" --samples 300 --seed 42
```

## 7. Cloud Deployment

The project uses two connected cloud platforms:

### Hugging Face

Hugging Face hosts the public Static Space frontend and the two model repositories.

### GitHub Codespaces

GitHub Codespaces hosts the FastAPI backend responsible for loading both models and generating real predictions.

The original Docker Space deployment could not be completed because the account encountered a subscription requirement. Therefore, the project uses a Static Space connected to an external cloud backend.

### Start the Cloud Backend

Open the existing GitHub Codespace and run:

```bash
python -m uvicorn app:app --host 0.0.0.0 --port 7860
```

If dependencies are not installed, install them first:

```bash
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
python -m pip install -r requirements.txt
```

Open the Ports tab and forward port 7860.

For the public demonstration, set its visibility to Public.

The Codespace must remain active for live predictions to work. If it stops because of inactivity, restart it, run the backend again, and check port visibility.

The static frontend and saved benchmark remain available independently of the backend.

### Update the Hugging Face Frontend

After signing in to Hugging Face and confirming that the cloud backend is running:

```powershell
.\.venv\Scripts\python.exe publish_static.py --confirm-public
```

If the backend URL changes, provide its new HTTPS address using the --api-url argument.

Never store access tokens or passwords in source code.

## 8. API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | /api/health | Check backend status |
| GET | /api/benchmark | Retrieve benchmark results |
| POST | /api/predict | Generate predictions from both models |
| GET | /docs | Interactive Swagger documentation |

Example API request:

```powershell
curl.exe -X POST -F "file=@frontend/samples/example-1.jpg" http://127.0.0.1:7860/api/predict
```

The API returns predicted classes, confidence scores, inference times, model parameters, checkpoint sizes and top five predictions.

Confidence represents the model's score for an individual prediction. It is not the same as overall classification accuracy.

## 9. Team Collaboration

VisionCompare AI is a collaborative academic project.

Both team members use a shared GitHub repository to manage source code, development, testing, research and documentation.

Team members can retrieve the latest changes using:

```bash
git pull origin main
```

## 10. Research References

### Research Paper 1

SwiftFormer: Efficient Additive Attention for Transformer-based Real-time Mobile Vision Applications.

IEEE/CVF International Conference on Computer Vision, 2023.

- DOI: https://doi.org/10.1109/ICCV51070.2023.01598
- Original Repository: https://github.com/Amshaker/SwiftFormer
- Pretrained Weights: https://huggingface.co/timm/swiftformer_s.dist_in1k

### Research Paper 2

RepViT: Revisiting Mobile CNN From ViT Perspective.

IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2024.

- DOI: https://doi.org/10.1109/CVPR52733.2024.01506
- Original Repository: https://github.com/THU-MIG/RepViT
- Pretrained Weights: https://huggingface.co/timm/repvit_m0_9.dist_300e_in1k

### Dataset Reference

Recht et al. (2019). Do ImageNet Classifiers Generalize to ImageNet?

https://proceedings.mlr.press/v97/recht19a.html

### Framework References

- PyTorch: https://pytorch.org/
- FastAPI: https://fastapi.tiangolo.com/
- Three.js: https://threejs.org/
- Hugging Face: https://huggingface.co/
- timm: https://huggingface.co/docs/timm

## 11. Limitations

- Evaluation uses a subset of 300 images instead of the complete dataset.
- Both models use pretrained weights rather than being trained from scratch.
- Predictions may be incorrect for visually similar categories.
- Performance depends on hardware and runtime conditions.
- Live predictions depend on GitHub Codespaces availability.
- The 3D visualization represents a conceptual comparison, not actual internal model activations.

## 12. License and Acknowledgments

Original research authors and pretrained model developers are acknowledged.

The upstream model licenses are included in the weights directory. Third-party frontend library licenses are included in frontend/vendor.

This project is developed for academic research, educational demonstration and comparative analysis.

Do not upload private or sensitive images to the public demonstration.