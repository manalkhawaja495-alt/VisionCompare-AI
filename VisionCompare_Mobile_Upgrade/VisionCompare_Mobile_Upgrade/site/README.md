---
title: VisionCompare AI
emoji: 🔬
colorFrom: blue
colorTo: purple
sdk: static
app_file: index.html
pinned: false
---

# VisionCompare AI
Manal Khawaja and Amema Meer

SwiftFormer-S (ICCV 2023) and RepViT-M0.9 (CVPR 2024).
The public demo runs the original trained model checkpoints converted to ONNX,
using ONNX Runtime Web on the visitor's device. The device downloads model files
and the WebAssembly runtime on first use. No separate backend or active Codespace
is required for image comparison. Older devices may be slower or incompatible.
Uploaded images are processed locally in the browser.
Saved ImageNetV2 benchmark measurements were performed on the original Python CPU
pipeline; browser timings and browser preprocessing can differ.
The 3D scene is a conceptual visualization of model predictions.

- GitHub source and original FastAPI backend: https://github.com/manalkhawaja495-alt/VisionCompare-AI
- SwiftFormer checkpoint: https://huggingface.co/manal-mk/visioncompare-swiftformer
- RepViT checkpoint: https://huggingface.co/manal-mk/visioncompare-repvit
- Optional API demo (requires a running Codespace): https://special-yodel-g4v56p6jjx5q29v9x-7860.app.github.dev/docs

The original checkpoint authors and libraries are credited in the source repository
and included license files.
