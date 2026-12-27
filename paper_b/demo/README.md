---
title: O(1) Learned KV Consolidation (Paper B Live Demo)
emoji: ⚡
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: 5.0.0
app_file: app.py
pinned: false
---

# Paper B Interactive Live Demo — Real-Time VRAM / GPU / CPU / SSD Telemetry

Test **Learned Future-Attention Salience for $O(1)$ KV Consolidation** on your own custom passcodes and long contexts while watching live **GPU VRAM, GPU %, CPU RAM, KV Cache MiB, and `0.00 MiB` CPU/SSD spill** telemetry!

## 1-Click Free GPU (Google Colab T4 — `$0`)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/rdcdt1/logidense-fr/blob/main/paper_b/demo/Paper_B_Interactive_Demo.ipynb)

Click the badge above (select `Runtime -> T4 GPU`) and run the two cells to launch the live Gradio dashboard.

## Local Run (Any 8 GB+ NVIDIA GPU)
```bash
pip install -r paper_b/demo/requirements.txt
python paper_b/demo/app.py --share
```

## Hugging Face Spaces
Upload `paper_b/demo/` to a Space with **T4 Small** (`$0.40/hr`, auto-sleeps when idle) or **ZeroGPU** (HF Pro / Community GPU Grant). On free CPU Spaces, the app automatically runs in CPU Preview Mode.
