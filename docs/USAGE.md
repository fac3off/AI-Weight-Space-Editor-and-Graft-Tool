# Usage Guide

A step-by-step walkthrough for the **AI Weight Space Editor + Graft Tool**.

> ⚠️ **Read this first.** Weight surgery is experimental. Any operation in this
> app can improve **or** degrade a model unpredictably. Always save to a new
> file, never overwrite the original, and verify the result with a real probe
> before shipping.

---

## Table of contents

1. [What this app does](#1-what-this-app-does)
2. [Installation](#2-installation)
3. [First launch](#3-first-launch)
4. [Loading a model](#4-loading-a-model)
5. [Inspecting model structure](#5-inspecting-model-structure)
6. [Random perturbation](#6-random-perturbation)
7. [Graft Tool (A → B)](#7-graft-tool-a--b)
8. [LLM-assisted editing](#8-llm-assisted-editing)
9. [File outputs](#9-file-outputs)
10. [Troubleshooting](#10-troubleshooting)

---

## 1. What this app does

The app gives you a GUI for four operations on `.safetensors` models:

| Operation | What it does | LLM needed? |
|---|---|---|
| **Analyze** | Reads the model structure (layers, hyperparameters, tensor breakdown) via `ai-model-explorer` | No |
| **Perturb** | Adds controlled Gaussian noise to selected tensors, saves a new file | No |
| **Graft** | Rescales functional categories (e.g. `q_norm`) from a donor model A into a receiver B | No |
| **Edit** | Runs `weightspace.fix()` — an LLM diagnoses, localizes, and applies a minimal correction | Yes |

Everything runs on CPU. Large models (10B+ parameters) will be **slow** —
analysis and perturbation can take several minutes.

---

## 2. Installation

### Requirements

- Python **3.10 or newer**
- ~2 GB free disk for the virtual environment + dependencies
- A `.safetensors` model file (`.pt` / `.pth` are supported only for LLM editing,
  not for perturb/graft)

### Steps

```bash
# 1. Clone the repository
git clone https://github.com/<your-user>/ai-weight-space-editor.git
cd ai-weight-space-editor

# 2. Create and activate a virtual environment
python -m venv venv
# Windows:
venv\Scripts\activate
# macOS / Linux:
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt