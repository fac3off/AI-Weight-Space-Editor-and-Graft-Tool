# AI Weight Space Editor + Graft Tool

A desktop GUI for **inspecting, perturbing, and grafting** the weights of
safetensors models — plus an LLM-assisted editing pipeline via `weightspace`.

<img width="1052" height="1052" alt="AppScreenshot" src="https://github.com/user-attachments/assets/5837dd22-a645-464d-9b95-32b29ba814ae" />

> ⚠️ **Experimental.** Weight surgery can improve OR degrade a model
> unpredictably. Always save to a new file and verify with a real probe.

## Features

- 🔍 **Structure analysis** of any safetensors model (via `ai-model-explorer`)
- 🧪 **Random perturbation** — inject controlled noise, preview, save
- 🔬 **Statistical graft** — rescale functional categories (q_norm, k_norm, norm,
  attn_out, mlp_down) from a donor model A into a receiver B
- 🤖 **LLM-assisted editing** — diagnose → localize → correct using
  `weightspace` with Ollama or any OpenAI-compatible endpoint
- 🖥️ Clean CustomTkinter UI, dark theme

## Requirements

- Python 3.10+
- A GPU is **not** required (everything runs on CPU; slow for large models)
- [Ollama](https://ollama.com/) (optional, for LLM editing) OR any
  OpenAI-compatible API endpoint

## Installation

```bash
git clone https://github.com/<tuo-utente>/ai-weight-space-editor.git
cd ai-weight-space-editor
python -m venv venv
source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
