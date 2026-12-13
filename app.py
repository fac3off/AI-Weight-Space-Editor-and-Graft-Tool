import customtkinter as ctk
import tkinter as tk
from tkinter import filedialog, messagebox
import threading
import time
import traceback
import subprocess
import os
import json
import re
from collections import defaultdict

import ollama

try:
    from openai import OpenAI
    OPENAI_SDK_AVAILABLE = True
except ImportError:
    OPENAI_SDK_AVAILABLE = False

# Force UTF-8 for all child processes (fixes 'charmap' codec error on Windows)
os.environ.setdefault("PYTHONIOENCODING", "utf-8")
os.environ.setdefault("PYTHONUTF8", "1")
os.environ.setdefault("OPENAI_API_KEY", "not-needed")
os.environ.setdefault("OPENAI_BASE_URL", "http://127.0.0.1:1919/v1")

try:
    import weightspace as wsp
    import torch
    WEIGHTSPACE_AVAILABLE = True
except Exception as e:
    WEIGHTSPACE_AVAILABLE = False
    print(f"Weightspace not available: {e}")

try:
    from safetensors import safe_open
    from safetensors.torch import save_file as sf_save_file
    SAFETENSORS_AVAILABLE = True
except ImportError:
    SAFETENSORS_AVAILABLE = False
    print("safetensors not available. Run: pip install safetensors")

AI_MODEL_EXPLORER_AVAILABLE = False
try:
    subprocess.run(
        ["ai-model-explorer", "--version"],
        capture_output=True, timeout=5,
        encoding="utf-8", errors="replace",
    )
    AI_MODEL_EXPLORER_AVAILABLE = True
except Exception:
    pass

ctk.set_appearance_mode("Dark")
ctk.set_default_color_theme("blue")


# ============================================================
# FUNCTIONAL CATEGORIES
# ============================================================
CATEGORIES = {
    "q_norm": {
        "patterns": ["q_norm", "qnorm", "query_norm"],
        "exclude": ["k_norm", "knorm", "key_norm"],
        "description": "Query normalization (per-head). Controls how sharply attention focuses on fine detail. "
                       "Safest candidate: proven in the H3×Z-Image graft.",
    },
    "k_norm": {
        "patterns": ["k_norm", "knorm", "key_norm"],
        "exclude": ["q_norm", "qnorm", "query_norm"],
        "description": "Key normalization (per-head). Controls how keys are scaled before attention. "
                       "Excluded by design in the H3×Z-Image graft — use with caution.",
    },
    "norm": {
        "patterns": ["norm", "ln_", "layernorm"],
        "exclude": ["q_norm", "qnorm", "k_norm", "knorm"],
        "description": "Layer normalization weights (excluding q/k norm). Control activation scale. "
                       "Often shape-compatible across architectures.",
    },
    "attn_out": {
        "patterns": ["attn.out", "o_proj", "out_proj", "attention.out"],
        "exclude": [],
        "description": "Attention output projection. 2D matrices — rescaling is more invasive than 1D norm vectors. "
                       "May improve or degrade unpredictably.",
    },
    "mlp_down": {
        "patterns": ["mlp.down", "ffn.w2", "down_proj", "feed_forward.w2"],
        "exclude": [],
        "description": "Feed-forward down-projection. Large 2D matrices — rescaling is highly invasive. "
                       "Can improve or degrade unpredictably.",
    },
}


# ============================================================
# AI-MODEL-EXPLORER ANALYSIS WINDOW
# ============================================================
class ModelExplorerWindow(ctk.CTkToplevel):
    def __init__(self, parent, model_path, label=""):
        super().__init__(parent)
        title_suffix = f" — {label}" if label else ""
        self.title(f"Model Structure{title_suffix} — {os.path.basename(model_path)}")
        self.geometry("1000x750")
        self.minsize(850, 600)
        self.attributes("-topmost", True)
        self.after(100, self.lift)
        self.transient(parent)

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(self, text="Full structure analysis (ai-model-explorer)",
                     font=ctk.CTkFont(size=14, weight="bold")).grid(
            row=0, column=0, padx=10, pady=(10, 5), sticky="w")

        self.textbox = ctk.CTkTextbox(self, state="disabled")
        self.textbox.grid(row=1, column=0, padx=10, pady=10, sticky="nsew")

        self._run_analysis(model_path)

    def _run_analysis(self, model_path):
        def worker():
            lines = []
            try:
                result = subprocess.run(
                    ["ai-model-explorer", "inspect", model_path, "--json", "--tensors"],
                    capture_output=True, text=True,
                    encoding="utf-8", errors="replace", timeout=180,
                )
                if result.returncode == 0:
                    try:
                        data = json.loads(result.stdout)
                    except json.JSONDecodeError:
                        lines = [f"Non-JSON output:\n{result.stdout[:1000]}"]
                    else:
                        if isinstance(data, dict):
                            lines = self._format_full(data)
                        else:
                            lines = [f"Unexpected format (type: {type(data).__name__}):\n{str(data)[:1000]}"]
                else:
                    lines = [f"ERROR (returncode {result.returncode}):\n{result.stderr[:1000]}"]
            except FileNotFoundError:
                lines = ["ai-model-explorer not found. Install with: pip install ai-model-explorer"]
            except subprocess.TimeoutExpired:
                lines = ["Timeout: analysis exceeded 180 seconds."]
            except Exception as e:
                lines = [f"ERROR: {e}\n{traceback.format_exc()}"]
            self.after(0, lambda: self._show(lines))

        threading.Thread(target=worker, daemon=True).start()

    def _format_full(self, data):
        lines = []
        lines.append(f"Family: {data.get('family', '?')}")
        src = data.get("source", {})
        if isinstance(src, dict):
            lines.append(f"Source: {src.get('kind', '?')} — {src.get('path', '?')}")
        lines.append(f"Files read: {data.get('files_read', '?')} · Header: {data.get('header_bytes', '?')} bytes")
        lines.append(f"Tensors: {data.get('tensor_count', '?')}")

        totals = data.get("totals", {})
        if isinstance(totals, dict):
            params = totals.get("params", 0)
            byts = totals.get("bytes", 0)
            if isinstance(params, int):
                lines.append(f"Total parameters: {params:,}")
            if isinstance(byts, int):
                lines.append(f"Weight size: {byts:,} bytes ({byts / 1024**3:.2f} GiB)")

        hp = data.get("hyperparameters", {})
        if isinstance(hp, dict):
            lines.append("")
            lines.append("--- Hyperparameters ---")
            for k in ("d", "layers", "heads", "kv_heads", "head_dim", "ffn",
                      "attn_layers", "ssm_layers", "kv_bytes_per_token_bf16"):
                if k in hp:
                    lines.append(f"  {k}: {hp[k]}")

        breakdown = data.get("breakdown", {})
        if isinstance(breakdown, dict):
            by_kind = breakdown.get("by_kind", {})
            if isinstance(by_kind, dict) and by_kind:
                lines.append("")
                lines.append("--- Breakdown by kind ---")
                for kind, info in by_kind.items():
                    if isinstance(info, dict):
                        lines.append(f"  {kind}: {info.get('params', 0):,} params · {info.get('tensors', 0)} tensors")
            by_stack = breakdown.get("by_stack", {})
            if isinstance(by_stack, dict) and by_stack:
                lines.append("")
                lines.append("--- Breakdown by stack ---")
                for stack, info in by_stack.items():
                    if isinstance(info, dict):
                        lines.append(f"  {stack}: {info.get('params', 0):,} params · {info.get('tensors', 0)} tensors")

        components = data.get("components", [])
        if isinstance(components, list):
            for comp in components:
                if not isinstance(comp, dict):
                    continue
                lines.append("")
                lines.append(f"--- Component: {comp.get('id', '?')} (role: {comp.get('role', '?')}) ---")
                comp_params = comp.get("params", 0)
                if isinstance(comp_params, int):
                    lines.append(f"  layers: {comp.get('layers', '?')} · d: {comp.get('d', '?')} · params: {comp_params:,}")
                pattern = comp.get("pattern")
                if pattern:
                    lines.append(f"  pattern: {pattern}")
                kinds = comp.get("kinds", {})
                if isinstance(kinds, dict) and kinds:
                    lines.append("  kinds:")
                    for k, v in kinds.items():
                        lines.append(f"    {k}: {v:,}" if isinstance(v, int) else f"    {k}: {v}")
                stacks = comp.get("stacks", [])
                if isinstance(stacks, list):
                    lines.append("  stacks:")
                    for stack in stacks:
                        if not isinstance(stack, dict):
                            continue
                        lines.append(f"    [{stack.get('path', '?')}] n={stack.get('n', '?')}")
                        types = stack.get("types", [])
                        if isinstance(types, list):
                            for t in types:
                                if not isinstance(t, dict):
                                    continue
                                lines.append(f"      - {t.get('label', '?')} × {t.get('count', '?')}")
                                regions = t.get("regions", [])
                                if isinstance(regions, list):
                                    for r in regions:
                                        if not isinstance(r, dict):
                                            continue
                                        rk = r.get("key", "?")
                                        rkind = r.get("kind", "?")
                                        rparams = r.get("params", 0)
                                        if isinstance(rparams, int):
                                            lines.append(f"          · {rk} [{rkind}] params={rparams:,}")
                                        ev = r.get("ev", [])
                                        if isinstance(ev, list):
                                            for e in ev:
                                                lines.append(f"            {e}")

        evidence = data.get("evidence", [])
        if isinstance(evidence, list) and evidence:
            lines.append("")
            lines.append("--- Evidence ---")
            for e in evidence:
                lines.append(f"  {e}")

        return lines

    def _show(self, lines):
        self.textbox.configure(state="normal")
        self.textbox.delete("1.0", "end")
        self.textbox.insert("1.0", "\n".join(lines))
        self.textbox.configure(state="disabled")


# ============================================================
# PERTURBATION WINDOW (robust: step-by-step logging, per-tensor error handling)
# ============================================================
class PerturbationWindow(ctk.CTkToplevel):
    def __init__(self, parent, model_path, model_label="B"):
        super().__init__(parent)
        self.title(f"🧪 Random Perturbation — Model {model_label}")
        self.geometry("950x750")
        self.minsize(800, 600)
        self.attributes("-topmost", True)
        self.after(100, self.lift)
        self.transient(parent)

        self.model_path = model_path
        self.model_label = model_label
        self.noise_cache = {}
        self.noise_file_path = None
        self.is_working = False

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)

        # --- Header ---
        ctk.CTkLabel(
            self,
            text=f"Random perturbation for: {os.path.basename(model_path)}",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).grid(row=0, column=0, padx=10, pady=(10, 5), sticky="w")

        # --- Controls ---
        ctrl_frame = ctk.CTkFrame(self)
        ctrl_frame.grid(row=1, column=0, padx=10, pady=5, sticky="ew")
        ctrl_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(ctrl_frame, text="Perturbation strength (std):").grid(
            row=0, column=0, padx=10, pady=5, sticky="w")
        self.strength_var = tk.StringVar(value="0.02")
        self.strength_entry = ctk.CTkEntry(ctrl_frame, textvariable=self.strength_var, width=100)
        self.strength_entry.grid(row=0, column=1, padx=10, pady=5, sticky="w")

        ctk.CTkLabel(ctrl_frame, text="(relative to each tensor's own std; try 0.01–0.05)").grid(
            row=0, column=2, padx=5, pady=5, sticky="w")

        ctk.CTkLabel(ctrl_frame, text="Filter (substring, optional):").grid(
            row=1, column=0, padx=10, pady=5, sticky="w")
        self.filter_var = tk.StringVar(value="")
        self.filter_entry = ctk.CTkEntry(ctrl_frame, textvariable=self.filter_var,
                                          placeholder_text="e.g. diffusion_model (leave empty for all)")
        self.filter_entry.grid(row=1, column=1, columnspan=2, padx=10, pady=5, sticky="ew")

        # --- Buttons ---
        btn_frame = ctk.CTkFrame(self)
        btn_frame.grid(row=2, column=0, padx=10, pady=10, sticky="ew")
        btn_frame.grid_columnconfigure(0, weight=1)
        btn_frame.grid_columnconfigure(1, weight=1)

        self.btn_generate = ctk.CTkButton(
            btn_frame, text="Generate Noise & Preview",
            command=self._generate_noise, fg_color="#1f6aa5"
        )
        self.btn_generate.grid(row=0, column=0, padx=5, pady=5, sticky="ew")

        self.btn_save_noise = ctk.CTkButton(
            btn_frame, text="Save Noise to File",
            command=self._save_noise, state="disabled", fg_color="#2a6a2a"
        )
        self.btn_save_noise.grid(row=0, column=1, padx=5, pady=5, sticky="ew")

        self.btn_load_noise = ctk.CTkButton(
            btn_frame, text="Load Noise from File",
            command=self._load_noise, fg_color="#6a5a2a"
        )
        self.btn_load_noise.grid(row=1, column=0, padx=5, pady=5, sticky="ew")

        self.btn_apply = ctk.CTkButton(
            btn_frame, text="Apply Perturbation & Save Model",
            command=self._apply_perturbation, state="disabled", fg_color="#8a2a5e"
        )
        self.btn_apply.grid(row=1, column=1, padx=5, pady=5, sticky="ew")

        # --- Log / Preview ---
        self.textbox = ctk.CTkTextbox(self, state="disabled")
        self.textbox.grid(row=3, column=0, padx=10, pady=10, sticky="nsew")

        self._log("Ready. Generate noise, preview, then apply.")
        self._log("⚠ Perturbation can improve OR degrade the model unpredictably. Always save to a new file.")

    def _log(self, msg):
        def _append():
            self.textbox.configure(state="normal")
            self.textbox.insert("end", f"[{time.strftime('%H:%M:%S')}] {msg}\n")
            self.textbox.see("end")
            self.textbox.configure(state="disabled")
            try:
                self.textbox.update_idletasks()
            except Exception:
                pass
        if threading.current_thread() is threading.main_thread():
            _append()
        else:
            self.after(0, _append)

    def _get_strength(self):
        try:
            s = float(self.strength_var.get())
            if s <= 0:
                raise ValueError("must be > 0")
            return s
        except ValueError:
            messagebox.showerror("Error", "Strength must be a positive number (e.g. 0.02).")
            return None

    def _set_generate_state(self, busy):
        self.btn_generate.configure(
            state="disabled" if busy else "normal",
            text="Generating..." if busy else "Generate Noise & Preview",
        )
        if busy:
            self.btn_apply.configure(state="disabled")
            self.btn_save_noise.configure(state="disabled")

    def _restore_after_generate_error(self):
        self.btn_generate.configure(state="normal", text="Generate Noise & Preview")

    def _enable_after_generate(self):
        self.btn_generate.configure(state="normal", text="Generate Noise & Preview")
        self.btn_apply.configure(state="normal")
        self.btn_save_noise.configure(state="normal")

    def _generate_noise(self):
        if self.is_working:
            return
        strength = self._get_strength()
        if strength is None:
            return
        filter_str = self.filter_var.get().strip()

        self.is_working = True
        self._set_generate_state(busy=True)
        self._log(f"=== Generating noise (strength={strength}, filter='{filter_str or 'none'}') ===")

        def worker():
            try:
                self._log("Step 1/4: checking safetensors...")
                if not SAFETENSORS_AVAILABLE:
                    self._log("ERROR: safetensors not installed. Run: pip install safetensors")
                    self.after(0, self._finish_generate_error)
                    return

                self._log("Step 2/4: checking model file...")
                self._log(f"  Path: {self.model_path}")
                if not os.path.exists(self.model_path):
                    self._log(f"ERROR: file does not exist: {self.model_path}")
                    self.after(0, self._finish_generate_error)
                    return

                self._log("Step 3/4: reading tensors and generating noise...")
                noise_cache = {}
                count = 0
                skipped = 0
                with safe_open(self.model_path, framework="pt", device="cpu") as f:
                    keys = list(f.keys())
                    total = len(keys)
                    self._log(f"  Total tensors in file: {total}")
                    for idx, key in enumerate(keys):
                        if filter_str and filter_str not in key:
                            skipped += 1
                            continue
                        try:
                            tensor = f.get_tensor(key)
                        except Exception as e:
                            self._log(f"  WARNING: could not read tensor '{key}': {e}")
                            skipped += 1
                            continue
                        if tensor.numel() <= 1:
                            skipped += 1
                            continue
                        try:
                            std = tensor.std()
                        except Exception as e:
                            self._log(f"  WARNING: could not compute std for '{key}': {e}")
                            skipped += 1
                            continue
                        if std <= 0:
                            skipped += 1
                            continue
                        try:
                            noise = torch.randn_like(tensor) * std * strength
                        except Exception as e:
                            self._log(f"  WARNING: could not generate noise for '{key}': {e}")
                            skipped += 1
                            continue
                        noise_cache[key] = noise
                        count += 1
                        if count % 50 == 0:
                            self._log(f"  ...generated {count} noise tensors so far")

                self._log(f"Step 4/4: done. Generated noise for {count} tensors, skipped {skipped} of {total}.")

                if count == 0:
                    self._log("WARNING: no tensors were eligible. Check the filter or the model file.")
                    self.after(0, self._finish_generate_error)
                    return

                self.noise_cache = noise_cache
                self._log(f"Noise cache ready ({len(noise_cache)} tensors).")
                self._log(f"Sample tensors: {list(noise_cache.keys())[:5]}")
                self.after(0, self._finish_generate_success)

            except Exception as e:
                self._log(f"FATAL ERROR: {e}")
                self._log(traceback.format_exc())
                self.after(0, self._finish_generate_error)

        threading.Thread(target=worker, daemon=True).start()

    def _finish_generate_error(self):
        self.is_working = False
        self._restore_after_generate_error()

    def _finish_generate_success(self):
        self.is_working = False
        self._enable_after_generate()

    def _save_noise(self):
        if not self.noise_cache:
            messagebox.showwarning("Warning", "No noise in cache. Generate first.")
            return
        filename = filedialog.asksaveasfilename(
            title="Save noise cache",
            defaultextension=".safetensors",
            filetypes=[("Safetensors", "*.safetensors"), ("All files", "*.*")],
        )
        if not filename:
            return
        self._log(f"Saving noise to: {filename} ...")

        def worker():
            try:
                sf_save_file(self.noise_cache, filename)
                self.noise_file_path = filename
                self._log(f"Noise saved to: {filename}")
            except Exception as e:
                self._log(f"ERROR saving noise: {e}")
                self._log(traceback.format_exc())

        threading.Thread(target=worker, daemon=True).start()

    def _load_noise(self):
        filename = filedialog.askopenfilename(
            title="Load noise cache",
            filetypes=[("Safetensors", "*.safetensors"), ("All files", "*.*")],
        )
        if not filename:
            return
        self._log(f"Loading noise from: {filename} ...")

        def worker():
            try:
                with safe_open(filename, framework="pt", device="cpu") as f:
                    noise_cache = {key: f.get_tensor(key) for key in f.keys()}
                self.noise_cache = noise_cache
                self.noise_file_path = filename
                self._log(f"Noise loaded from: {filename} ({len(noise_cache)} tensors)")
                self.after(0, lambda: self.btn_apply.configure(state="normal"))
                self.after(0, lambda: self.btn_save_noise.configure(state="normal"))
            except Exception as e:
                self._log(f"ERROR loading noise: {e}")
                self._log(traceback.format_exc())

        threading.Thread(target=worker, daemon=True).start()

    def _apply_perturbation(self):
        if not self.noise_cache:
            messagebox.showwarning("Warning", "No noise in cache. Generate or load first.")
            return
        if self.is_working:
            return
        self.is_working = True
        self.btn_apply.configure(state="disabled", text="Applying...")
        self.btn_generate.configure(state="disabled")
        self.btn_save_noise.configure(state="disabled")
        self.btn_load_noise.configure(state="disabled")
        self._log("=== Applying perturbation to model ===")

        def worker():
            try:
                changed = 0
                skipped = 0
                new_tensors = {}
                with safe_open(self.model_path, framework="pt", device="cpu") as f:
                    keys = list(f.keys())
                    self._log(f"  Total tensors in model: {len(keys)}")
                    for idx, key in enumerate(keys):
                        try:
                            tensor = f.get_tensor(key)
                        except Exception as e:
                            self._log(f"  WARNING: could not read '{key}': {e}")
                            skipped += 1
                            continue
                        if key in self.noise_cache and self.noise_cache[key].shape == tensor.shape:
                            try:
                                new_tensors[key] = (tensor + self.noise_cache[key]).contiguous()
                                changed += 1
                            except Exception as e:
                                self._log(f"  WARNING: could not perturb '{key}': {e}")
                                new_tensors[key] = tensor.contiguous()
                                skipped += 1
                        else:
                            new_tensors[key] = tensor.contiguous()
                        if changed and changed % 100 == 0:
                            self._log(f"  ...perturbed {changed} tensors so far")

                if changed == 0:
                    self._log("WARNING: no tensor matched the noise cache. Check filter or shapes.")
                    self.after(0, self._finish_apply_error)
                    return

                base, ext = os.path.splitext(self.model_path)
                output_path = f"{base}_perturbed{ext}"
                self._log(f"Saving perturbed model to: {output_path} ...")
                sf_save_file(new_tensors, output_path)
                self._log(
                    f"✅ Perturbation applied to {changed} tensors (skipped {skipped}).\n"
                    f"Saved to: {output_path}\n"
                    f"The original was not touched.\n"
                    f"⚠ Verify with a real probe before using it."
                )
                self.after(0, self._finish_apply_success)

            except Exception as e:
                self._log(f"FATAL ERROR during apply: {e}")
                self._log(traceback.format_exc())
                self.after(0, self._finish_apply_error)

        threading.Thread(target=worker, daemon=True).start()

    def _finish_apply_success(self):
        self.is_working = False
        self.btn_apply.configure(state="normal", text="Apply Perturbation & Save Model")
        self.btn_generate.configure(state="normal")
        self.btn_save_noise.configure(state="normal")
        self.btn_load_noise.configure(state="normal")

    def _finish_apply_error(self):
        self.is_working = False
        self.btn_apply.configure(state="normal", text="Apply Perturbation & Save Model")
        self.btn_generate.configure(state="normal")
        self.btn_save_noise.configure(state="normal")
        self.btn_load_noise.configure(state="normal")


# ============================================================
# GRAFT WINDOW (purely statistical, no LLM, multi-category)
# ============================================================
class GraftWindow(ctk.CTkToplevel):
    def __init__(self, parent, model_a_path, model_b_path):
        super().__init__(parent)
        self.title("🔬 Graft Tool — Statistical graft (no LLM)")
        self.geometry("1150x920")
        self.minsize(1000, 800)
        self.attributes("-topmost", True)
        self.after(100, self.lift)
        self.transient(parent)

        self.model_a_path = model_a_path
        self.model_b_path = model_b_path
        self.candidates = []
        self.category_var = tk.StringVar(value="q_norm")

        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(3, weight=1)

        ctk.CTkLabel(
            self,
            text="Graft by functional category — no LLM involved",
            font=ctk.CTkFont(size=14, weight="bold"),
        ).grid(row=0, column=0, padx=10, pady=(10, 5), sticky="w")

        cat_frame = ctk.CTkFrame(self)
        cat_frame.grid(row=1, column=0, padx=10, pady=5, sticky="ew")
        cat_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(cat_frame, text="Functional category:").grid(
            row=0, column=0, padx=10, pady=5, sticky="w")
        cat_combo = ctk.CTkComboBox(
            cat_frame,
            variable=self.category_var,
            values=list(CATEGORIES.keys()),
            state="readonly",
            command=lambda _: self._analyze(),
        )
        cat_combo.grid(row=0, column=1, padx=10, pady=5, sticky="ew")

        self.cat_desc_label = ctk.CTkLabel(
            cat_frame, text="", text_color="gray", wraplength=900, justify="left"
        )
        self.cat_desc_label.grid(row=1, column=0, columnspan=2, padx=10, pady=(0, 5), sticky="w")
        self._update_category_description()

        warning_frame = ctk.CTkFrame(self, fg_color="#3a2a00")
        warning_frame.grid(row=2, column=0, padx=10, pady=5, sticky="ew")
        ctk.CTkLabel(
            warning_frame,
            text="⚠ Experimental operation: rescaling can improve OR degrade the model unpredictably. "
                 "Always save to a new file and verify the result with a real probe.",
            text_color="#ffcc66",
            wraplength=1050,
            justify="left",
        ).pack(padx=10, pady=8, anchor="w")

        self.textbox = ctk.CTkTextbox(self, state="disabled")
        self.textbox.grid(row=3, column=0, padx=10, pady=10, sticky="nsew")

        btn_frame = ctk.CTkFrame(self)
        btn_frame.grid(row=4, column=0, padx=10, pady=10, sticky="ew")
        btn_frame.grid_columnconfigure(0, weight=1)

        self.btn_apply = ctk.CTkButton(
            btn_frame, text="Apply Graft to Model B (save new file)",
            command=self._apply_graft, state="disabled", fg_color="purple",
        )
        self.btn_apply.grid(row=0, column=0, padx=5, pady=5, sticky="ew")

        self.btn_apply_all = ctk.CTkButton(
            btn_frame, text="Apply ALL Grafts (all categories with candidates)",
            command=self._apply_all_grafts, state="disabled",
            fg_color="#8a2a5e", hover_color="#6a1f47",
        )
        self.btn_apply_all.grid(row=1, column=0, padx=5, pady=5, sticky="ew")

        self._analyze()

    def _update_category_description(self):
        cat = self.category_var.get()
        desc = CATEGORIES.get(cat, {}).get("description", "")
        self.cat_desc_label.configure(text=desc)

    def _extract_by_layer(self, keys, category):
        patterns = CATEGORIES[category]["patterns"]
        excludes = CATEGORIES[category]["exclude"]
        result = defaultdict(list)
        for key in keys:
            key_lower = key.lower()
            if not any(p in key_lower for p in patterns):
                continue
            if any(e in key_lower for e in excludes):
                continue
            match = re.search(r'[\.\[](\d+)[\.\]]', key)
            layer_idx = int(match.group(1)) if match else 0
            result[layer_idx].append(key)
        return result

    def _compute_candidates_for_category(self, fa, fb, category):
        cat_a = self._extract_by_layer(fa.keys(), category)
        cat_b = self._extract_by_layer(fb.keys(), category)
        if not cat_a or not cat_b:
            return []
        all_layers = sorted(set(cat_a.keys()) | set(cat_b.keys()))
        max_layer = max(all_layers)
        late_threshold = int(max_layer * 0.6)
        candidates = []
        for layer_idx in all_layers:
            if layer_idx < late_threshold:
                continue
            keys_a = cat_a.get(layer_idx, [])
            keys_b = cat_b.get(layer_idx, [])
            if not keys_a or not keys_b:
                continue
            key_a = keys_a[0]
            key_b = keys_b[0]
            ta = fa.get_tensor(key_a)
            tb = fb.get_tensor(key_b)
            std_a = float(ta.std()) if ta.numel() > 1 else 0.0
            std_b = float(tb.std()) if tb.numel() > 1 else 0.0
            scale = (std_a / std_b) if std_b > 0 else 1.0
            candidates.append({
                "layer": layer_idx, "key_a": key_a, "key_b": key_b,
                "shape_a": list(ta.shape), "shape_b": list(tb.shape),
                "std_a": std_a, "std_b": std_b, "scale": scale, "category": category,
            })
        return candidates

    def _compute_all_candidates(self, fa, fb):
        all_candidates = {}
        seen_keys_b = set()
        for category in CATEGORIES.keys():
            category_candidates = self._compute_candidates_for_category(fa, fb, category)
            deduped = []
            for c in category_candidates:
                if c["key_b"] in seen_keys_b:
                    continue
                deduped.append(c)
                seen_keys_b.add(c["key_b"])
            if deduped:
                all_candidates[category] = deduped
        return all_candidates

    def _analyze(self):
        self._update_category_description()
        category = self.category_var.get()

        def worker():
            lines = []
            if not SAFETENSORS_AVAILABLE:
                lines = ["safetensors not installed. Run: pip install safetensors"]
                self.after(0, lambda: self._show(lines))
                return
            try:
                with safe_open(self.model_a_path, framework="pt", device="cpu") as fa, \
                     safe_open(self.model_b_path, framework="pt", device="cpu") as fb:
                    cat_a = self._extract_by_layer(fa.keys(), category)
                    cat_b = self._extract_by_layer(fb.keys(), category)
                    lines.append(f"Category: {category}")
                    lines.append(f"Model A (donor): {os.path.basename(self.model_a_path)}")
                    lines.append(f"Model B (receiver): {os.path.basename(self.model_b_path)}")
                    lines.append(f"'{category}' tensors in A: {sum(len(v) for v in cat_a.values())} "
                                 f"(layers: {sorted(cat_a.keys())})")
                    lines.append(f"'{category}' tensors in B: {sum(len(v) for v in cat_b.values())} "
                                 f"(layers: {sorted(cat_b.keys())})")
                    lines.append("")
                    if not cat_a and not cat_b:
                        lines.append(f"No '{category}' tensors found in either model.")
                        lines.append(f"Patterns: {CATEGORIES[category]['patterns']}")
                        lines.append(f"Excluded: {CATEGORIES[category]['exclude']}")
                        self.after(0, lambda: self._show(lines))
                        self.after(0, lambda: self.btn_apply.configure(
                            state="normal", text="Apply Graft (no candidates)"))
                        self.after(0, lambda: self.btn_apply_all.configure(
                            state="normal", text="Apply ALL Grafts (all categories with candidates)"))
                        return
                    candidates = self._compute_candidates_for_category(fa, fb, category)
                    self.candidates = candidates
                    all_layers = sorted(set(cat_a.keys()) | set(cat_b.keys()))
                    if all_layers:
                        max_layer = max(all_layers)
                        late_threshold = int(max_layer * 0.6)
                        lines.append(f"Total layers: 0–{max_layer}. Late-block threshold: layer ≥ {late_threshold}.")
                    lines.append("(Early blocks are excluded to avoid artifacts — source: H3×Z-Image README.)")
                    lines.append("")
                    lines.append(f"Graft candidates (late blocks): {len(candidates)}")
                    lines.append("")
                    lines.append(f"Strategy: rescale B's '{category}' to align their std with A's.")
                    lines.append("Scale factor = std_A / std_B. Model A is never touched.")
                    lines.append("")
                    for c in candidates:
                        lines.append(f"  Layer {c['layer']}: {c['key_b']}")
                        lines.append(
                            f"    A: std={c['std_a']:.6f} shape={c['shape_a']}  "
                            f"B: std={c['std_b']:.6f} shape={c['shape_b']}  scale={c['scale']:.4f}"
                        )
                    if not candidates:
                        lines.append("No candidates in late blocks.")
                self.after(0, lambda: self._show(lines))
                self.after(0, lambda: self.btn_apply.configure(
                    state="normal", text=f"Apply Graft ({len(self.candidates)} candidates)"))
                self.after(0, lambda: self.btn_apply_all.configure(
                    state="normal", text="Apply ALL Grafts (all categories with candidates)"))
            except Exception as e:
                lines = [f"ERROR: {e}", traceback.format_exc()]
                self.after(0, lambda: self._show(lines))
                self.after(0, lambda: self.btn_apply.configure(
                    state="normal", text="Apply Graft (analysis error)"))
                self.after(0, lambda: self.btn_apply_all.configure(
                    state="normal", text="Apply ALL Grafts (analysis error)"))

        threading.Thread(target=worker, daemon=True).start()

    def _show(self, lines):
        self.textbox.configure(state="normal")
        self.textbox.delete("1.0", "end")
        self.textbox.insert("1.0", "\n".join(lines))
        self.textbox.configure(state="disabled")

    def _apply_graft(self):
        category = self.category_var.get()
        self.btn_apply.configure(state="disabled", text="Grafting in progress...")
        self.btn_apply_all.configure(state="disabled")
        self._log_graft(f"Starting graft of category '{category}' (statistical, no LLM)...")

        def worker():
            try:
                if not self.candidates:
                    self.after(0, lambda: self._log_graft(
                        f"No candidates to graft for category '{category}'."))
                    self.after(0, lambda: self._restore_buttons())
                    return
                scale_map = {c["key_b"]: c["scale"] for c in self.candidates}
                changed = 0
                new_tensors = {}
                with safe_open(self.model_b_path, framework="pt", device="cpu") as fb:
                    for key in fb.keys():
                        tb = fb.get_tensor(key)
                        if key in scale_map:
                            new_tensors[key] = (tb * scale_map[key]).contiguous()
                            changed += 1
                        else:
                            new_tensors[key] = tb.contiguous()
                if changed == 0:
                    self.after(0, lambda: self._log_graft(
                        "WARNING: no key of B matched the candidates."))
                    self.after(0, lambda: self._restore_buttons())
                    return
                base, ext = os.path.splitext(self.model_b_path)
                output_path = f"{base}_grafted_{category}{ext}"
                sf_save_file(new_tensors, output_path)
                msg = (
                    f"✅ Graft completed. '{category}' tensors rescaled: {changed}.\n"
                    f"Saved to: {output_path}\n"
                    f"The original was not touched.\n"
                    f"⚠ WARNING: the result can be better OR worse. Verify with a real probe."
                )
                self.after(0, lambda: self._log_graft(msg))
                self.after(0, lambda: self._restore_buttons())
            except Exception as e:
                err = f"ERROR: {e}\n{traceback.format_exc()}"
                self.after(0, lambda: self._log_graft(err))
                self.after(0, lambda: self._restore_buttons())

        threading.Thread(target=worker, daemon=True).start()

    def _apply_all_grafts(self):
        self.btn_apply_all.configure(state="disabled", text="Applying ALL grafts...")
        self.btn_apply.configure(state="disabled")
        self._log_graft("=== APPLYING ALL GRAFTS (multi-category) ===")
        self._log_graft("⚠ WARNING: combining categories can improve OR degrade unpredictably.")

        def worker():
            try:
                if not SAFETENSORS_AVAILABLE:
                    self.after(0, lambda: self._log_graft("safetensors not installed."))
                    self.after(0, lambda: self._restore_buttons())
                    return
                with safe_open(self.model_a_path, framework="pt", device="cpu") as fa, \
                     safe_open(self.model_b_path, framework="pt", device="cpu") as fb:
                    all_candidates = self._compute_all_candidates(fa, fb)
                    if not all_candidates:
                        self.after(0, lambda: self._log_graft(
                            "No candidates found in any category."))
                        self.after(0, lambda: self._restore_buttons())
                        return
                    scale_map = {}
                    category_counts = {}
                    for category, cands in all_candidates.items():
                        category_counts[category] = 0
                        for c in cands:
                            if c["key_b"] in scale_map:
                                continue
                            scale_map[c["key_b"]] = c["scale"]
                            category_counts[category] += 1
                    self.after(0, lambda: self._log_graft(
                        f"Categories with candidates: {list(all_candidates.keys())}"))
                    for cat, count in category_counts.items():
                        self.after(0, lambda c=cat, n=count: self._log_graft(
                            f"  {c}: {n} tensors will be rescaled"))
                    changed = 0
                    changed_by_category = {cat: 0 for cat in all_candidates.keys()}
                    key_to_category = {}
                    for cat, cands in all_candidates.items():
                        for c in cands:
                            key_to_category[c["key_b"]] = cat
                    new_tensors = {}
                    for key in fb.keys():
                        tb = fb.get_tensor(key)
                        if key in scale_map:
                            new_tensors[key] = (tb * scale_map[key]).contiguous()
                            changed += 1
                            cat = key_to_category.get(key)
                            if cat:
                                changed_by_category[cat] += 1
                        else:
                            new_tensors[key] = tb.contiguous()
                    if changed == 0:
                        self.after(0, lambda: self._log_graft(
                            "WARNING: no keys matched."))
                        self.after(0, lambda: self._restore_buttons())
                        return
                    base, ext = os.path.splitext(self.model_b_path)
                    output_path = f"{base}_grafted_all{ext}"
                    sf_save_file(new_tensors, output_path)
                    summary = "\n".join(
                        f"  {cat}: {changed_by_category[cat]} tensors" for cat in changed_by_category)
                    msg = (
                        f"✅ ALL grafts completed. Total tensors rescaled: {changed}.\n"
                        f"Breakdown by category:\n{summary}\n"
                        f"Saved to: {output_path}\n"
                        f"⚠ WARNING: combining categories can improve OR degrade unpredictably."
                    )
                    self.after(0, lambda: self._log_graft(msg))
                    self.after(0, lambda: self._restore_buttons())
            except Exception as e:
                err = f"ERROR during ALL grafts: {e}\n{traceback.format_exc()}"
                self.after(0, lambda: self._log_graft(err))
                self.after(0, lambda: self._restore_buttons())

        threading.Thread(target=worker, daemon=True).start()

    def _restore_buttons(self):
        self.btn_apply.configure(state="normal", text="Apply Graft to Model B (save new file)")
        self.btn_apply_all.configure(
            state="normal", text="Apply ALL Grafts (all categories with candidates)")

    def _log_graft(self, msg):
        self.textbox.configure(state="normal")
        self.textbox.insert("end", f"\n[{time.strftime('%H:%M:%S')}] {msg}\n")
        self.textbox.see("end")
        self.textbox.configure(state="disabled")
        try:
            self.textbox.update_idletasks()
        except Exception:
            pass


# ============================================================
# MAIN APPLICATION
# ============================================================
class WeightEditorApp(ctk.CTk):
    def __init__(self):
        super().__init__()
        self.title("AI Weight Space Editor + Graft Tool")
        self.geometry("1050x1020")
        self.minsize(950, 900)

        self.model_path = tk.StringVar(value="")
        self.model_path_b = tk.StringVar(value="")
        self.selected_model = tk.StringVar(value="")
        self.provider_var = tk.StringVar(value="ollama")
        self.freetoken_url = tk.StringVar(value="http://127.0.0.1:1919/v1")
        self.is_processing = False
        self.explorer_window = None
        self.explorer_window_b = None
        self.graft_window = None
        self.perturb_window_a = None
        self.perturb_window_b = None

        self._setup_ui()
        self.after(100, self._refresh_models)

    def _setup_ui(self):
        self.grid_columnconfigure(0, weight=1)
        self.grid_rowconfigure(6, weight=1)

        header_frame = ctk.CTkFrame(self)
        header_frame.grid(row=0, column=0, padx=20, pady=(15, 5), sticky="ew")
        ctk.CTkLabel(header_frame, text="Weight Space Editor + Graft Tool",
                     font=ctk.CTkFont(size=16, weight="bold")).pack(pady=8)

        # --- Model A ---
        frame_a = ctk.CTkFrame(self)
        frame_a.grid(row=1, column=0, padx=20, pady=5, sticky="nsew")
        frame_a.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(frame_a, text="Model 1 (A):", font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=0, padx=10, pady=5, sticky="w")
        ctk.CTkEntry(frame_a, textvariable=self.model_path,
                     placeholder_text="Select model 1 file...").grid(
            row=0, column=1, padx=10, pady=5, sticky="ew")
        btn_a = ctk.CTkFrame(frame_a, fg_color="transparent")
        btn_a.grid(row=0, column=2, padx=5, pady=5)
        ctk.CTkButton(btn_a, text="Browse", command=self._browse_model, width=80).pack(side="left", padx=2)
        self.btn_analyze = ctk.CTkButton(
            btn_a, text="Analyze", command=lambda: self._open_explorer(is_b=False),
            state="disabled", width=80)
        self.btn_analyze.pack(side="left", padx=2)
        self.btn_perturb_a = ctk.CTkButton(
            btn_a, text="Perturb", command=lambda: self._open_perturbation(is_b=False),
            state="disabled", width=80, fg_color="#6a5a2a")
        self.btn_perturb_a.pack(side="left", padx=2)

        # --- Model B ---
        frame_b = ctk.CTkFrame(self)
        frame_b.grid(row=2, column=0, padx=20, pady=5, sticky="nsew")
        frame_b.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(frame_b, text="Model 2 (B):", font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=0, padx=10, pady=5, sticky="w")
        ctk.CTkEntry(frame_b, textvariable=self.model_path_b,
                     placeholder_text="Select model 2 file...").grid(
            row=0, column=1, padx=10, pady=5, sticky="ew")
        btn_b = ctk.CTkFrame(frame_b, fg_color="transparent")
        btn_b.grid(row=0, column=2, padx=5, pady=5)
        ctk.CTkButton(btn_b, text="Browse", command=self._browse_model_b, width=80).pack(side="left", padx=2)
        self.btn_analyze_b = ctk.CTkButton(
            btn_b, text="Analyze", command=lambda: self._open_explorer(is_b=True),
            state="disabled", width=80)
        self.btn_analyze_b.pack(side="left", padx=2)
        self.btn_perturb_b = ctk.CTkButton(
            btn_b, text="Perturb", command=lambda: self._open_perturbation(is_b=True),
            state="disabled", width=80, fg_color="#6a5a2a")
        self.btn_perturb_b.pack(side="left", padx=2)

        # --- Single shared LLM selector ---
        llm_frame = ctk.CTkFrame(self)
        llm_frame.grid(row=3, column=0, padx=20, pady=5, sticky="ew")
        llm_frame.grid_columnconfigure(1, weight=1)

        ctk.CTkLabel(llm_frame, text="LLM Backend (shared by A and B):",
                     font=ctk.CTkFont(weight="bold")).grid(
            row=0, column=0, padx=10, pady=5, sticky="w")
        self.provider_combo = ctk.CTkComboBox(llm_frame, variable=self.provider_var,
                                              values=["ollama", "freetoken"], state="readonly",
                                              command=self._on_provider_change)
        self.provider_combo.grid(row=0, column=1, padx=10, pady=5, sticky="ew")

        self.ft_url_label = ctk.CTkLabel(llm_frame, text="FreeToken URL:")
        self.ft_url_entry = ctk.CTkEntry(llm_frame, textvariable=self.freetoken_url)
        self.ft_url_label.grid(row=1, column=0, padx=10, pady=5, sticky="w")
        self.ft_url_entry.grid(row=1, column=1, padx=10, pady=5, sticky="ew")
        self.ft_url_label.grid_remove()
        self.ft_url_entry.grid_remove()

        ctk.CTkLabel(llm_frame, text="LLM Model:").grid(
            row=2, column=0, padx=10, pady=5, sticky="w")
        self.model_combo = ctk.CTkComboBox(llm_frame, variable=self.selected_model,
                                           values=["(loading...)"], state="readonly")
        self.model_combo.grid(row=2, column=1, padx=10, pady=5, sticky="ew")
        ctk.CTkButton(llm_frame, text="Refresh list", command=self._refresh_models, width=120).grid(
            row=2, column=2, padx=5, pady=5)

        # --- Instructions ---
        instruct_frame = ctk.CTkFrame(self)
        instruct_frame.grid(row=4, column=0, padx=20, pady=5, sticky="nsew")
        instruct_frame.grid_columnconfigure(0, weight=1)
        instruct_frame.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(instruct_frame, text="Editing Instructions (diagnose → localize → correct):").grid(
            row=0, column=0, padx=10, pady=(5, 0), sticky="w")
        self.instruction_textbox = ctk.CTkTextbox(instruct_frame, height=70)
        self.instruction_textbox.grid(row=1, column=0, padx=10, pady=5, sticky="nsew")
        self.instruction_textbox.insert(
            "0.0",
            "First analyze the weights of this model. Do not modify anything yet.\n"
            "First diagnose: identify which anomalous behaviors the model exhibits.\n"
            "Then localize: find in the tensors which layers or directions cause the problem. Explain your reasoning.\n"
            "Only at the end, if you have sufficient confidence, apply a minimal correction and verify it via the probe."
        )

        # --- Action buttons ---
        action_frame = ctk.CTkFrame(self)
        action_frame.grid(row=5, column=0, padx=20, pady=5, sticky="ew")
        action_frame.grid_columnconfigure(3, weight=1)

        self.btn_start_a = ctk.CTkButton(action_frame, text="Start Editing Model 1",
                                         command=self._start_editing_a, fg_color="green",
                                         hover_color="darkgreen")
        self.btn_start_a.grid(row=0, column=0, padx=5, pady=5)

        self.btn_start_b = ctk.CTkButton(action_frame, text="Start Editing Model 2",
                                         command=self._start_editing_b, fg_color="#1f6aa5",
                                         hover_color="#144d7a")
        self.btn_start_b.grid(row=0, column=1, padx=5, pady=5)

        self.btn_graft = ctk.CTkButton(action_frame, text="🔬 Graft Tool",
                                       command=self._open_graft_window, fg_color="purple",
                                       hover_color="#5e2a8a")
        self.btn_graft.grid(row=0, column=2, padx=5, pady=5)

        self.status_label = ctk.CTkLabel(action_frame, text="Ready.", text_color="gray")
        self.status_label.grid(row=0, column=3, padx=10, pady=5, sticky="w")

        self.progress_bar = ctk.CTkProgressBar(action_frame, mode="indeterminate", width=400)
        self.progress_bar.grid(row=1, column=0, columnspan=4, padx=5, pady=(0, 5), sticky="ew")
        self.progress_bar.grid_remove()

        # --- Log ---
        log_frame = ctk.CTkFrame(self)
        log_frame.grid(row=6, column=0, padx=20, pady=(5, 15), sticky="nsew")
        log_frame.grid_columnconfigure(0, weight=1)
        log_frame.grid_rowconfigure(1, weight=1)

        ctk.CTkLabel(log_frame, text="Output Log:").grid(row=0, column=0, padx=10, pady=(5, 0), sticky="w")
        self.log_textbox = ctk.CTkTextbox(log_frame, state="disabled")
        self.log_textbox.grid(row=1, column=0, padx=10, pady=5, sticky="nsew")

    # ---------------------------------------------------------- Utility
    def _log(self, message):
        def _append():
            self.log_textbox.configure(state="normal")
            self.log_textbox.insert("end", f"[{time.strftime('%H:%M:%S')}] {message}\n")
            self.log_textbox.see("end")
            self.log_textbox.configure(state="disabled")
        if threading.current_thread() is threading.main_thread():
            _append()
        else:
            self.after(0, _append)

    def _set_status(self, text, color):
        def _apply():
            self.status_label.configure(text=text, text_color=color)
        if threading.current_thread() is threading.main_thread():
            _apply()
        else:
            self.after(0, _apply)

    # --------------------------------------------- File selection
    def _browse_model(self):
        filename = filedialog.askopenfilename(
            title="Select Model 1 file",
            filetypes=[("Model files", "*.safetensors *.pt *.pth"), ("All files", "*.*")],
        )
        if filename:
            self.model_path.set(filename)
            self._log(f"Model 1 selected: {filename}")
            self.btn_analyze.configure(state="normal")
            self.btn_perturb_a.configure(state="normal")   # <-- FIX: abilita Perturb per Model A
            if AI_MODEL_EXPLORER_AVAILABLE:
                self._open_explorer(is_b=False)

    def _browse_model_b(self):
        filename = filedialog.askopenfilename(
            title="Select Model 2 file",
            filetypes=[("Model files", "*.safetensors *.pt *.pth"), ("All files", "*.*")],
        )
        if filename:
            self.model_path_b.set(filename)
            self._log(f"Model 2 selected: {filename}")
            self.btn_analyze_b.configure(state="normal")
            self.btn_perturb_b.configure(state="normal")
            if AI_MODEL_EXPLORER_AVAILABLE:
                self._open_explorer(is_b=True)

    # --------------------------------------------- Perturbation
    def _open_perturbation(self, is_b=False):
        model_path = (self.model_path_b if is_b else self.model_path).get().strip()
        label = "B" if is_b else "A"
        if not model_path:
            messagebox.showwarning("Warning", f"No file loaded for Model {label}.")
            return
        if not model_path.endswith(".safetensors"):
            messagebox.showerror("Error", "Perturbation requires a .safetensors file.")
            return
        win_attr = "perturb_window_b" if is_b else "perturb_window_a"
        existing = getattr(self, win_attr)
        if existing is not None and existing.winfo_exists():
            existing.focus()
            return
        new_win = PerturbationWindow(self, model_path, model_label=label)
        setattr(self, win_attr, new_win)
        self._log(f"Perturbation window opened for Model {label}.")

    # --------------------------------------------- Structure analysis
    def _open_explorer(self, is_b=False):
        model_path = (self.model_path_b if is_b else self.model_path).get().strip()
        label = "Model 2 (B)" if is_b else "Model 1 (A)"
        if not model_path:
            messagebox.showwarning("Warning", f"No file loaded for {label}.")
            return
        if not AI_MODEL_EXPLORER_AVAILABLE:
            messagebox.showerror("Error", "ai-model-explorer not installed.")
            return
        win_attr = "explorer_window_b" if is_b else "explorer_window"
        existing = getattr(self, win_attr)
        if existing is not None and existing.winfo_exists():
            existing.focus()
            return
        new_win = ModelExplorerWindow(self, model_path, label=label)
        setattr(self, win_attr, new_win)
        self._log(f"Structure analysis window ({label}) opened.")

    # --------------------------------------------- Provider and models
    def _on_provider_change(self, choice):
        if choice == "freetoken":
            self.ft_url_label.grid()
            self.ft_url_entry.grid()
        else:
            self.ft_url_label.grid_remove()
            self.ft_url_entry.grid_remove()
        self._refresh_models()

    def _refresh_models(self):
        provider = self.provider_var.get()
        self._log(f"Loading LLM models from {provider}...")
        self.model_combo.configure(values=["(loading...)"])
        self.selected_model.set("(loading...)")
        threading.Thread(target=self._load_models, args=(provider,), daemon=True).start()

    def _load_models(self, provider):
        names, error = [], None
        url = self.freetoken_url.get().strip()
        if provider == "ollama":
            try:
                response = ollama.list()
                models_list = getattr(response, "models", None) or (
                    response.get("models", []) if isinstance(response, dict) else [])
                for m in models_list:
                    name = None
                    if hasattr(m, "model"):
                        name = m.model
                    elif isinstance(m, dict):
                        name = m.get("name") or m.get("model")
                    if name:
                        names.append(name)
                names.sort()
            except Exception as e:
                error = f"Could not reach Ollama: {e}"
        else:
            if not OPENAI_SDK_AVAILABLE:
                error = "'openai' library not installed."
            else:
                try:
                    client = OpenAI(base_url=url, api_key="not-needed")
                    models = client.models.list()
                    names = sorted([m.id for m in models.data])
                except Exception as e:
                    error = f"Could not reach FreeToken: {e}"

        def _update():
            if error:
                self._log(f"ERROR: {error}")
                self._set_status("LLM model loading failed.", "red")
                self.model_combo.configure(values=["(no model available)"])
                self.selected_model.set("(no model available)")
                return
            if names:
                self._log(f"Found {len(names)} LLM models: {', '.join(names)}")
                self._set_status(f"{provider} OK — {len(names)} models.", "green")
                self.model_combo.configure(values=names)
                current = self.selected_model.get()
                self.selected_model.set(current if current in names else names[0])
            else:
                self._log(f"No model found on {provider}.")
                self._set_status(f"{provider} OK — no models.", "orange")
                self.model_combo.configure(values=["(no model available)"])
                self.selected_model.set("(no model available)")
        self.after(0, _update)

    # --------------------------------------------- Editing (shared LLM)
    def _start_editing_a(self):
        self._start_editing(is_b=False)

    def _start_editing_b(self):
        self._start_editing(is_b=True)

    def _start_editing(self, is_b):
        if self.is_processing:
            messagebox.showwarning("In progress", "A process is already running.")
            return

        model_file = (self.model_path_b if is_b else self.model_path).get().strip()
        instruction = self.instruction_textbox.get("0.0", "end").strip()
        provider = self.provider_var.get()
        selected_model = self.selected_model.get().strip()
        label = "2 (B)" if is_b else "1 (A)"

        if not model_file:
            messagebox.showerror("Error", f"Select a file for Model {label}.")
            return
        if not instruction:
            messagebox.showerror("Error", "Enter an instruction.")
            return
        if not selected_model or selected_model.startswith("("):
            messagebox.showerror("Error", f"No valid LLM model selected for {provider}.")
            return
        if not WEIGHTSPACE_AVAILABLE:
            messagebox.showerror("Error", "weightspace not available. Check the console.")
            return

        self.is_processing = True
        self.btn_start_a.configure(state="disabled")
        self.btn_start_b.configure(state="disabled")
        self.btn_start_a.configure(text="Running..." if not is_b else "Start Editing Model 1")
        self.btn_start_b.configure(text="Running..." if is_b else "Start Editing Model 2")
        self._set_status(f"REAL editing of Model {label} in progress...", "yellow")

        self.progress_bar.grid()
        self.progress_bar.start()
        self._log(f"--- STARTING REAL EDITING OF MODEL {label} (shared LLM: {selected_model}) ---")
        self._log("weightspace does not expose real-time progress; indeterminate bar.")

        threading.Thread(
            target=self._run_real_edit,
            args=(model_file, instruction, provider, selected_model, is_b),
            daemon=True,
        ).start()

    def _run_real_edit(self, model_path, instruction, provider, model_name, is_b):
        label = "2 (B)" if is_b else "1 (A)"
        try:
            self._log(f"[{label}] Loading model from: {model_path}")
            model_to_edit = model_path
            if model_path.endswith((".pt", ".pth")):
                model_to_edit = torch.load(model_path, map_location="cpu")

            if provider == "ollama":
                os.environ["OPENAI_BASE_URL"] = "http://localhost:11434/v1"
                os.environ["OPENAI_API_KEY"] = "ollama"
            else:
                os.environ["OPENAI_BASE_URL"] = self.freetoken_url.get().strip()
                os.environ["OPENAI_API_KEY"] = "not-needed"
            llm_spec = f"openai:{model_name}"

            self._log(f"[{label}] LLM backend: {llm_spec}")
            self._log(f"[{label}] --- CALLING weightspace.fix() ---")

            @wsp.probe
            def simple_check():
                return {"note": "placeholder probe - replace with a real probe for your model"}

            res = wsp.fix(
                model_to_edit, instruction, llm=llm_spec,
                probes=[simple_check], forward_budget=5, thinking="high",
            )

            self._log(f"[{label}] --- EDITING COMPLETED ---")
            self._log(f"[{label}] Result: {res}")
            try:
                out_dir = f"runs/edit_result_{'B' if is_b else 'A'}"
                res.save(out_dir)
                self._log(f"[{label}] Transcript saved to {out_dir}/")
                self._show_transcript_steps(os.path.join(out_dir, "transcript.jsonl"), label)
            except Exception as save_err:
                self._log(f"[{label}] Save failed: {save_err}")

            self.after(0, self._on_edit_complete, True, str(res), is_b)
        except Exception as e:
            self._log(f"[{label}] ERROR: {e}")
            self._log(traceback.format_exc())
            self.after(0, self._on_edit_complete, False, str(e), is_b)

    def _show_transcript_steps(self, transcript_path, label):
        try:
            if not os.path.exists(transcript_path):
                return
            with open(transcript_path, "r", encoding="utf-8") as f:
                for line in f:
                    try:
                        entry = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    entry_type = entry.get("type") or entry.get("role") or "?"
                    content = entry.get("content") or entry.get("text") or ""
                    if isinstance(content, str) and content.strip():
                        self._log(f"[{label}][{entry_type}] {content.strip()[:250]}")
        except Exception:
            pass

    def _on_edit_complete(self, success, message, is_b):
        self.is_processing = False
        self.btn_start_a.configure(state="normal", text="Start Editing Model 1")
        self.btn_start_b.configure(state="normal", text="Start Editing Model 2")
        self.progress_bar.stop()
        self.progress_bar.grid_remove()
        label = "2 (B)" if is_b else "1 (A)"
        if success:
            self._set_status(f"Editing of Model {label} completed.", "green")
        else:
            self._set_status(f"Editing of Model {label} failed.", "red")
            messagebox.showerror("Error", f"Editing of Model {label} failed: {message}")

    # --------------------------------------------- Graft Tool
    def _open_graft_window(self):
        model_a = self.model_path.get().strip()
        model_b = self.model_path_b.get().strip()
        if not model_a or not model_b:
            messagebox.showerror("Error", "Load both models (1 and 2) for grafting.")
            return
        if not SAFETENSORS_AVAILABLE:
            messagebox.showerror("Error", "safetensors not installed.")
            return
        if not model_a.endswith(".safetensors") or not model_b.endswith(".safetensors"):
            messagebox.showerror("Error", "The Graft Tool requires .safetensors files for both models.")
            return
        if self.graft_window is not None and self.graft_window.winfo_exists():
            self.graft_window.focus()
            return
        self.graft_window = GraftWindow(self, model_a, model_b)
        self._log("Graft Tool window opened (no LLM).")


if __name__ == "__main__":
    app = WeightEditorApp()
    app.mainloop()