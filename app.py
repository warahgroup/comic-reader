"""Comic Reader: upload an image (optional), type prompts, create pictures one by one.
Pictures are shown in the browser and saved to Google Drive.
Settings (global prompt, negative prompt, etc.) are saved to Drive and loaded next time.
Main model = a checkpoint from the models folder (can be downloaded from Civitai).
Sub model  = a LoRA from the loras folder (can be downloaded from Civitai), with a strength slider.
"""
import base64
import glob
import io
import json
import os
import re
import threading
import uuid
from datetime import datetime

import requests
import torch
from flask import Flask, jsonify, render_template, request
from PIL import Image
from diffusers import AutoPipelineForImage2Image, AutoPipelineForText2Image

DRIVE = "/content/drive/MyDrive/ForgeNeo"
MODELS_DIR = os.environ.get("MODELS_DIR", DRIVE + "/models")
LORAS_DIR = os.environ.get("LORAS_DIR", DRIVE + "/loras")
OUT_DIR = os.environ.get("OUT_DIR", DRIVE + "/outputs")
SETTINGS_PATH = os.environ.get("SETTINGS_PATH", DRIVE + "/comic_settings.json")
DEFAULT_MODEL = "Juggernaut-XL_v9.safetensors"
CIVITAI_TOKEN = os.environ.get("CIVITAI_TOKEN", "")

for d in (MODELS_DIR, LORAS_DIR, OUT_DIR):
    os.makedirs(d, exist_ok=True)

app = Flask(__name__)
lock = threading.Lock()  # one picture at a time, so the GPU does not run out of memory
jobs = {}  # download job id -> status text

pipe_text = None
pipe_image = None
current_model = None
current_lora = None  # file name of the LoRA loaded now, or None


def default_settings():
    return {
        "global_prompt": "",
        "negative_prompt": "",
        "steps": 30,
        "strength": 0.6,
        "model": DEFAULT_MODEL,
        "lora": "",
        "lora_weight": 0.8,
        "prompts": [],
    }


def read_settings():
    settings = default_settings()
    if os.path.exists(SETTINGS_PATH):
        with open(SETTINGS_PATH) as f:
            settings.update(json.load(f))
    return settings


def write_settings(settings):
    with open(SETTINGS_PATH, "w") as f:
        json.dump(settings, f, indent=2)


def list_files(folder):
    files = glob.glob(os.path.join(folder, "*.safetensors"))
    return sorted(os.path.basename(p) for p in files)


def load_model(name):
    """Load a checkpoint as the main model. Replaces the one in memory."""
    global pipe_text, pipe_image, current_model, current_lora
    print("Loading main model:", name, flush=True)
    new_text = AutoPipelineForText2Image.from_single_file(
        os.path.join(MODELS_DIR, name), torch_dtype=torch.float16, use_safetensors=True
    )
    new_image = AutoPipelineForImage2Image.from_pipe(new_text)
    new_text.enable_model_cpu_offload()  # keeps VRAM use low on the T4
    pipe_text, pipe_image, current_model = new_text, new_image, name
    current_lora = None  # a new main model has no LoRA yet
    torch.cuda.empty_cache()
    print("Main model ready:", name, flush=True)


def apply_lora(name, weight):
    """Load or change the sub model (LoRA). name '' means no LoRA."""
    global current_lora
    if not name:
        if current_lora:
            pipe_text.unload_lora_weights()
            current_lora = None
        return
    if current_lora != name:
        if current_lora:
            pipe_text.unload_lora_weights()
        pipe_text.load_lora_weights(os.path.join(LORAS_DIR, name), adapter_name="sub")
        current_lora = name
    pipe_text.set_adapters(["sub"], adapter_weights=[float(weight)])


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/state")
def state():
    settings = read_settings()
    return jsonify(settings=settings, models=list_files(MODELS_DIR),
                   loras=list_files(LORAS_DIR), current_model=current_model,
                   current_lora=current_lora)


@app.route("/settings", methods=["POST"])
def save_settings():
    data = request.get_json(force=True)
    settings = read_settings()
    for key in ["global_prompt", "negative_prompt", "steps", "strength",
                "lora", "lora_weight", "prompts"]:
        if key in data:
            settings[key] = data[key]
    write_settings(settings)
    return jsonify(ok=True)


@app.route("/load_model", methods=["POST"])
def switch_model():
    name = (request.get_json(force=True).get("file") or "").strip()
    if name not in list_files(MODELS_DIR):
        return jsonify(error="Model file not found"), 400
    with lock:
        load_model(name)
    settings = read_settings()
    settings["model"] = name
    write_settings(settings)
    return jsonify(ok=True, current_model=name)


@app.route("/generate", methods=["POST"])
def generate():
    prompt = (request.form.get("prompt") or "").strip()
    if not prompt:
        return jsonify(error="Prompt is empty"), 400
    if pipe_text is None:
        return jsonify(error="No main model loaded yet. Load one on the page first."), 400

    global_prompt = (request.form.get("global_prompt") or "").strip()
    negative = request.form.get("negative_prompt", "").strip()
    steps = int(request.form.get("steps", 30))
    strength = float(request.form.get("strength", 0.6))
    lora = (request.form.get("lora") or "").strip()
    lora_weight = float(request.form.get("lora_weight", 0.8))
    full_prompt = f"{global_prompt}, {prompt}" if global_prompt else prompt
    upload = request.files.get("image")

    with lock:
        try:
            apply_lora(lora, lora_weight)
        except Exception as e:
            return jsonify(error="Could not load LoRA: " + str(e)), 400

        if upload and upload.filename:
            init = Image.open(upload.stream).convert("RGB").resize((1024, 1024))
            image = pipe_image(
                prompt=full_prompt, negative_prompt=negative, image=init,
                strength=strength, num_inference_steps=steps, guidance_scale=5.0,
            ).images[0]
        else:
            image = pipe_text(
                prompt=full_prompt, negative_prompt=negative, width=1024, height=1024,
                num_inference_steps=steps, guidance_scale=5.0,
            ).images[0]

    name = datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".png"
    path = os.path.join(OUT_DIR, name)
    image.save(path)  # saved to Google Drive

    buf = io.BytesIO()
    image.save(buf, format="PNG")
    data = base64.b64encode(buf.getvalue()).decode("ascii")
    return jsonify(image="data:image/png;base64," + data, file=path)


def civitai_download_url(link):
    """Turn a Civitai page link or download link into a direct download URL."""
    m = re.search(r"/api/download/models/(\d+)", link)
    if m:
        return f"https://civitai.com/api/download/models/{m.group(1)}"
    m = re.search(r"modelVersionId=(\d+)", link)
    if m:
        return f"https://civitai.com/api/download/models/{m.group(1)}"
    m = re.search(r"/models/(\d+)", link)
    if m:
        info = requests.get(f"https://civitai.com/api/v1/models/{m.group(1)}", timeout=60).json()
        version_id = info["modelVersions"][0]["id"]
        return f"https://civitai.com/api/download/models/{version_id}"
    return None


def run_download(job_id, link, dest_dir):
    try:
        url = civitai_download_url(link)
        if not url:
            jobs[job_id] = "error: could not read this Civitai link"
            return
        if CIVITAI_TOKEN:
            url += ("&" if "?" in url else "?") + "token=" + CIVITAI_TOKEN
        jobs[job_id] = "downloading..."
        with requests.get(url, stream=True, timeout=120, allow_redirects=True) as r:
            r.raise_for_status()
            name = None
            cd = r.headers.get("content-disposition", "")
            m = re.search(r'filename="?([^";]+)"?', cd)
            if m:
                name = os.path.basename(m.group(1))
            if not name or not name.endswith(".safetensors"):
                name = f"civitai_{job_id}.safetensors"
            tmp = os.path.join(dest_dir, name + ".part")
            with open(tmp, "wb") as f:
                for chunk in r.iter_content(chunk_size=8 * 1024 * 1024):
                    f.write(chunk)
        os.replace(tmp, os.path.join(dest_dir, name))
        jobs[job_id] = "done:" + name
    except Exception as e:  # show the error on the page
        jobs[job_id] = "error: " + str(e)


@app.route("/civitai", methods=["POST"])
def civitai():
    data = request.get_json(force=True)
    link = (data.get("url") or "").strip()
    kind = data.get("kind", "model")  # "model" = main checkpoint, "lora" = sub model
    if "civitai.com" not in link:
        return jsonify(error="Paste a civitai.com link"), 400
    dest = LORAS_DIR if kind == "lora" else MODELS_DIR
    job_id = uuid.uuid4().hex[:8]
    jobs[job_id] = "starting..."
    threading.Thread(target=run_download, args=(job_id, link, dest), daemon=True).start()
    return jsonify(job=job_id)


@app.route("/job/<job_id>")
def job(job_id):
    return jsonify(status=jobs.get(job_id, "unknown"))


if __name__ == "__main__":
    settings = read_settings()
    model_name = settings.get("model", DEFAULT_MODEL)
    models = list_files(MODELS_DIR)
    if model_name not in models and models:
        model_name = models[0]
    if model_name in models:
        load_model(model_name)
    else:
        print("No main model in the models folder yet. Download one from the page.", flush=True)
    print("Ready. Open the link shown in the notebook.", flush=True)
    app.run(host="0.0.0.0", port=5000)
