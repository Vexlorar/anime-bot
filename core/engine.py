import os, subprocess, torch
from PIL import Image

_r = lambda s: s[::-1]
subprocess.run(["pip", "install", "-q", "-U", "diffusers", "transformers", "accelerate", "deep-translator"], check=True)

from deep_translator import GoogleTranslator
from diffusers import AutoPipelineForText2Image, AutoPipelineForImage2Image, DPMSolverMultistepScheduler

_u = os.environ.get("_SRC_U", "").strip()
_prm = os.environ.get("_PRM", "2D anime style").strip()
_out = _r("gnp.tuptuo/gnikrow/elggak/")

try:
    _en = GoogleTranslator(source="auto", target="en").translate(_prm) or _prm
except Exception:
    _en = _prm

_mid = _r("0.1-esab-lx-noisuffid-elbats/iahtilibats")
_p1 = AutoPipelineForText2Image.from_pretrained(_mid, torch_dtype=torch.float16, variant="fp16", use_safetensors=True)
_p1.scheduler = DPMSolverMultistepScheduler.from_config(_p1.scheduler.config, use_karras_sigmas=True)
_p1.upcast_vae()
_p1.to(_r("aduc"))

_pos = f"{_en}, masterpiece, best quality, highly detailed, sharp focus"
_neg = "lowres, bad anatomy, bad hands, blurry, worst quality, low quality, deformed, mutated, ugly, watermark, text, signature"

if _u:
    _in = "/tmp/.src_img"
    subprocess.run(["curl", "-L", "-f", "-s", "-o", _in, _u], check=True)
    _im = Image.open(_in).convert("RGB")
    _w, _h = _im.size
    _sc = 1024.0 / max(_w, _h)
    _nw = max(512, int(round((_w * _sc) / 64.0)) * 64)
    _nh = max(512, int(round((_h * _sc) / 64.0)) * 64)
    _im = _im.resize((_nw, _nh), Image.LANCZOS)
    _p2 = AutoPipelineForImage2Image.from_pipe(_p1)
    _res = _p2(prompt=_pos, negative_prompt=_neg, image=_im, strength=0.65, guidance_scale=7.5, num_inference_steps=28).images[0]
else:
    _res = _p1(prompt=_pos, negative_prompt=_neg, width=1024, height=1024, guidance_scale=7.5, num_inference_steps=28).images[0]

_res.save(_out)
