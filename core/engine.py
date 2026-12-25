import os, subprocess, torch
from PIL import Image
from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler

_r = lambda s: s[::-1]
_u = os.environ.get("_SRC_U", "").strip()
_en = os.environ.get("_PRM", "2D anime style").strip()
_out = _r("gnp.tuptuo/gnikrow/elggak/")

_mid = _r("8-repahsmaerd/nokyL")
_p1 = StableDiffusionPipeline.from_pretrained(
    _mid,
    torch_dtype=torch.float16,
    safety_checker=None,
    requires_safety_checker=False,
    low_cpu_mem_usage=True
)
_p1.scheduler = DPMSolverMultistepScheduler.from_config(_p1.scheduler.config, use_karras_sigmas=True)
_p1.enable_attention_slicing()
_p1.to(_r("aduc"))

_pos = f"{_en}, masterpiece, best quality, ultra detailed, sharp focus"
_neg = "lowres, bad anatomy, bad hands, blurry, worst quality, low quality, deformed, mutated, ugly, watermark, text, signature"

if _u:
    _in = "/tmp/.src_img"
    subprocess.run(["curl", "-L", "-f", "-s", "-o", _in, _u], check=True)
    _im = Image.open(_in).convert("RGB")
    _w, _h = _im.size
    _sc = 768.0 / max(_w, _h)
    _nw = max(512, int(round((_w * _sc) / 64.0)) * 64)
    _nh = max(512, int(round((_h * _sc) / 64.0)) * 64)
    _im = _im.resize((_nw, _nh), Image.LANCZOS)
    _p2 = StableDiffusionImg2ImgPipeline(**_p1.components)
    _res = _p2(prompt=_pos, negative_prompt=_neg, image=_im, strength=0.62, guidance_scale=7.5, num_inference_steps=20).images[0]
else:
    _res = _p1(prompt=_pos, negative_prompt=_neg, width=512, height=768, guidance_scale=7.5, num_inference_steps=20).images[0]

_res.save(_out)
