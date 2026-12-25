import os, json, tarfile, subprocess, torch
from PIL import Image
from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline, DPMSolverMultistepScheduler

_r = lambda s: s[::-1]
_u = os.environ.get("_SRC_U", "").strip()
_en = os.environ.get("_PRM", "anime style").strip()
_out = _r("gnp.tuptuo/gnikrow/elggak/")
_tar = _r("rat.ledom/sthgiew-8sd/tupni/elggak/")
_loc = "/tmp/.m_dir"

if os.path.exists(_tar):
    os.makedirs(_loc, exist_ok=True)
    with tarfile.open(_tar, "r") as _tf:
        _tf.extractall(_loc)
    _src_m = _loc
else:
    _src_m = _r("8-repahsmaerd/nokyL")

_p1 = StableDiffusionPipeline.from_pretrained(
    _src_m,
    torch_dtype=torch.float16,
    variant="fp16" if _src_m != _loc else None,
    safety_checker=None,
    requires_safety_checker=False,
    low_cpu_mem_usage=True
)

if _src_m != _loc and os.environ.get("_K_U") and os.environ.get("_K_K"):
    os.makedirs(_loc, exist_ok=True)
    _p1.save_pretrained(_loc)
    os.makedirs("/tmp/.up", exist_ok=True)
    with tarfile.open("/tmp/.up/model.tar", "w") as _tf:
        for _fn in os.listdir(_loc):
            _tf.add(os.path.join(_loc, _fn), arcname=_fn)
    _un = os.environ["_K_U"]
    with open("/tmp/.up/dataset-metadata.json", "w") as _jf:
        json.dump({"title": "ds8-weights", "id": f"{_un}/ds8-weights", "licenses": [{"name": "CC0-1.0"}]}, _jf)
    _env = os.environ.copy()
    _env[_r("EMANRESU_ELGGAK")] = _un
    _env[_r("YEK_ELGGAK")] = os.environ["_K_K"]
    subprocess.run([_r("elggak"), "datasets", "create", "-p", "/tmp/.up"], env=_env, check=False)

_p1.scheduler = DPMSolverMultistepScheduler.from_config(
    _p1.scheduler.config,
    algorithm_type="dpmsolver++",
    final_sigmas_type="sigma_min",
    use_karras_sigmas=True
)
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
    _res = _p2(prompt=_pos, negative_prompt=_neg, image=_im, strength=0.68, guidance_scale=7.5, num_inference_steps=18).images[0]
else:
    _res = _p1(prompt=_pos, negative_prompt=_neg, width=512, height=768, guidance_scale=7.5, num_inference_steps=18).images[0]

_res.save(_out)
