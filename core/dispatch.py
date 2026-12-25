import os, sys, glob, json, time, subprocess

_r = lambda s: s[::-1]
_bin = _r("elggak")
_usr = os.environ["NODE_USR"]
_key = os.environ["NODE_KEY"]
_act = sys.argv[1] if len(sys.argv) > 1 else "exec"
_slg = f"{_usr}/sys-bench-node"
_ds_slg = f"{_usr}/ds8-weights"

def _halt():
    os.makedirs(".tmp_h", exist_ok=True)
    with open(".tmp_h/halt.py", "w", encoding="utf-8") as _fp:
        _fp.write("print(0)\n")
    _m = {
        "id": _slg,
        "title": "sys-bench-node",
        "code_file": "halt.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": "true",
        "enable_gpu": "false",
        "enable_internet": "false"
    }
    with open(".tmp_h/kernel-metadata.json", "w", encoding="utf-8") as _fp:
        json.dump(_m, _fp)
    subprocess.run([_bin, "kernels", "push", "-p", ".tmp_h"], check=True)

if _act == "halt":
    _halt()
    sys.exit(0)

_has_ds = False
try:
    _ds_st = subprocess.check_output([_bin, "datasets", "status", _ds_slg], stderr=subprocess.DEVNULL).decode("utf-8").lower()
    if "ready" in _ds_st:
        _has_ds = True
except Exception:
    _has_ds = False

os.makedirs(".tmp_e", exist_ok=True)
with open("core/engine.py", "r", encoding="utf-8") as _fp:
    _src = _fp.read()

_hdr = (
    "import os\n"
    f"os.environ['_SRC_U'] = {json.dumps(os.environ.get('_SRC_U', ''))}\n"
    f"os.environ['_PRM'] = {json.dumps(os.environ.get('_PRM', ''))}\n"
)
if not _has_ds:
    _hdr += (
        f"os.environ['_K_U'] = {json.dumps(_usr)}\n"
        f"os.environ['_K_K'] = {json.dumps(_key)}\n"
    )

with open(".tmp_e/task.py", "w", encoding="utf-8") as _fp:
    _fp.write(_hdr + _src)

_m = {
    "id": _slg,
    "title": "sys-bench-node",
    "code_file": "task.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": "true",
    "enable_gpu": "true",
    "enable_internet": "true",
    "dataset_sources": [_ds_slg] if _has_ds else []
}
with open(".tmp_e/kernel-metadata.json", "w", encoding="utf-8") as _fp:
    json.dump(_m, _fp)

subprocess.run([_bin, "kernels", "push", "-p", ".tmp_e"], check=True)

time.sleep(5)
while True:
    _st = subprocess.check_output([_bin, "kernels", "status", _slg]).decode("utf-8").lower()
    if "complete" in _st:
        break
    if "error" in _st or "cancel" in _st:
        os.makedirs(".err", exist_ok=True)
        subprocess.run([_bin, "kernels", "output", _slg, "-p", ".err"], check=False)
        for _lf in glob.glob(".err/*.log"):
            print(open(_lf, encoding="utf-8", errors="ignore").read()[-2500:])
        _halt()
        raise RuntimeError(f"Node fault: {_st.strip()}")
    time.sleep(4)

os.makedirs(".out", exist_ok=True)
subprocess.run([_bin, "kernels", "output", _slg, "-p", ".out"], check=True)
