import os, sys, glob, json, time, subprocess

_r = lambda s: s[::-1]
_bin = _r("elggak")
_usr = os.environ["NODE_USR"]
_act = sys.argv[1] if len(sys.argv) > 1 else "exec"
_slg = f"{_usr}/sys-bench-node"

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

os.makedirs(".tmp_e", exist_ok=True)
with open("core/engine.py", "r", encoding="utf-8") as _fp:
    _src = _fp.read()

_hdr = (
    "import os\n"
    f"os.environ['_SRC_U'] = {json.dumps(os.environ.get('_SRC_U', ''))}\n"
    f"os.environ['_PRM'] = {json.dumps(os.environ.get('_PRM', ''))}\n"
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
    "enable_internet": "true"
}
with open(".tmp_e/kernel-metadata.json", "w", encoding="utf-8") as _fp:
    json.dump(_m, _fp)

subprocess.run([_bin, "kernels", "push", "-p", ".tmp_e"], check=True)

time.sleep(8)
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
    time.sleep(8)

os.makedirs(".out", exist_ok=True)
subprocess.run([_bin, "kernels", "output", _slg, "-p", ".out"], check=True)
