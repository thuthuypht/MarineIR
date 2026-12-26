"""Windows launcher. All model data, package caches and the optional venv stay under the project."""
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parent


def main():
    args=sys.argv[1:] or ["starter"]
    os.chdir(ROOT)
    action=args[0]
    # ONNX/CPU models need the pinned .venv; lexical, frozen (--base-from) and torch runs use the current interpreter.
    neural=action in {"starter","rank","pilot"} and not {"lexical","torch","--base-from"} & set(args)
    env=os.environ.copy()
    env.update({"PIP_CACHE_DIR":str(ROOT/"cache/pip"),"PIP_DISABLE_PIP_VERSION_CHECK":"1",
                "TOKENIZERS_PARALLELISM":"false","PYTHONUTF8":"1","OPENBLAS_NUM_THREADS":"1"})
    interpreter=Path(sys.executable)
    if neural:
        venv=ROOT/".venv"
        python=venv/("Scripts/python.exe" if os.name=="nt" else "bin/python")
        if not python.exists():
            subprocess.run([str(interpreter),"-m","venv",str(venv)],env=env,check=True)
        interpreter=python
        req=ROOT/"requirements-cpu.txt"
        check="import importlib.metadata as m,sys; ps=[ln.split('==') for ln in open(sys.argv[1]) if ln.strip()];sys.exit(any(m.version(k)!=v.strip() for k,v in ps))"
        if subprocess.run([str(interpreter),"-c",check,str(req)],env=env,stderr=subprocess.DEVNULL).returncode:
            subprocess.run([str(interpreter),"-m","pip","install","-r",str(req)],env=env,check=True)
    return subprocess.run([str(interpreter),str(ROOT/"run.py"),*args],env=env).returncode


if __name__=="__main__":
    try:sys.exit(main())
    except (OSError,subprocess.CalledProcessError) as e:
        print("Setup/run error:",e,file=sys.stderr);sys.exit(1)
