"""python -m fcai serve --port N --token T [--parent-pid P] [--ready-file F]
python -m fcai selftest     (imports, GPU, versions; prints JSON)
"""

from __future__ import annotations

import argparse
import json
import os
import sys

from . import paths


def main(argv=None) -> int:
    paths.setup_env()
    try:  # use the Windows certificate store for downloads (corporate proxies)
        import truststore

        truststore.inject_into_ssl()
    except Exception:  # noqa: BLE001
        pass
    ap = argparse.ArgumentParser(prog="fcai")
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("serve")
    s.add_argument("--port", type=int, default=0)
    s.add_argument("--token", default=os.environ.get("FCAI_TOKEN", ""))
    s.add_argument("--parent-pid", type=int, default=0)
    s.add_argument("--ready-file")
    sub.add_parser("selftest")
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        if not a.token:
            print("a token is required (--token or FCAI_TOKEN)", file=sys.stderr)
            return 2
        from .server import serve

        serve(a.port, a.token, a.parent_pid, a.ready_file)
        return 0
    if a.cmd == "selftest":
        from . import models

        out = {"python": sys.version.split()[0], "gpu": models.gpu_info(), "modules": {}}
        for m in ("numpy", "cv2", "PIL", "torch", "diffusers", "transformers", "accelerate", "huggingface_hub", "ftfy"):
            try:
                mod = __import__(m)
                out["modules"][m] = getattr(mod, "__version__", "ok")
            except Exception as e:  # noqa: BLE001
                out["modules"][m] = f"missing: {e}"
        try:
            from diffusers import WanVACEPipeline  # noqa: F401

            out["wan_vace"] = True
        except Exception as e:  # noqa: BLE001
            out["wan_vace"] = f"unavailable: {e}"
        print(json.dumps(out, indent=1))
        return 0 if all(not str(v).startswith("missing") for v in out["modules"].values()) else 1
    return 2


if __name__ == "__main__":
    sys.exit(main())
