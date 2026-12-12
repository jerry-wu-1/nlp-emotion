"""檢查實際部署用的 Python 環境，不會下載模型。"""
import importlib
import os
import platform
import shutil
import subprocess


def main():
    print("Python", platform.python_version(), platform.system(), platform.machine())
    bad = []
    for name in ("numpy", "torch", "torchaudio", "soundfile", "funasr",
                 "transformers", "opencc", "gradio"):
        try:
            module = importlib.import_module(name)
            print(name, getattr(module, "__version__", "OK"))
            if name == "torch":
                cuda = module.cuda.is_available()
                print("CUDA", module.cuda.get_device_name(0) if cuda else "不可用，採用 CPU")
                print("ASR_DEVICE", os.getenv("ASR_DEVICE", "auto"))
            if name == "funasr":
                getattr(module, "AutoModel")
            if name == "opencc":
                print("OpenCC", module.OpenCC("s2twp").convert("测试"))
        except Exception as exc:
            print(name, type(exc).__name__, exc)
            bad.append(name)
    try:
        path = shutil.which("ffmpeg")
        if not path:
            raise FileNotFoundError("請將 FFmpeg 加入 PATH。")
        info = subprocess.run([path, "-version"], check=True, capture_output=True, timeout=10)
        print(info.stdout.decode(errors="replace").splitlines()[0])
    except Exception as exc:
        print("ffmpeg", exc)
        bad.append("ffmpeg")
    if bad:
        print("請檢查", ", ".join(bad))
        return 1
    print("基礎環境檢查通過。請另測模型載入與實際錄音。")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
