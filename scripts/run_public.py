"""選擇性課堂分享。使用者手動啟動才會建立對外通道。"""
import argparse
from getpass import getpass
import os
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--provider", choices=["ngrok", "gradio"], default="ngrok")
    parser.add_argument("--demo", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if args.demo:
        os.environ.update(MOCK_ASR="1", MOCK_TEXT="1", MOCK_FUSION="0")
    if args.provider == "ngrok" and not os.getenv("NGROK_AUTHTOKEN"):
        parser.error("請先設定 NGROK_AUTHTOKEN，或改用 --provider gradio。")
    password = os.getenv("DEMO_PASSWORD") or getpass("請輸入本次展示專用密碼（建議用隨機字串） ")
    if not password.strip():
        parser.error("展示密碼不可空白。")
    from app import build_app
    demo = build_app()
    print("展示登入帳號為 demo。請只將網址與展示密碼告知課堂參與者。按 Ctrl+C 結束。")
    options = dict(auth=("demo", password), show_api=False, server_name="127.0.0.1",
                   server_port=args.port, max_file_size="30mb", enable_monitoring=False)
    if args.provider == "gradio":
        demo.launch(share=True, **options)
        return
    from pyngrok import ngrok
    from pyngrok.conf import PyngrokConfig
    config = PyngrokConfig(auth_token=os.environ["NGROK_AUTHTOKEN"])
    tunnel = None
    try:
        demo.launch(share=False, prevent_thread_lock=True, **options)
        tunnel = ngrok.connect(addr=f"127.0.0.1:{args.port}", proto="http",
                               bind_tls=True, pyngrok_config=config)
        print("課堂網址", tunnel.public_url)
        demo.block_thread()
    finally:
        if tunnel:
            ngrok.disconnect(tunnel.public_url, pyngrok_config=config)
        demo.close()


if __name__ == "__main__":
    main()
