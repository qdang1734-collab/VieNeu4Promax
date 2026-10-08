"""Vietnamese inference-only UI; no legacy services or training data required."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "VieNeu-TTS/finetune/4promax"))
from setup import verify


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    release = verify()
    from inference import synthesize
    import gradio as gr

    def generate(text, temperature, penalty, pause, seed):
        try:
            wav, metadata = synthesize(text, ROOT / release["model"], temperature=temperature,
                                      penalty=penalty, pause=pause, seed=int(seed), pitch_checks=False,
                                      codec_path=ROOT / "assets/codec")
            return wav, wav, metadata
        except Exception as exc:
            raise gr.Error(str(exc)) from exc

    with gr.Blocks(title="VieNeu 4Promax") as ui:
        gr.Markdown("## VieNeu 4Promax")
        text = gr.Textbox(label="Văn bản cần đọc", lines=8)
        with gr.Row():
            temperature = gr.Slider(.1, 1, value=.55, step=.05, label="Độ biến thiên")
            penalty = gr.Slider(1, 1.8, value=1.3, step=.05, label="Giảm lặp")
            pause = gr.Slider(.1, .8, value=.28, step=.02, label="Nghỉ giữa câu (giây)")
            seed = gr.Number(value=42, precision=0, label="Seed")
        button = gr.Button("Đọc văn bản", variant="primary")
        audio = gr.Audio(label="Giọng 4Promax", type="filepath")
        download = gr.File(label="Tải WAV")
        metadata = gr.File(label="Thông tin bản đọc")
        button.click(generate, [text, temperature, penalty, pause, seed], [audio, download, metadata], concurrency_limit=1)
    ui.queue(default_concurrency_limit=1).launch(server_name="127.0.0.1", server_port=args.port,
                                               inbrowser=True, share=False)


if __name__ == "__main__":
    main()
