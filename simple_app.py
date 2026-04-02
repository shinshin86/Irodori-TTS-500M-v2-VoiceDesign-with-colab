import gradio as gr
from irodori_tts.inference_runtime import (
    RuntimeKey,
    SamplingRequest,
    default_runtime_device,
    get_cached_runtime,
    list_available_runtime_precisions,
    save_wav,
)
from datetime import datetime
from pathlib import Path

from huggingface_hub import hf_hub_download

CHECKPOINT = "Aratako/Irodori-TTS-500M-v2-VoiceDesign"
_runtime_cache = None


def _get_runtime():
    global _runtime_cache
    if _runtime_cache is not None:
        return _runtime_cache
    device = default_runtime_device()
    precision = list_available_runtime_precisions(device)[0]
    resolved = hf_hub_download(repo_id=CHECKPOINT, filename="model.safetensors")
    key = RuntimeKey(
        checkpoint=resolved,
        model_device=device,
        codec_repo="Aratako/Semantic-DACVAE-Japanese-32dim",
        model_precision=precision,
        codec_device=device,
        codec_precision=precision,
        enable_watermark=False,
        compile_model=False,
        compile_dynamic=False,
    )
    runtime, _ = get_cached_runtime(key)
    _runtime_cache = runtime
    return runtime


def generate(text, caption):
    if not text.strip():
        raise gr.Error("テキストを入力してください")
    runtime = _get_runtime()
    result = runtime.synthesize(
        SamplingRequest(
            text=text.strip(),
            caption=caption.strip() or None,
            ref_wav=None,
            ref_latent=None,
            no_ref=True,
            ref_normalize_db=-16.0,
            ref_ensure_max=True,
            num_candidates=1,
            decode_mode="sequential",
            seconds=30.0,
            max_ref_seconds=30.0,
            max_text_len=None,
            max_caption_len=None,
            num_steps=40,
            seed=None,
            cfg_guidance_mode="independent",
            cfg_scale_text=2.0,
            cfg_scale_caption=4.0,
            cfg_scale_speaker=0.0,
            cfg_scale=None,
            cfg_min_t=0.5,
            cfg_max_t=1.0,
            truncation_factor=None,
            rescale_k=None,
            rescale_sigma=None,
            context_kv_cache=True,
            speaker_kv_scale=None,
            speaker_kv_min_t=None,
            speaker_kv_max_layers=None,
            trim_tail=True,
        ),
        log_fn=lambda msg: print(msg, flush=True),
    )
    out_dir = Path("gradio_outputs")
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out_path = save_wav(
        out_dir / f"sample_{stamp}.wav",
        result.audios[0].float(),
        result.sample_rate,
    )
    return str(out_path)


with gr.Blocks(title="Irodori-TTS VoiceDesign") as demo:
    gr.Markdown("# Irodori-TTS VoiceDesign")
    gr.Markdown("テキストとキャプションで声質を指定して日本語音声を生成します。")
    text = gr.Textbox(
        label="Text",
        lines=3,
        placeholder="ここに読み上げたいテキストを入力...",
    )
    caption = gr.Textbox(
        label="Caption / Style Prompt (optional)",
        lines=2,
        placeholder="例: 落ち着いた女性の声で、やわらかく自然に読み上げてください。",
    )
    btn = gr.Button("Generate", variant="primary")
    audio = gr.Audio(label="Generated Audio", type="filepath", interactive=False)
    btn.click(generate, inputs=[text, caption], outputs=[audio])

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name="127.0.0.1", server_port=7861)
