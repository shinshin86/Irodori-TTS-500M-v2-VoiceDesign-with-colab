from pathlib import Path

import gradio as gr

from generation_backend import (
    CHECKPOINT,
    DEFAULT_YUNA_CAPTION,
    generate_dataset,
    make_output_dir,
    normalize_caption,
    parse_seed,
    write_preview_audio,
)

PREVIEW_OUTPUT_DIR = Path("gradio_outputs")
DATASET_OUTPUT_DIR = Path("batch_outputs")
PROGRESS_FACTORY = getattr(gr, "Progress", None)


def _empty_preview_state():
    return {
        "ready": False,
        "text": "",
        "caption": None,
        "seed": None,
        "audio_path": None,
    }


def _empty_approved_state():
    return {
        "approved": False,
        "caption": None,
        "seed": None,
        "audio_path": None,
        "text": "",
    }


def _format_caption(caption):
    return caption if caption else "(empty)"


def _format_seed(seed):
    return str(seed) if seed is not None else "(auto)"


def _approved_summary(state):
    if not state.get("approved"):
        return (
            "### Approved Voice\n"
            "まだ承認済みの声設定はありません。まず Preview タブで音を確認してから承認してください。"
        )
    return (
        "### Approved Voice\n"
        f"- Caption: `{_format_caption(state.get('caption'))}`\n"
        f"- Seed: `{_format_seed(state.get('seed'))}`\n"
        f"- Preview Text: `{state.get('text')}`"
    )


def _preview_summary(text, caption, seed, audio_path):
    return (
        "### Preview Ready\n"
        f"- Caption: `{_format_caption(caption)}`\n"
        f"- Seed: `{_format_seed(seed)}`\n"
        f"- Text: `{text}`\n"
        f"- File: `{audio_path}`\n\n"
        "気に入ったら `Use This Voice For Batch` を押してください。"
    )


def preview_voice(text, caption, seed_text):
    normalized_text = text.strip()
    if not normalized_text:
        raise gr.Error("テキストを入力してください。")

    normalized_caption = normalize_caption(caption)
    try:
        seed = parse_seed(seed_text, None)
    except ValueError as error:
        raise gr.Error(f"seed が不正です: {error}") from error

    audio_path = write_preview_audio(
        text=normalized_text,
        caption=normalized_caption,
        seed=seed,
        output_dir=PREVIEW_OUTPUT_DIR,
        checkpoint=CHECKPOINT,
    )
    preview_state = {
        "ready": True,
        "text": normalized_text,
        "caption": normalized_caption,
        "seed": seed,
        "audio_path": str(audio_path),
    }
    return (
        str(audio_path),
        _preview_summary(normalized_text, normalized_caption, seed, audio_path),
        preview_state,
    )


def approve_voice(preview_state):
    if not preview_state.get("ready"):
        raise gr.Error("先に Preview Voice を実行して、音を確認してください。")

    approved_state = {
        "approved": True,
        "caption": preview_state.get("caption"),
        "seed": preview_state.get("seed"),
        "audio_path": preview_state.get("audio_path"),
        "text": preview_state.get("text", ""),
    }
    summary = _approved_summary(approved_state)
    return approved_state, summary, summary


def _batch_progress(progress, event):
    phase = event.get("phase")
    if phase == "prepare":
        progress(0, desc="Preparing batch job")
        return
    if phase == "start":
        total = max(event.get("total", 0), 1)
        progress(0, desc=f"Starting batch (0/{total})")
        return
    if phase == "row":
        total = max(event.get("total", 0), 1)
        processed = min(event.get("processed", 0), total)
        progress(processed / total, desc=f"Generating {processed}/{total}")
        return
    if phase == "done":
        progress(1, desc="Batch complete")


def run_batch(
    csv_file,
    output_name,
    create_zip,
    use_csv_voice,
    approved_state,
    progress=PROGRESS_FACTORY() if PROGRESS_FACTORY is not None else None,
):
    if not approved_state.get("approved"):
        raise gr.Error("Batch を始める前に Preview タブで声を確認し、承認してください。")
    if not csv_file:
        raise gr.Error("CSV ファイルをアップロードしてください。")

    output_dir = make_output_dir(DATASET_OUTPUT_DIR, output_name)
    fixed_caption = approved_state.get("caption")
    fixed_seed = approved_state.get("seed")

    summary = generate_dataset(
        input_csv=Path(csv_file),
        output_dir=output_dir,
        checkpoint=CHECKPOINT,
        default_caption=fixed_caption,
        default_seed=fixed_seed,
        create_zip=create_zip,
        zip_path=None,
        encoding="utf-8-sig",
        voice_mode="csv" if use_csv_voice else "fixed",
        fixed_caption=fixed_caption,
        fixed_seed=fixed_seed,
        progress_callback=(
            (lambda event: _batch_progress(progress, event))
            if progress is not None
            else None
        ),
    )

    mode_text = (
        "CSV caption/seed priority (approved voice used as fallback)"
        if use_csv_voice
        else "Fixed approved voice for all rows"
    )
    status = (
        "### Batch Completed\n"
        f"- Voice mode: `{mode_text}`\n"
        f"- Output Dir: `{summary.output_dir}`\n"
        f"- Success: `{summary.succeeded}`\n"
        f"- Failed: `{summary.failed}`\n"
        f"- Approved Caption: `{_format_caption(fixed_caption)}`\n"
        f"- Approved Seed: `{_format_seed(fixed_seed)}`"
    )
    zip_value = str(summary.archive_path) if summary.archive_path is not None else None
    return (
        status,
        str(summary.output_dir),
        zip_value,
        str(summary.metadata_path),
        str(summary.log_path),
    )


with gr.Blocks(title="Irodori-TTS VoiceDesign") as demo:
    preview_state = gr.State(_empty_preview_state())
    approved_state = gr.State(_empty_approved_state())

    gr.Markdown("# Irodori-TTS VoiceDesign")
    gr.Markdown(
        "Preview で声を確認し、気に入った設定を承認してから Batch Dataset でCSV一括生成できます。"
    )

    with gr.Tab("Preview Voice"):
        text = gr.Textbox(
            label="Preview Text",
            lines=3,
            placeholder="ここに読み上げたいテキストを入力...",
        )
        caption = gr.Textbox(
            label="Caption / Style Prompt (optional)",
            lines=2,
            value=DEFAULT_YUNA_CAPTION,
            placeholder="例: 落ち着いた女性の声で、やわらかく自然に読み上げてください。",
        )
        seed = gr.Textbox(
            label="Seed (optional)",
            placeholder="42",
        )
        with gr.Row():
            preview_btn = gr.Button("Preview Voice", variant="primary")
            approve_btn = gr.Button("Use This Voice For Batch")
        audio = gr.Audio(label="Preview Audio", type="filepath", interactive=False)
        preview_info = gr.Markdown("### Preview\nまだ音声プレビューは作成されていません。")
        approved_preview = gr.Markdown(_approved_summary(_empty_approved_state()))

    with gr.Tab("Batch Dataset"):
        gr.Markdown(
            "CSVをアップロードして、承認済みの声設定で `wav/{id}.wav` と `metadata.csv` をまとめて生成します。"
        )
        approved_batch = gr.Markdown(_approved_summary(_empty_approved_state()))
        csv_file = gr.File(
            label="Input CSV",
            file_types=[".csv"],
            type="filepath",
        )
        output_name = gr.Textbox(
            label="Dataset / Output Name",
            placeholder="dataset_yuna",
        )
        use_csv_voice = gr.Checkbox(
            label="Use caption/seed from CSV when present (advanced)",
            value=False,
        )
        create_zip = gr.Checkbox(
            label="Create ZIP export",
            value=True,
        )
        batch_btn = gr.Button("Generate Dataset", variant="primary")
        batch_status = gr.Markdown("### Batch Status\nまだデータセット生成は実行されていません。")
        output_dir = gr.Textbox(label="Output Directory", interactive=False)
        zip_file = gr.File(label="Dataset ZIP", interactive=False)
        metadata_file = gr.File(label="metadata.csv", interactive=False)
        log_file = gr.File(label="generation_log.jsonl", interactive=False)

    preview_btn.click(
        preview_voice,
        inputs=[text, caption, seed],
        outputs=[audio, preview_info, preview_state],
    )
    approve_btn.click(
        approve_voice,
        inputs=[preview_state],
        outputs=[approved_state, approved_preview, approved_batch],
    )
    batch_btn.click(
        run_batch,
        inputs=[csv_file, output_name, create_zip, use_csv_voice, approved_state],
        outputs=[batch_status, output_dir, zip_file, metadata_file, log_file],
    )

if __name__ == "__main__":
    demo.queue(default_concurrency_limit=1)
    demo.launch(server_name="127.0.0.1", server_port=7861)
