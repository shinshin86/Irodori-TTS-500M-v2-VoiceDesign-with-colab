import csv
import json
import re
import shutil
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

from huggingface_hub import hf_hub_download
from irodori_tts.inference_runtime import (
    RuntimeKey,
    SamplingRequest,
    default_runtime_device,
    get_cached_runtime,
    list_available_runtime_precisions,
    save_wav,
)

CHECKPOINT = "Aratako/Irodori-TTS-500M-v2-VoiceDesign"
DEFAULT_YUNA_CAPTION = (
    "calm young Japanese female voice, soft and natural delivery, "
    "close-mic, clean articulation, stable tone, yuna character style"
)
INVALID_ID_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RUNTIME_CACHE = {}


@dataclass
class BatchGenerationSummary:
    input_csv: Path
    output_dir: Path
    metadata_path: Path
    log_path: Path
    archive_path: Optional[Path]
    succeeded: int
    failed: int
    voice_mode: str


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def normalize_caption(value: Optional[object]) -> Optional[str]:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def parse_seed(value: Optional[object], default_seed: Optional[int]) -> Optional[int]:
    if value is None:
        return default_seed
    if isinstance(value, bool):
        raise ValueError("seed must be an integer.")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if value.is_integer():
            return int(value)
        raise ValueError("seed must be an integer.")

    normalized = str(value).strip()
    if not normalized:
        return default_seed
    return int(normalized)


def sanitize_id(raw_id: str) -> str:
    cleaned = INVALID_ID_CHARS.sub("_", raw_id.strip())
    cleaned = cleaned.replace("\t", "_")
    cleaned = re.sub(r"\s+", "_", cleaned)
    return cleaned.strip(" .")


def make_output_dir(base_dir: Path, requested_name: Optional[str]) -> Path:
    sanitized = sanitize_id(requested_name or "")
    if not sanitized:
        sanitized = datetime.now().strftime("%Y%m%d_%H%M%S")

    candidate = base_dir / sanitized
    if not candidate.exists():
        return candidate

    suffix = datetime.now().strftime("%Y%m%d_%H%M%S")
    return base_dir / f"{sanitized}_{suffix}"


def _build_request(text: str, caption: Optional[str], seed: Optional[int]) -> SamplingRequest:
    return SamplingRequest(
        text=text,
        caption=caption,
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
        seed=seed,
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
    )


def get_runtime(checkpoint: str):
    runtime = _RUNTIME_CACHE.get(checkpoint)
    if runtime is not None:
        return runtime

    device = default_runtime_device()
    precision = list_available_runtime_precisions(device)[0]
    resolved = hf_hub_download(repo_id=checkpoint, filename="model.safetensors")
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
    _RUNTIME_CACHE[checkpoint] = runtime
    return runtime


def synthesize_to_wav(
    text: str,
    caption: Optional[str],
    seed: Optional[int],
    output_path: Path,
    checkpoint: str = CHECKPOINT,
    log_fn: Optional[Callable[[str], None]] = None,
) -> Path:
    normalized_text = text.strip()
    if not normalized_text:
        raise ValueError("text is empty.")

    runtime = get_runtime(checkpoint)
    result = runtime.synthesize(
        _build_request(
            text=normalized_text,
            caption=normalize_caption(caption),
            seed=seed,
        ),
        log_fn=log_fn or (lambda msg: print(msg, flush=True)),
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return save_wav(
        output_path,
        result.audios[0].float(),
        result.sample_rate,
    )


def write_preview_audio(
    text: str,
    caption: Optional[str],
    seed: Optional[int],
    output_dir: Path,
    checkpoint: str = CHECKPOINT,
) -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output_path = output_dir / f"sample_{stamp}.wav"
    return synthesize_to_wav(
        text=text,
        caption=caption,
        seed=seed,
        output_path=output_path,
        checkpoint=checkpoint,
    )


def _validate_metadata_text(text: str) -> None:
    if "|" in text:
        raise ValueError("text contains '|' which would break metadata.csv.")
    if "\n" in text or "\r" in text:
        raise ValueError("text contains a newline which would break metadata.csv.")


def _write_log(log_fh, payload: dict) -> None:
    log_fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    log_fh.flush()


def _zip_dataset(output_dir: Path, zip_path: Optional[Path]) -> Path:
    if zip_path is None:
        zip_path = output_dir.parent / f"{output_dir.name}.zip"
    zip_base = zip_path.with_suffix("")
    archive_path = shutil.make_archive(
        base_name=str(zip_base),
        format="zip",
        root_dir=str(output_dir.parent),
        base_dir=output_dir.name,
    )
    return Path(archive_path)


def _resolve_voice_settings(
    row: dict,
    voice_mode: str,
    default_caption: Optional[str],
    default_seed: Optional[int],
    fixed_caption: Optional[str],
    fixed_seed: Optional[int],
) -> tuple[Optional[str], Optional[int], Optional[str], str]:
    seed_raw = row.get("seed") or ""
    if voice_mode == "fixed":
        fixed = normalize_caption(fixed_caption)
        return fixed, fixed_seed, fixed, seed_raw
    if voice_mode == "csv":
        row_caption = normalize_caption(row.get("caption"))
        caption = row_caption if row_caption is not None else normalize_caption(default_caption)
        seed = parse_seed(seed_raw, default_seed)
        return caption, seed, row_caption, seed_raw
    raise ValueError(f"Unsupported voice_mode: {voice_mode}")


def generate_dataset(
    input_csv: Path,
    output_dir: Path,
    checkpoint: str,
    default_caption: Optional[str],
    default_seed: Optional[int],
    create_zip: bool,
    zip_path: Optional[Path],
    encoding: str,
    voice_mode: str = "csv",
    fixed_caption: Optional[str] = None,
    fixed_seed: Optional[int] = None,
    progress_callback: Optional[Callable[[dict], None]] = None,
) -> BatchGenerationSummary:
    output_dir.mkdir(parents=True, exist_ok=True)
    wav_dir = output_dir / "wav"
    wav_dir.mkdir(parents=True, exist_ok=True)
    metadata_path = output_dir / "metadata.csv"
    log_path = output_dir / "generation_log.jsonl"

    seen_input_ids = set()
    seen_output_ids = set()
    metadata_rows = []
    succeeded = 0
    failed = 0

    if progress_callback is not None:
        progress_callback({"phase": "prepare", "processed": 0, "total": 0})

    with input_csv.open("r", encoding=encoding, newline="") as csv_fh, log_path.open(
        "w", encoding="utf-8"
    ) as log_fh:
        reader = csv.DictReader(csv_fh)
        if reader.fieldnames is None:
            raise ValueError("CSV header is required.")
        required = {"id", "text"}
        missing = required - set(reader.fieldnames)
        if missing:
            raise ValueError(f"Missing required columns: {', '.join(sorted(missing))}")

        rows = list(reader)
        total_rows = len(rows)
        runtime = get_runtime(checkpoint)
        if progress_callback is not None:
            progress_callback({"phase": "start", "processed": 0, "total": total_rows})

        for index, row in enumerate(rows, start=1):
            row_number = index + 1
            raw_id = (row.get("id") or "").strip()
            text = (row.get("text") or "").strip()
            caption, seed, row_caption, seed_raw = _resolve_voice_settings(
                row=row,
                voice_mode=voice_mode,
                default_caption=default_caption,
                default_seed=default_seed,
                fixed_caption=fixed_caption,
                fixed_seed=fixed_seed,
            )
            log_base = {
                "timestamp": utc_now_iso(),
                "row_number": row_number,
                "input_id": raw_id,
                "text": text,
                "row_caption": row_caption,
                "caption": caption,
                "seed_raw": seed_raw,
                "seed": seed,
                "voice_mode": voice_mode,
            }

            try:
                if not raw_id:
                    raise ValueError("id is empty.")
                if not text:
                    raise ValueError("text is empty.")
                _validate_metadata_text(text)
                if raw_id in seen_input_ids:
                    raise ValueError("duplicate id found in CSV (first row wins).")

                output_id = sanitize_id(raw_id)
                if not output_id:
                    raise ValueError("id became empty after sanitization.")
                if output_id in seen_output_ids:
                    raise ValueError(
                        "sanitized id collides with another row; update id values."
                    )

                result = runtime.synthesize(
                    _build_request(text=text, caption=caption, seed=seed),
                    log_fn=lambda msg: print(msg, flush=True),
                )
                out_path = save_wav(
                    wav_dir / f"{output_id}.wav",
                    result.audios[0].float(),
                    result.sample_rate,
                )
                seen_input_ids.add(raw_id)
                seen_output_ids.add(output_id)
                metadata_rows.append((output_id, text))
                succeeded += 1
                _write_log(
                    log_fh,
                    {
                        **log_base,
                        "status": "success",
                        "output_id": output_id,
                        "wav_path": str(out_path),
                    },
                )
            except Exception as error:  # row-level failure should not stop the batch
                failed += 1
                _write_log(
                    log_fh,
                    {
                        **log_base,
                        "status": "failed",
                        "error": str(error),
                    },
                )
                print(f"[row {row_number}] failed: {error}", flush=True)
            finally:
                if progress_callback is not None:
                    progress_callback(
                        {
                            "phase": "row",
                            "processed": index,
                            "total": total_rows,
                            "last_input_id": raw_id,
                        }
                    )

    with metadata_path.open("w", encoding="utf-8", newline="") as metadata_fh:
        for item_id, item_text in metadata_rows:
            metadata_fh.write(f"{item_id}|{item_text}\n")

    archive_path = None
    if create_zip:
        archive_path = _zip_dataset(output_dir=output_dir, zip_path=zip_path)

    if progress_callback is not None:
        progress_callback(
            {
                "phase": "done",
                "processed": succeeded + failed,
                "total": succeeded + failed,
                "success": succeeded,
                "failed": failed,
            }
        )

    print("=== generation summary ===")
    print(f"input_csv: {input_csv}")
    print(f"output_dir: {output_dir}")
    print(f"voice_mode: {voice_mode}")
    print(f"success: {succeeded}")
    print(f"failed: {failed}")
    print(f"metadata_csv: {metadata_path}")
    print(f"log_jsonl: {log_path}")
    if archive_path is not None:
        print(f"zip_path: {archive_path}")

    return BatchGenerationSummary(
        input_csv=input_csv,
        output_dir=output_dir,
        metadata_path=metadata_path,
        log_path=log_path,
        archive_path=archive_path,
        succeeded=succeeded,
        failed=failed,
        voice_mode=voice_mode,
    )
