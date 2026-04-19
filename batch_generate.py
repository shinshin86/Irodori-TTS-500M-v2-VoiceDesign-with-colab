import argparse
from datetime import datetime
from pathlib import Path

from generation_backend import (
    CHECKPOINT,
    DEFAULT_YUNA_CAPTION,
    generate_dataset,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Batch audio dataset generation for piper-plus training."
    )
    parser.add_argument(
        "--input_csv",
        type=Path,
        required=True,
        help="Input CSV path with id,text[,caption][,seed] columns.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("batch_outputs") / datetime.now().strftime("%Y%m%d_%H%M%S"),
        help="Output dataset directory.",
    )
    parser.add_argument(
        "--checkpoint",
        default=CHECKPOINT,
        help="Hugging Face checkpoint repo id.",
    )
    parser.add_argument(
        "--default_caption",
        default=DEFAULT_YUNA_CAPTION,
        help="Caption to use when CSV caption is empty, or the fixed caption in --voice_mode fixed.",
    )
    parser.add_argument(
        "--default_seed",
        type=int,
        default=None,
        help="Default seed when CSV seed is empty, or the fixed seed in --voice_mode fixed.",
    )
    parser.add_argument(
        "--encoding",
        default="utf-8-sig",
        help="Input CSV text encoding (default: utf-8-sig).",
    )
    parser.add_argument(
        "--zip",
        action="store_true",
        help="Create a zip archive for output dataset.",
    )
    parser.add_argument(
        "--zip_path",
        type=Path,
        default=None,
        help="Optional zip output path (used only with --zip).",
    )
    parser.add_argument(
        "--voice_mode",
        choices=["csv", "fixed"],
        default="csv",
        help="csv: use caption/seed columns when present. fixed: ignore row caption/seed and use default_caption/default_seed for all rows.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        generate_dataset(
            input_csv=args.input_csv,
            output_dir=args.output_dir,
            checkpoint=args.checkpoint,
            default_caption=args.default_caption,
            default_seed=args.default_seed,
            create_zip=args.zip,
            zip_path=args.zip_path,
            encoding=args.encoding,
            voice_mode=args.voice_mode,
            fixed_caption=args.default_caption,
            fixed_seed=args.default_seed,
        )
    except Exception as error:
        print(f"fatal: {error}", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
