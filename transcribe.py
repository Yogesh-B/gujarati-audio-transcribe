import argparse
from collections import defaultdict
from pathlib import Path
import sys

from huggingface_hub import snapshot_download
import soundfile as sf
import torch


MODEL_ID = "bodhan-ai/indic-transcribe-core"
AUDIO_EXTENSIONS = {".wav", ".mp3", ".flac", ".ogg", ".m4a", ".aac", ".opus", ".wma"}


def load_model(device: str):
    model_dir = snapshot_download(
        MODEL_ID,
        allow_patterns=[
            "*.py",
            "*.json",
            "*.model",
            "*.safetensors",
            "README.md",
        ],
        ignore_patterns=["nemo/*", "triton/*", "timestamps/*"],
        local_files_only=True,
    )
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)

    from indic_transcribe import IndicTranscribe
    import long_form

    asr = IndicTranscribe.from_pretrained(model_dir, device=device)
    return asr, long_form


def transcribe_file(asr, long_form, audio_path: Path, lang: str | None, mode: str) -> str:
    data, sr = sf.read(audio_path, dtype="float32", always_2d=True)
    wav = torch.as_tensor(data).mean(dim=1)
    if sr != asr.fe.sample_rate:
        import torchaudio

        wav = torchaudio.functional.resample(wav, sr, asr.fe.sample_rate)

    detected_lang = lang or long_form.identify_long(asr, wav)
    print(f"Transcribing {audio_path} (lang={detected_lang}, mode={mode})...")

    kw = {"max_new_tokens": long_form.CHUNK_MAX_NEW_TOKENS}
    buckets = defaultdict(list)
    for start_sample, end_sample in long_form.split_on_silence(wav):
        piece = wav[start_sample:end_sample]
        if piece.numel() < 1600:  # skip < 0.1 s
            continue
        text = long_form._decode_guarded(asr, piece, detected_lang, mode, kw).strip()
        if text:
            start_s = start_sample / asr.fe.sample_rate
            minute_idx = int(start_s // 60)
            buckets[minute_idx].append(text)

    lines = []
    for minute_idx in sorted(buckets):
        hours, mins = divmod(minute_idx, 60)
        lines.append(f"[{hours:02d}:{mins:02d}] {' '.join(buckets[minute_idx])}")
    return "\n".join(lines) + ("\n" if lines else "")


def collect_audio_jobs(input_path: Path, output_dir: Path) -> list[tuple[Path, Path]]:
    if input_path.is_file():
        return [(input_path, output_dir / f"{input_path.stem}.txt")]

    jobs = []
    for audio_path in sorted(input_path.rglob("*")):
        if audio_path.is_file() and audio_path.suffix.lower() in AUDIO_EXTENSIONS:
            rel_path = audio_path.relative_to(input_path)
            out_path = output_dir / rel_path.with_suffix(".txt")
            jobs.append((audio_path, out_path))
    return jobs


def main():
    parser = argparse.ArgumentParser(
        description=f"Transcribe audio using {MODEL_ID}"
    )
    parser.add_argument(
        "-i",
        "--input_path",
        default="input",
        help="Path to an audio file or input folder (default: input)",
    )
    parser.add_argument(
        "-o",
        "--output",
        default="output",
        help="Output folder to save .txt transcripts (default: output)",
    )
    parser.add_argument(
        "--device",
        default="cuda:0" if torch.cuda.is_available() else "cpu",
        help="Device to run inference on (default: cuda:0 if available else cpu)",
    )
    parser.add_argument(
        "--lang",
        default=None,
        help="Language code (e.g. hi, en, ta). Omit to auto-detect.",
    )
    parser.add_argument(
        "--mode",
        default="native",
        choices=["native", "mixed", "romanised", "romanized", "itn"],
        help="Output script mode (default: native)",
    )
    args = parser.parse_args()

    input_path = Path(args.input_path)
    output_dir = Path(args.output)
    if not input_path.exists():
        print(f"Error: input path does not exist: {input_path}", file=sys.stderr)
        return 1

    jobs = collect_audio_jobs(input_path, output_dir)
    if not jobs:
        print(f"No audio files found in {input_path}")
        return 0

    print(f"Found {len(jobs)} audio file(s). Loading {MODEL_ID} on {args.device}...")
    asr, long_form = load_model(args.device)

    for idx, (audio_path, out_path) in enumerate(jobs, start=1):
        if out_path.exists():
            print(f"[{idx}/{len(jobs)}] Skipping (already exists): {out_path}")
            continue

        print(f"[{idx}/{len(jobs)}] Processing: {audio_path} -> {out_path}")
        transcript = transcribe_file(asr, long_form, audio_path, args.lang, args.mode)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(transcript, encoding="utf-8")
        print(f"[{idx}/{len(jobs)}] Saved: {out_path}")


if __name__ == "__main__":
    sys.exit(main())
