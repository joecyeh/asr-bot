"""
ASR Bot — application entry point.

Two modes:
  1. CLI mode: python3 main.py --input audio.m4a [--output transcript.txt]
  2. Telegram Bot mode: python3 main.py --bot
"""

import argparse
import os
import shutil
import signal
import sys
import tempfile

from src.audio_utils import NoAudioTrackError, cleanup_stale_temp_files, extract_audio_track, is_video_file
from src.config import load_config
from src.logger import get_logger, write_console_text
from src.asr_model import load_model
from src.transcriber import transcribe_file


# Startup log line for each engine while load_model runs
_ENGINE_LOADING = {
    "modal": "Setting up the remote engine and checking the GPU container deployment...",
    "local": "Checking the local GPU and model environments and starting MOSS...",
}

# Dedicated subdirectory for the CLI's atomic writes: a namespace the app owns, so
# cleanup never touches look-alike files in the user's output directory
_CLI_TMP_DIRNAME = ".asr_bot_tmp"


def _cleanup_stale_cli_tmp(out_dir: str, max_age_hours: float = 24.0) -> None:
    """
    Remove stale leftovers from the app's subdirectory in the output directory
    (after a SIGKILL or power loss the finally block never ran).

    cleanup_stale_temp_files only sweeps the system temp directory, not the
    output directory the user chose.
    """
    import glob
    import time

    tmp_dir = os.path.join(out_dir, _CLI_TMP_DIRNAME)
    if not os.path.isdir(tmp_dir):
        return
    cutoff = time.time() - max_age_hours * 3600
    for path in glob.glob(os.path.join(tmp_dir, "*")):
        try:
            if os.path.getmtime(path) < cutoff:
                os.remove(path)
        except OSError:
            pass
    try:
        os.rmdir(tmp_dir)  # remove it once empty; live files raise OSError and it stays
    except OSError:
        pass


def run_cli(args):
    """CLI mode: transcribe the audio or video file directly."""
    config = load_config()
    logger = get_logger("cli", config.log_level)

    # Reclaim temp files left by an earlier crash (24-hour threshold, so files that a
    # bot running at the same time is still processing are not deleted)
    cleanup_stale_temp_files()

    logger.info(f"Input file: {args.input}")

    # Check the input and output paths before transcribing, so a long recording does
    # not finish only to find the output cannot be written
    if not os.path.isfile(args.input):
        logger.error(f"Input audio not found: {args.input}")
        sys.exit(1)

    if args.output:
        if os.path.abspath(args.output) == os.path.abspath(args.input):
            logger.error("The output path must differ from the input audio (it would overwrite the original recording)")
            sys.exit(1)
        output_dir = os.path.dirname(os.path.abspath(args.output))
        if not os.path.isdir(output_dir):
            logger.error(f"Output directory does not exist: {output_dir}")
            sys.exit(1)
        # Atomic-write temp files left in the output directory when the CLI was killed
        _cleanup_stale_cli_tmp(output_dir)

    # A video's audio track is extracted before the engine loads, so a silent video
    # fails fast. asrcli_ is outside the bot's asr_* sweep, so a bot
    # starting on the same host never deletes the track while it uploads
    source, track_dir = args.input, None
    try:
        if is_video_file(args.input):
            track_dir = tempfile.mkdtemp(prefix="asrcli_")
            try:
                source = extract_audio_track(args.input, output_dir=track_dir)
            except NoAudioTrackError as e:
                logger.error(f"No usable audio track in the video ({e}): {args.input}")
                sys.exit(1)

        # Load the model
        logger.info(f"ASR engine: {config.asr_engine}")
        logger.info(_ENGINE_LOADING[config.asr_engine])
        model = load_model(config)

        # Transcribe
        result = transcribe_file(model, source, config)
    finally:
        # The track is only needed for the transcription; Ctrl-C lands here too
        if track_dir:
            shutil.rmtree(track_dir, ignore_errors=True)

    # Partial damage from the extraction or the transcription: one warning for both. The
    # transcript marks the positions itself when they are known
    extraction_damage = getattr(source, "damage", "")
    if extraction_damage or result.audio_damaged:
        logger.warning(
            "The audio is partly damaged; the transcript may miss a part"
            + (f" (audio track extraction: {extraction_damage})" if extraction_damage else "")
        )

    if not result.text.strip() and not (result.formatted_text or "").strip():
        logger.warning("No speech detected")
        sys.exit(1)

    # Prepare the output text
    output_text = result.formatted_text or result.text

    # Output: write a temp file in the same directory and rename it only on success,
    # so a failure or kill mid-write leaves no half transcript that looks complete,
    # and an existing file is not emptied
    if args.output:
        tmp_out = None
        tmp_dir = None
        try:
            out_dir = os.path.dirname(os.path.abspath(args.output))
            tmp_dir = os.path.join(out_dir, _CLI_TMP_DIRNAME)
            os.makedirs(tmp_dir, exist_ok=True)
            fd, tmp_out = tempfile.mkstemp(dir=tmp_dir, prefix="transcript_")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(output_text)
                if not output_text.endswith("\n"):
                    f.write("\n")
            os.replace(tmp_out, args.output)
            tmp_out = None
            logger.info(f"Transcript saved to {args.output} ({len(output_text)} characters)")
        except OSError as e:
            # If writing fails, print to the terminal instead so the transcript is kept
            logger.error(f"Writing {args.output} failed ({e}); printing to the terminal instead:")
            write_console_text(output_text)
            sys.exit(1)
        finally:
            if tmp_out and os.path.exists(tmp_out):
                os.remove(tmp_out)
            if tmp_dir:
                try:
                    os.rmdir(tmp_dir)  # remove it once empty
                except OSError:
                    pass
    else:
        write_console_text(output_text)


def run_bot():
    """Telegram Bot mode."""
    from src.telegram_bot import create_bot

    config = load_config()
    logger = get_logger("bot", config.log_level)

    logger.info("=" * 50)
    logger.info("Starting ASR Bot...")
    logger.info("=" * 50)

    # Check the Telegram token
    if not config.telegram_bot_token or config.telegram_bot_token == "your-telegram-bot-token-here":
        logger.error("Error: set a valid TELEGRAM_BOT_TOKEN in the .env file")
        sys.exit(1)

    # Show the settings
    engine_desc = {
        "modal": "MOSS-Transcribe-Diarize on a Modal GPU (modal_app.py)",
        "local": "MOSS-Transcribe-Diarize on this machine's NVIDIA GPU",
    }.get(config.asr_engine.lower(), "")
    logger.info(
        f"ASR engine: {config.asr_engine}"
        + (f" ({engine_desc})" if engine_desc else "")
    )
    logger.info(f"Timestamps enabled: {config.enable_timestamps}")

    # Load the model
    logger.info(_ENGINE_LOADING[config.asr_engine])
    model = load_model(config)

    # Start the bot
    logger.info("Starting the Telegram Bot...")
    app = create_bot(model, config)
    del model

    logger.info("✅ ASR Bot is ready, waiting for user messages...")
    app.run_polling(drop_pending_updates=True)


def main():
    # SIGTERM (`kill`, `docker stop`) ends the program the way Ctrl-C does: Python's
    # default action would skip every cleanup, leaving the local MOSS process and the
    # temp files behind and a submitted cloud job running. The bot's run_polling
    # installs its own handler once it starts
    signal.signal(signal.SIGTERM, signal.default_int_handler)

    parser = argparse.ArgumentParser(
        description="ASR speech-to-text tool (MOSS-Transcribe-Diarize, on a Modal GPU or a local NVIDIA GPU)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # CLI mode: transcribe an audio file and print it to the terminal
  python3 main.py --input meeting.m4a

  # CLI mode: transcribe an audio file and save it to a file
  python3 main.py --input meeting.m4a --output transcript.txt

  # CLI mode: transcribe a video (its audio track is extracted locally first)
  python3 main.py --input IMG_0001.mov

  # Telegram Bot mode (set TELEGRAM_BOT_TOKEN in .env first)
  python3 main.py -b
        """,
    )

    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--input", "-i",
        type=str,
        help="Input audio or video file path (m4a/mp3/ogg/wav/flac, mov/mp4, etc.)",
    )
    group.add_argument(
        "--bot", "-b",
        action="store_true",
        help="Start Telegram Bot mode (the default)",
    )

    parser.add_argument(
        "--output", "-o",
        type=str,
        default=None,
        help="Output transcript file path (CLI mode only; prints to the terminal when omitted)",
    )

    args = parser.parse_args()

    if args.input:
        run_cli(args)
    else:
        run_bot()


if __name__ == "__main__":
    main()
