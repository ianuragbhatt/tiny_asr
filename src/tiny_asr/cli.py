"""stt: local speech to text with TinyASR."""

import argparse
import json
import shutil
import sys
import time

from .audio import microphone, read_file
from .conversation import Conversation, merge_neighbours, split_speech
from .engine import RATE, Recognizer, join_words
from .models import PACK_FOR, pack_for

DEFAULT_LANGS = "hi,en,ar"


def language_list(text: str) -> list[str]:
    langs = text.split(",")
    try:
        for lang in langs:
            pack_for(lang)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None
    return langs


def speech_pieces(chunks, conversation: Conversation, speakers: bool, live: bool):
    """Pieces of speech with their language, and their speaker when asked."""
    if not speakers:
        return conversation.label(split_speech(chunks))
    from .speakers import SpeakerTracker  # imported here because it is slow to load

    tracker = SpeakerTracker(live)
    return conversation.label(tracker.split(split_speech(tracker.listen(chunks))))


def heading(lang: str, speaker: int | None) -> str:
    return f"Speaker {speaker} [{lang}]" if speaker else f"[{lang}]"


def transcribe_files(args) -> None:
    whole = len(args.lang) == 1 and not args.speakers
    if whole:
        recognizer = Recognizer(args.lang[0], args.threads)
    else:
        conversation = Conversation(args.lang, args.threads)

    for path in args.files:
        pcm = read_file(path)
        started = time.perf_counter()
        if whole:
            parts = [{"lang": args.lang[0], "speaker": None, "words": recognizer.transcribe(pcm, args.beam)}]
        else:
            pieces = merge_neighbours(speech_pieces([pcm], conversation, args.speakers, live=False), pcm)
            parts = [
                {"lang": p.lang, "speaker": p.speaker, "words": conversation.transcribe(p, args.beam)} for p in pieces
            ]
        took, length = time.perf_counter() - started, len(pcm) / RATE

        for part in parts:
            part["text"] = join_words(part["words"])
        parts = [part for part in parts if part["text"]]
        if args.json:
            print(json.dumps({"file": path, "parts": parts}, ensure_ascii=False))
        else:
            for part in parts:
                print(part["text"] if whole else f"{heading(part['lang'], part['speaker'])} {part['text']}")
        print(f"{path}: {length:.1f}s of audio in {took:.2f}s ({length / took:.0f}x realtime)", file=sys.stderr)


def show_live(events) -> None:
    """Final text goes to stdout. The draft of the open sentence is redrawn in place on a terminal."""

    def draw(text: str) -> None:
        if sys.stderr.isatty():
            width = shutil.get_terminal_size().columns - 1
            print(f"\r\033[K\033[2m{text[-width:]}\033[0m", end="", file=sys.stderr, flush=True)

    for event in events:
        if event["type"] == "partial":
            draw(join_words(event["open"] + event["tail"]))
        elif event["type"] == "commit" and event["words"]:
            draw("")
            print(join_words(event["words"]), flush=True)


def live(args) -> None:
    if len(args.lang) == 1 and not args.speakers:
        recognizer = Recognizer(args.lang[0], args.threads, paragraphs=False)
        print("Listening. Press Ctrl+C to stop.", file=sys.stderr)
        show_live(recognizer.stream(microphone()))
        return

    conversation = Conversation(args.lang, args.threads)
    print(f"Listening for {', '.join(args.lang)}. Text appears at each pause. Press Ctrl+C to stop.", file=sys.stderr)
    for piece in speech_pieces(microphone(), conversation, args.speakers, live=True):
        if text := join_words(conversation.transcribe(piece)):
            print(f"{heading(piece.lang, piece.speaker)} {text}", flush=True)


def list_languages(_args) -> None:
    for lang in sorted(PACK_FOR):
        print(f"{lang}\t{PACK_FOR[lang]}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="stt", description=__doc__)
    commands = parser.add_subparsers(required=True)

    file = commands.add_parser("file", help="transcribe audio or video files")
    file.add_argument("files", nargs="+")
    file.add_argument("--beam", type=int, default=4, help="1 is fastest, 4 is the default")
    file.add_argument("--json", action="store_true", help="print words with timestamps, one JSON object per file")
    file.set_defaults(run=transcribe_files)

    mic = commands.add_parser("mic", help="transcribe the microphone live")
    mic.set_defaults(run=live)

    langs = commands.add_parser("langs", help="list languages and the model pack each one uses")
    langs.set_defaults(run=list_languages)

    for command in (file, mic):
        command.add_argument(
            "-l",
            "--lang",
            type=language_list,
            default=DEFAULT_LANGS,
            help=f"one language code, or several with commas for a mixed conversation (default {DEFAULT_LANGS})",
        )
        command.add_argument("-s", "--speakers", action="store_true", help="tell speakers apart (up to eight)")
        command.add_argument("-t", "--threads", type=int, default=4)

    args = parser.parse_args()
    try:
        args.run(args)
    except RuntimeError as error:
        sys.exit(f"stt: {error}")
