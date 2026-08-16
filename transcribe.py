#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
transcribe.py -- 会議音声を文字起こしして transcripts/ に Markdown で保存します。

使い方:
    python transcribe.py 会議.mp3
    python transcribe.py --selftest      # 音声なしで環境チェックだけ行う

要約・ToDo抽出はこのスクリプトでは行いません。
生成された transcripts/*.md を Claude Code の /minutes コマンドで読ませてください。
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------------------
# 設定（ここを変えれば挙動が変わります）
# ---------------------------------------------------------------------------

MODEL_SIZE = "medium"          # AIモデルの大きさ。精度と速度のバランス重視
LANGUAGE = "ja"                # 日本語に固定（自動判定させない＝誤判定を防ぐ）
BEAM_SIZE = 5                  # 候補をいくつ比べるか。大きいほど精度↑・速度↓
OUTPUT_DIR = Path("transcripts")

# 対応する拡張子。ffmpeg が読める形式なら実際はもっと通りますが、
# 想定外のファイルを間違って渡したときに気付けるよう明示的に絞っています。
SUPPORTED_SUFFIXES = {".mp3", ".m4a", ".wav", ".mp4"}


# ---------------------------------------------------------------------------
# 画面表示まわりの小道具
# ---------------------------------------------------------------------------

def setup_console() -> None:
    """Windows のコマンドプロンプトでも日本語が化けないようにします。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            # 古い環境やリダイレクト時は何もしない（表示が多少崩れるだけ）
            pass


def info(message: str) -> None:
    print(message, flush=True)


def fail(cause: str, next_step: str) -> None:
    """エラーを「原因」と「次にやること」の2点セットで表示して終了します。"""
    print("", file=sys.stderr, flush=True)
    print("=" * 60, file=sys.stderr)
    print("[エラー] 処理を中断しました。", file=sys.stderr)
    print(f"  原因      : {cause}", file=sys.stderr)
    print(f"  次にやること: {next_step}", file=sys.stderr)
    print("=" * 60, file=sys.stderr, flush=True)
    sys.exit(1)


def rescue_note(partial_path: Path, lines: list[str]) -> str:
    """途中まで文字起こしできていれば、その保存先を案内する文言を返します。"""
    if lines and partial_path.exists():
        return f"\n              （ここまでの{len(lines)}行は {partial_path} に残しています）"
    return ""


def format_hms(seconds: float) -> str:
    """秒数を 00:03:21 の形にします。"""
    seconds = max(0, int(round(seconds)))
    h, rest = divmod(seconds, 3600)
    m, s = divmod(rest, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


# ---------------------------------------------------------------------------
# 音声の長さを調べる（ffprobe = ffmpeg 付属の情報取得ツール）
# ---------------------------------------------------------------------------

def probe_duration(audio_path: Path) -> float | None:
    """音声の長さを秒で返します。調べられなければ None。"""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    try:
        result = subprocess.run(
            [
                ffprobe, "-v", "error",
                "-show_entries", "format=duration",
                "-of", "default=noprint_wrappers=1:nokey=1",
                str(audio_path),
            ],
            capture_output=True,
            text=True,
            timeout=60,
        )
    except (subprocess.SubprocessError, OSError):
        return None
    if result.returncode != 0:
        return None
    try:
        duration = float(result.stdout.strip())
    except ValueError:
        return None
    return duration if duration > 0 else None


# ---------------------------------------------------------------------------
# モデルの読み込み（CUDA が使えれば自動で切り替え）
# ---------------------------------------------------------------------------

def load_model():
    """
    faster-whisper のモデルを読み込みます。
    まず CUDA（NVIDIA製グラフィックボードを計算に使う仕組み）を試し、
    ダメなら CPU にそのまま切り替えます。戻り値は (モデル, 使ったデバイス名)。
    """
    try:
        from faster_whisper import WhisperModel
    except ImportError:
        fail(
            "文字起こしAI「faster-whisper」がインストールされていません。",
            "この画面で次のコマンドを実行してください: pip install -r requirements.txt",
        )

    info(f"AIモデル({MODEL_SIZE})を読み込んでいます...")
    info("  ※初回だけ約1.5GBのダウンロードが走ります（5〜15分ほど）。2回目以降は数秒です。")

    # 1) まず GPU を試す
    try:
        model = WhisperModel(MODEL_SIZE, device="cuda", compute_type="float16")
        info("  → GPU(CUDA)を使います。処理が速く終わります。")
        return model, "cuda / float16"
    except Exception:
        # GPUが無い・ドライバが古い等はすべてここに来ます。異常ではありません。
        pass

    # 2) GPU が使えなければ CPU
    try:
        model = WhisperModel(MODEL_SIZE, device="cpu", compute_type="int8")
        info("  → CPUを使います（GPUは見つかりませんでした）。")
        return model, "cpu / int8"
    except MemoryError:
        fail(
            "パソコンのメモリが足りず、AIモデルを読み込めませんでした。",
            "他のアプリ（ブラウザなど）を閉じてから、もう一度実行してください。",
        )
    except Exception as exc:
        message = str(exc)
        lowered = message.lower()

        # 会社のネットワーク制限でブロックされたケース
        if any(word in lowered for word in ("403", "407", "forbidden", "proxy authentication")):
            fail(
                f"AIモデルのダウンロードが、ネットワーク側でブロックされました。詳細: {message}",
                "社内ネットワークやセキュリティソフトが huggingface.co への接続を止めている可能性があります。\n"
                "               別のネットワーク（自宅Wi-Fiやテザリング）で1回だけ実行してモデルを取得するか、\n"
                "               社内の情報システム担当に huggingface.co の許可を依頼してください。",
            )

        # ネットが繋がっていない・不安定なケース
        if any(word in lowered for word in (
            "connection", "network", "timeout", "timed out", "resolve", "ssl",
            "certificate", "max retries", "unreachable", "getaddrinfo",
            "connectionerror", "httperror", "502", "503", "504",
        )):
            fail(
                "AIモデルのダウンロードに失敗しました（インターネットに繋がっていない可能性）。"
                f" 詳細: {message}",
                "インターネット接続を確認してから、もう一度実行してください。"
                "（初回だけネットが必要です。2回目以降はオフラインでも動きます）",
            )

        # ディスクの空き不足
        if any(word in lowered for word in ("no space", "disk full", "errno 28")):
            fail(
                f"ディスクの空き容量が足りず、AIモデルを保存できませんでした。詳細: {message}",
                "Cドライブの空き容量を2GB以上確保してから、もう一度実行してください。",
            )

        fail(
            f"AIモデルの読み込みに失敗しました。詳細: {type(exc).__name__}: {message}",
            "インターネット接続を確認したうえで、もう一度実行してください。\n"
            "               それでも直らない場合は、この画面の文字をそのままコピーして相談してください。",
        )


# ---------------------------------------------------------------------------
# 進捗表示
# ---------------------------------------------------------------------------

def show_progress(done_seconds: float, total_seconds: float | None, elapsed: float) -> None:
    """「◯% 完了 / 残り推定◯分」を同じ行に上書き表示します。"""
    if total_seconds and total_seconds > 0:
        ratio = min(done_seconds / total_seconds, 1.0)
        percent = int(ratio * 100)
        if ratio > 0.01 and elapsed > 0:
            remaining = elapsed / ratio - elapsed
            remain_text = f"残り推定 {remaining / 60:.1f}分"
        else:
            remain_text = "残り推定 計算中"
        bar_filled = int(ratio * 20)
        bar = "#" * bar_filled + "-" * (20 - bar_filled)
        line = f"  [{bar}] {percent:3d}% 完了 / {remain_text}   "
    else:
        # 長さが分からない場合は、どこまで進んだかだけ出します
        line = f"  {format_hms(done_seconds)} まで処理済み / 経過 {elapsed / 60:.1f}分   "
    sys.stdout.write("\r" + line)
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# 入力チェック
# ---------------------------------------------------------------------------

def validate_audio(audio_path: Path) -> None:
    if not audio_path.exists():
        fail(
            f"指定された音声ファイルが見つかりません: {audio_path}",
            "ファイル名のつづりを確認するか、音声ファイルをこのフォルダに置いてから、"
            f"もう一度 python transcribe.py {audio_path.name} と実行してください。",
        )
    if audio_path.is_dir():
        fail(
            f"フォルダが指定されています（ファイルを指定してください）: {audio_path}",
            "フォルダの中にある音声ファイルそのものを指定してください。",
        )
    if audio_path.stat().st_size == 0:
        fail(
            f"音声ファイルの中身が空です（0バイト）: {audio_path.name}",
            "録音が正しく保存されているか確認し、別のファイルで試してください。",
        )
    if audio_path.suffix.lower() not in SUPPORTED_SUFFIXES:
        supported = " / ".join(sorted(SUPPORTED_SUFFIXES))
        fail(
            f"対応していない形式です: {audio_path.suffix or '(拡張子なし)'}",
            f"対応形式は {supported} です。別の形式の場合は、"
            f"ffmpeg -i 元ファイル 変換後.mp3 で mp3 に変換してから実行してください。",
        )
    if not shutil.which("ffmpeg"):
        fail(
            "音声を読み込むための「ffmpeg」が見つかりません。",
            "ffmpeg をインストールし、パソコンを再起動してから実行してください。"
            "（インストール済みの場合は、いったんPCを再起動すると認識されることがあります）",
        )


def build_output_path(audio_path: Path) -> Path:
    """transcripts/YYYY-MM-DD_HHmm_<元ファイル名>.md を組み立てます。"""
    stamp = datetime.now().strftime("%Y-%m-%d_%H%M")
    # ファイル名に使えない文字を置き換えて、保存に失敗しないようにします
    safe_stem = "".join("_" if ch in '\\/:*?"<>|' else ch for ch in audio_path.stem).strip()
    if not safe_stem:
        safe_stem = "audio"
    return OUTPUT_DIR / f"{stamp}_{safe_stem}.md"


# ---------------------------------------------------------------------------
# 本体
# ---------------------------------------------------------------------------

def transcribe(audio_path: Path) -> Path:
    validate_audio(audio_path)

    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        fail(
            f"保存用フォルダ「{OUTPUT_DIR}」を作れませんでした。詳細: {exc}",
            "このフォルダの書き込み権限を確認するか、別の場所に作業フォルダを移してください。",
        )

    output_path = build_output_path(audio_path)
    partial_path = output_path.with_suffix(".partial.md")

    duration = probe_duration(audio_path)
    info("")
    info(f"対象ファイル: {audio_path.name}")
    if duration:
        info(f"音声の長さ  : {format_hms(duration)}")
    else:
        info("音声の長さ  : 取得できませんでした（進捗は経過時間で表示します）")
    info("")

    model, device_label = load_model()

    info("")
    info("文字起こしを開始します。終わるまでこの画面は閉じないでください。")

    started = time.time()
    lines: list[str] = []
    last_end = 0.0

    try:
        segments, transcribe_info = model.transcribe(
            str(audio_path),
            language=LANGUAGE,
            beam_size=BEAM_SIZE,
            # 無音部分を飛ばす設定。速度が上がり、無音での誤認識も減ります。
            vad_filter=True,
            vad_parameters={"min_silence_duration_ms": 500},
        )

        # ffprobe で長さが取れなかった場合は、AI側が算出した長さを使います
        if not duration:
            duration = getattr(transcribe_info, "duration", None)

        with partial_path.open("w", encoding="utf-8") as partial_file:
            for segment in segments:
                text = segment.text.strip()
                if not text:
                    continue
                line = f"[{format_hms(segment.start)}] {text}"
                lines.append(line)
                partial_file.write(line + "\n")
                partial_file.flush()
                last_end = segment.end
                show_progress(last_end, duration, time.time() - started)

        # 最後に 100% を表示してから改行
        show_progress(duration or last_end, duration, time.time() - started)
        sys.stdout.write("\n")
        sys.stdout.flush()

    except KeyboardInterrupt:
        sys.stdout.write("\n")
        info("")
        info(f"中断しました。ここまでの結果は {partial_path} に残しています。")
        sys.exit(130)

    except MemoryError:
        fail(
            "処理中にパソコンのメモリが足りなくなりました。"
            + rescue_note(partial_path, lines),
            "他のアプリを閉じてから再実行するか、音声を分割してから実行してください。\n"
            "               （例: ffmpeg -i 会議.mp3 -f segment -segment_time 900 -c copy 分割_%02d.mp3）",
        )

    except FileNotFoundError as exc:
        fail(
            f"音声の読み込みに必要なファイルが見つかりませんでした。詳細: {exc}"
            + rescue_note(partial_path, lines),
            "ffmpeg が正しくインストールされているか確認し、パソコンを再起動してください。",
        )

    except Exception as exc:
        fail(
            f"文字起こし中に想定外のエラーが発生しました。詳細: {type(exc).__name__}: {exc}"
            + rescue_note(partial_path, lines),
            "音声ファイルが壊れていないか（普通に再生できるか）確認してください。\n"
            "               再生できる場合は、この画面の文字をそのままコピーして相談してください。",
        )

    elapsed = time.time() - started

    if not lines:
        # 中身が空の途中経過ファイルは残しても意味がないので消します
        try:
            partial_path.unlink(missing_ok=True)
        except OSError:
            pass
        fail(
            "音声から文字を1つも取り出せませんでした（無音、または音量が極端に小さい可能性）。",
            "音声ファイルを再生して声が聞こえるか確認してください。\n"
            "               聞こえる場合は、録音の音量を上げて録り直すと改善することがあります。",
        )

    # 出力ファイルを組み立てて保存
    header = [f"# 文字起こし: {audio_path.name}"]
    if duration:
        speed = elapsed / duration if duration else 0
        header.append(
            f"音声の長さ: {format_hms(duration)} / 処理所要時間: {format_hms(elapsed)}"
            f"（実時間の{speed:.2f}倍・{device_label}）"
        )
    else:
        header.append(
            f"音声の長さ: 不明 / 処理所要時間: {format_hms(elapsed)}（{device_label}）"
        )

    try:
        output_path.write_text("\n".join(header) + "\n\n" + "\n".join(lines) + "\n", encoding="utf-8")
    except OSError as exc:
        fail(
            f"文字起こし結果の保存に失敗しました。詳細: {exc}"
            + rescue_note(partial_path, lines),
            "保存先フォルダの空き容量と書き込み権限を確認してください。",
        )

    # 保存が成功して初めて、途中経過ファイルを片付けます
    try:
        partial_path.unlink(missing_ok=True)
    except OSError:
        pass

    info("")
    info("=" * 60)
    info("文字起こしが完了しました。")
    info(f"  保存先    : {output_path}")
    info(f"  行数      : {len(lines)} 行")
    info(f"  所要時間  : {format_hms(elapsed)}")
    info("")
    info("次にやること: Claude Code を開いて、次のように打ってください。")
    info(f"  /minutes {output_path.name}")
    info("=" * 60)

    return output_path


# ---------------------------------------------------------------------------
# 自己診断（音声なしで環境を確認する）
# ---------------------------------------------------------------------------

def selftest() -> int:
    info("環境チェックを行います（音声ファイルは不要です）。")
    info("")
    problems: list[str] = []

    def check(label: str, ok: bool, detail: str, howto: str = "") -> None:
        mark = "○" if ok else "×"
        info(f"  {mark} {label}: {detail}")
        if not ok and howto:
            problems.append(f"{label} → {howto}")

    # Python のバージョン
    version = sys.version_info
    check(
        "Python",
        version >= (3, 9),
        f"{version.major}.{version.minor}.{version.micro}",
        "Python 3.9 以上をインストールしてください。",
    )

    # ffmpeg / ffprobe
    ffmpeg = shutil.which("ffmpeg")
    check(
        "ffmpeg",
        bool(ffmpeg),
        ffmpeg or "見つかりません",
        "ffmpeg をインストールし、パソコンを再起動してください。",
    )
    ffprobe = shutil.which("ffprobe")
    check(
        "ffprobe",
        bool(ffprobe),
        ffprobe or "見つかりません（進捗の％表示ができないだけで、動作はします）",
        "通常は ffmpeg と一緒に入ります。ffmpeg を入れ直してください。",
    )

    # faster-whisper
    try:
        import faster_whisper  # noqa: F401
        fw_version = getattr(faster_whisper, "__version__", "バージョン不明")
        check("faster-whisper", True, f"導入済み ({fw_version})")
    except ImportError:
        check(
            "faster-whisper",
            False,
            "未インストール",
            "pip install -r requirements.txt を実行してください。",
        )

    # 出力フォルダに書き込めるか
    try:
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        probe_file = OUTPUT_DIR / ".write_test"
        probe_file.write_text("ok", encoding="utf-8")
        probe_file.unlink()
        check("保存先フォルダ", True, f"{OUTPUT_DIR.resolve()} に書き込めます")
    except OSError as exc:
        check(
            "保存先フォルダ",
            False,
            f"書き込めません ({exc})",
            "作業フォルダを、書き込み権限のある場所（例: ドキュメント配下）に移してください。",
        )

    info("")
    if problems:
        info("=" * 60)
        info("次にやること:")
        for item in problems:
            info(f"  - {item}")
        info("=" * 60)
        return 1

    info("=" * 60)
    info("すべて問題ありません。音声ファイルを指定して実行できます。")
    info("  例: python transcribe.py 会議.mp3")
    info("=" * 60)
    return 0


# ---------------------------------------------------------------------------

def main() -> None:
    setup_console()

    parser = argparse.ArgumentParser(
        description="会議音声を文字起こしして transcripts/ に保存します。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="例:\n"
               "  python transcribe.py 会議.mp3\n"
               "  python transcribe.py --selftest",
    )
    parser.add_argument(
        "audio",
        nargs="?",
        help="音声ファイルのパス（mp3 / m4a / wav / mp4）",
    )
    parser.add_argument(
        "--selftest",
        action="store_true",
        help="音声なしで、必要なソフトが揃っているかだけ確認します",
    )
    args = parser.parse_args()

    if args.selftest:
        sys.exit(selftest())

    if not args.audio:
        fail(
            "音声ファイルが指定されていません。",
            "音声ファイル名を付けて実行してください。例: python transcribe.py 会議.mp3\n"
            "               環境の確認だけしたい場合は: python transcribe.py --selftest",
        )

    transcribe(Path(args.audio))


if __name__ == "__main__":
    main()
