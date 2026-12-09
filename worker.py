import collections
import json
from pathlib import Path
import re
import subprocess
import sys
import traceback

import numpy as np

RATE = 16000
FORMATS = "mp3,wav,flac,mov,aac,caf,aiff,ogg"
INPUT_OPTIONS = ["-protocol_whitelist", "file,pipe", "-format_whitelist", FORMATS]


def save(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False))
    temporary.replace(path)


def decode(directory, progress):
    source = str(directory / "input")
    probe = subprocess.run(
        ["ffprobe", "-v", "error", *INPUT_OPTIONS, "-select_streams", "a:0", "-show_entries",
         "stream=codec_name,duration:format=duration,format_name", "-of", "json", source],
        capture_output=True, text=True,
    )
    if probe.returncode:
        raise ValueError("FFprobe не прочитал контейнер. Проверьте формат и целостность записи.")
    info = json.loads(probe.stdout)
    if not info.get("streams"):
        raise ValueError("В файле нет звуковой дорожки.")
    stream = info["streams"][0]
    duration = info["format"].get("duration", "N/A")
    length = float(duration) if duration != "N/A" else 0
    progress("decode", 0 if length > 0 else None)
    audio = ["-map", "0:a:0", "-map_metadata", "-1", "-af", "aresample=async=1:first_pts=0"]
    with (directory / "ffmpeg.log").open("w+") as log:
        command = [
            "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-progress", "pipe:1", "-copyts",
            "-start_at_zero", *INPUT_OPTIONS, "-i", source,
            *audio, "-ac", "1", "-ar", str(RATE), "-c:a", "pcm_s16le", "-f", "s16le", str(directory / "pcm"),
            *audio, "-ac", "2", "-ar", "44100", "-c:a", "libmp3lame", "-b:a", "96k",
            str(directory / "audio.mp3"),
        ]
        with subprocess.Popen(command, stdout=subprocess.PIPE, stderr=log, text=True) as process:
            for line in process.stdout:
                if line.startswith("out_time_us=") and length > 0 and line.strip() != "out_time_us=N/A":
                    progress("decode", max(0, min(0.99, int(line.split("=")[1]) / 1e6 / length)))
            if process.wait():
                log.seek(0)
                detail = log.read(500).strip().replace(source, "файл")
                raise ValueError(f"FFmpeg не смог декодировать дорожку ({stream.get('codec_name', 'неизвестный кодек')}). {detail}")
    (directory / "input").unlink()
    (directory / "ffmpeg.log").unlink()
    return info["format"]["format_name"], stream.get("codec_name")


def windows(source, total, step, context):
    for start in range(0, total, step * RATE):
        end = min(total, start + step * RATE)
        left = max(0, start - context * RATE)
        right = min(total, end + context * RATE)
        source.seek(left * 2)
        pcm = np.frombuffer(source.read((right - left) * 2), dtype="<i2")
        yield start / RATE, end / RATE, left / RATE, pcm.astype(np.float32) / 32768


def shared_time(first, second):
    seconds = 0.0
    i = j = 0
    while i < len(first) and j < len(second):
        a, b = first[i]
        c, d = second[j]
        seconds += max(0, min(b, d) - max(a, c))
        if b < d:
            i += 1
        else:
            j += 1
    return seconds


def exclusive_parts(turns, others):
    blocked = sorted(others)
    for start, end in turns:
        for a, b in blocked:
            if b <= start:
                continue
            if a >= end:
                break
            if a > start:
                yield start, a
            start = max(start, b)
            if start >= end:
                break
        if start < end:
            yield start, end


def embedding_for(extractor, pcm, left, turns):
    stream = extractor.create_stream()
    remaining = 20 * RATE
    for start, end in sorted(turns, key=lambda turn: turn[1] - turn[0], reverse=True):
        a, b = (max(0, round((time - left) * RATE)) for time in (start, end))
        if b - a < RATE // 3:
            continue
        piece = pcm[a:min(b, a + remaining)]
        stream.accept_waveform(RATE, piece)
        remaining -= len(piece)
        if remaining <= 0:
            break
    seconds = 20 - remaining / RATE
    if seconds < 0.75:
        return None, seconds
    stream.input_finished()
    if not extractor.is_ready(stream):
        return None, seconds
    vector = np.array(extractor.compute(stream))
    norm = np.linalg.norm(vector)
    return (vector / norm if norm else None), seconds


class VoiceTrack:
    def __init__(self, window, core, clean, vector, seconds):
        self.window, self.core, self.clean = window, core, clean
        self.vector, self.seconds = vector, seconds
        self.group = None


class VoiceGroup:
    def __init__(self):
        self.members = []
        self.evidence = 0
        self.centroid = None
        self.vector_sum = None
        self.by_window = collections.defaultdict(list)

    def add(self, track):
        self.members.append(track)
        track.group = self
        self.evidence += track.seconds
        turns = self.by_window[track.window]
        turns.extend(track.core)
        turns.sort()
        if track.vector is not None:
            weighted = track.vector * min(track.seconds, 12)
            self.vector_sum = weighted if self.vector_sum is None else self.vector_sum + weighted
            norm = np.linalg.norm(self.vector_sum)
            self.centroid = self.vector_sum / norm if norm else None

    def conflicts(self, other):
        return any(shared_time(self.by_window[window], other.by_window[window]) > 0.5
                   for window in self.by_window.keys() & other.by_window.keys())


def link_windows(previous, current, boundary):
    def head(track):
        return [(max(a, boundary - 8), min(b, boundary + 8))
                for a, b in track.clean if b > boundary - 8 and a < boundary + 8]

    pairs = []
    for old in previous:
        before = head(old)
        for new in current:
            after = head(new)
            common = shared_time(before, after)
            shorter = min(sum(b - a for a, b in turns) for turns in (before, after))
            if common < 1 or common < shorter * 0.65:
                continue
            if old.vector is not None and new.vector is not None and old.vector @ new.vector < 0.25:
                continue
            pairs.append((common, old, new))
    used = set()
    for _, old, new in sorted(pairs, key=lambda pair: pair[0], reverse=True):
        if old in used or new.group:
            continue
        group = old.group
        if group is None:
            group = VoiceGroup()
            group.add(old)
        group.add(new)
        used.add(old)


def voice_timeline(groups, duration):
    # Reconcile the whole recording, seeding matches with its clearest voices.
    minimum = min(6, max(1.5, duration / 10))
    accepted = []
    for group in sorted(groups, key=lambda item: item.evidence, reverse=True):
        best = max(
            ((float(group.centroid @ known.centroid), index) for index, known in enumerate(accepted)
             if group.centroid is not None and known.centroid is not None and not known.conflicts(group)),
            default=None,
        )
        strong = group.evidence >= minimum or (
            len(group.members) > 1 and group.evidence >= min(4, minimum)
        )
        threshold = 0.50 if strong else 0.39
        if best and best[0] >= threshold:
            known = accepted[best[1]]
            for track in group.members:
                known.add(track)
        elif strong:
            accepted.append(group)
    accepted.sort(key=lambda group: min(turn[0] for track in group.members for turn in track.core))
    return sorted((start, end, speaker)
                  for speaker, group in enumerate(accepted, 1)
                  for track in group.members for start, end in track.core)


def diarize(source, total, models, progress):
    import sherpa_onnx as sherpa

    paths = models / "diarization"
    segmentation, embedding = paths / "segmentation.onnx", paths / "embedding.onnx"
    if not (segmentation.is_file() and embedding.is_file()):
        raise ValueError("Файлы модели отсутствуют. Настройте диаризацию по README.")
    embedding_config = sherpa.SpeakerEmbeddingExtractorConfig(model=str(embedding), num_threads=2)
    config = sherpa.OfflineSpeakerDiarizationConfig(
        segmentation=sherpa.OfflineSpeakerSegmentationModelConfig(
            pyannote=sherpa.OfflineSpeakerSegmentationPyannoteModelConfig(model=str(segmentation)),
            num_threads=2,
        ),
        embedding=embedding_config,
        clustering=sherpa.FastClusteringConfig(num_clusters=-1, threshold=0.55),
        min_duration_on=0.25, min_duration_off=0.35,
    )
    if not config.validate():
        raise ValueError("Некорректная конфигурация модели.")
    model = sherpa.OfflineSpeakerDiarization(config)
    extractor = sherpa.SpeakerEmbeddingExtractor(embedding_config)
    previous, tracks = [], []
    for index, (start, end, left, pcm) in enumerate(windows(source, total, 90, 8)):
        progress("speakers", start * RATE / total)
        if not len(pcm) or np.max(np.abs(pcm)) < 0.00025:
            previous = []
            continue
        local = collections.defaultdict(list)
        for turn in model.process(pcm).sort_by_start_time():
            local[turn.speaker].append((turn.start + left, turn.end + left))
        current = []
        for label, turns in local.items():
            core = [(max(a, start), min(b, end)) for a, b in turns if b > start and a < end]
            if not core:
                continue
            others = [turn for voice, spans in local.items() if voice != label for turn in spans]
            clean = list(exclusive_parts(turns, others))
            vector, seconds = embedding_for(extractor, pcm, left, clean)
            # Context helps identify a voice, but each second counts as evidence only once.
            core_seconds = sum(max(0, min(b, end) - max(a, start)) for a, b in clean)
            seconds = min(seconds, core_seconds)
            current.append(VoiceTrack(index, core, clean, vector, seconds))
        link_windows(previous, current, start)
        previous = current
        tracks.extend(current)
    for track in tracks:
        if track.group is None:
            VoiceGroup().add(track)
    groups = list(dict.fromkeys(track.group for track in tracks))
    return voice_timeline(groups, total / RATE)


def midpoint(word):
    return (word[0] + word[1]) / 2


def stitch(previous, current, boundary):
    # Anchor both windows on the same word in the overlap when timing and spelling agree.
    def key(word):
        return re.sub(r"[^\w]", "", word[2].casefold())

    matches = [
        (abs(midpoint(a) - boundary) + abs(midpoint(a) - midpoint(b)), i, j)
        for i, a in enumerate(previous) if abs(midpoint(a) - boundary) < 1.8
        for j, b in enumerate(current)
        if abs(midpoint(a) - midpoint(b)) < 0.35 and key(a) and key(a) == key(b)
    ]
    if matches:
        _, i, j = min(matches)
        return previous[:i + 1], current[j + 1:]
    return ([w for w in previous if midpoint(w) < boundary],
            [w for w in current if midpoint(w) >= boundary])


def transcribe(source, total, model, language, progress, languages):
    import mlx_whisper

    previous = []
    for start, end, left, pcm in windows(source, total, 24, 3):
        progress("transcribe", start * RATE / total)
        current = []
        if np.max(np.abs(pcm)) >= 0.00025:
            result = mlx_whisper.transcribe(
                pcm, path_or_hf_repo=str(model), language=None if language == "auto" else language,
                task="transcribe", word_timestamps=True, condition_on_previous_text=False,
            )
            for segment in result["segments"]:
                for word in segment.get("words", []):
                    a, b = word["start"] + left, min(total / RATE, word["end"] + left)
                    if b > a and word["word"].strip():
                        current.append((a, b, word["word"]))
            if current:
                languages[result["language"]] += 1
        emitted, previous = stitch(previous, current, start)
        yield from emitted
    yield from previous


def make_segments(words, tracks):
    segments = []
    active = []
    index = 0
    for start, end, word in words:
        while index < len(tracks) and tracks[index][0] < end:
            active.append(tracks[index])
            index += 1
        active = [track for track in active if track[1] > start]
        overlaps = [(min(end, b) - max(start, a), voice) for a, b, voice in active if a < end]
        speaker = max(overlaps)[1] if overlaps else None
        last = segments[-1] if segments else None
        if last:
            start = max(start, last["end"])
        if start >= end:
            continue
        if (last and speaker == last["speaker"] and start - last["end"] < 1.15
                and end - last["start"] <= 8 and len(last["text"]) + len(word) <= 135
                and not (last["text"].endswith((".", "!", "?")) and end - last["start"] > 3)):
            last["text"] += word
            last["end"] = end
        else:
            segments.append({"start": start, "end": end, "speaker": speaker, "text": word.lstrip()})
    return segments


def voice_samples(tracks):
    samples = collections.defaultdict(list)
    for start, end, voice in tracks:
        if len(samples[voice]) >= 3 or end - start < 0.8:
            continue
        for i in range(min(3 - len(samples[voice]), max(1, int((end - start) // 5)))):
            a = round(start + i * 5, 3)
            samples[voice].append({"start": a, "end": round(min(end, a + 4), 3)})
    return [{"id": voice, "samples": snippets} for voice, snippets in sorted(samples.items())]


def run(directory, models, language, use_speakers, progress):
    model = models / "whisper"
    if not (model / "config.json").is_file() or not any(
            (model / name).is_file() for name in ("weights.npz", "weights.safetensors")):
        raise ValueError("Whisper не установлен. Скачайте модель по инструкции в README.")
    progress("probe")
    container, codec = decode(directory, progress)
    total = (directory / "pcm").stat().st_size // 2
    if not total:
        raise ValueError("Дорожка не содержит звука.")
    tracks, warning = [], ""
    languages = collections.Counter()
    with (directory / "pcm").open("rb") as source:
        if use_speakers:
            progress("speakers")
            try:
                subprocess.run(
                    [sys.executable, __file__, str(directory), str(models), "diarize"], check=True,
                )
                track_file = directory / "tracks.json"
                tracks = json.loads(track_file.read_text())
                track_file.unlink()
                if not tracks:
                    warning = "Голоса не разделены: модель не нашла речевых интервалов."
            except Exception:
                warning = "Голоса не разделены: проверьте модели и установку sherpa-onnx по README."
                traceback.print_exc()
        segments = make_segments(transcribe(source, total, model, language, progress, languages), tracks)
    progress("finish")
    (directory / "pcm").unlink()
    samples = {item["id"]: item for item in voice_samples(tracks)}
    speaker_ids = {}
    for segment in segments:
        voice = segment["speaker"]
        if voice is not None:
            segment["speaker"] = speaker_ids.setdefault(voice, len(speaker_ids) + 1)
    voices = [{"id": number, "samples": samples.get(voice, {}).get("samples", [])}
              for voice, number in speaker_ids.items()]
    save(directory / "result.json", {
        "duration": total / RATE, "language": languages.most_common(1)[0][0] if languages else None,
        "container": container, "codec": codec, "warning": warning, "voices": voices,
        "segments": segments,
    })


if __name__ == "__main__":
    directory = Path(sys.argv[1])

    def progress(stage, fraction=None, message=None):
        save(directory / "status.json", {"stage": stage, "progress": fraction, "message": message})

    try:
        if sys.argv[3] == "diarize":
            path = directory / "pcm"
            with path.open("rb") as source:
                tracks = diarize(source, path.stat().st_size // 2, Path(sys.argv[2]), progress)
            save(directory / "tracks.json", tracks)
        else:
            run(directory, Path(sys.argv[2]), sys.argv[3], sys.argv[4] == "1", progress)
    except Exception as error:
        traceback.print_exc()
        if isinstance(error, FileNotFoundError):
            message = "Не найден FFmpeg, FFprobe или файл модели. Проверьте установку по README."
        elif isinstance(error, ValueError):
            message = str(error)
        else:
            message = "Ошибка обработки. Проверьте установку и подробности в терминале."
        progress("error", message=message)
        sys.exit(1)
