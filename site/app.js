const $ = id => document.getElementById(id);
const localURL = "http://127.0.0.1:8765";
const hosted = location.origin !== localURL;
const audio = $("audio");
const chunkSize = 4 * 1024 * 1024;
const names = new Map();
const labels = new Map();
let key = hosted ? "" : "local";
let file, job, result, resultName, controller, clipEnd;
let busy = false, connected = false;

const stages = {
  probe: "Проверка формата", decode: "Подготовка звука", speakers: "Разделение голосов",
  transcribe: "Распознавание речи", finish: "Сборка результата",
};

async function api(path, options = {}) {
  const request = await fetch(localURL + "/api/" + path, {
    ...options, credentials: "omit", redirect: "error", cache: "no-store",
    headers: {"X-Transcriber-Key": key, ...options.headers},
  });
  if (!request.ok) throw new Error((await request.json()).error);
  if (request.status !== 204) return request.json();
}

function controls() {
  $("start").disabled = busy || !connected || !file;
  for (const id of ["file", "language", "speakers", "connect", "key"]) $(id).disabled = busy;
  $("clear").hidden = !job && !busy;
  $("clear").textContent = busy ? "Отменить" : (result ? "Удалить результат" : "Удалить задачу");
}

async function connect() {
  try {
    if (hosted && $("key").value.trim()) key = $("key").value.trim();
    const status = await api("health");
    connected = status.ready;
    $("status").textContent = connected ? "Сервис подключён." : "Скачайте Whisper по инструкции в README.";
    if (hosted && connected) $("key").value = "";
    if (status.current && status.current.id !== job) {
      resetResult();
      const current = status.current;
      job = current.id;
      resultName = current.filename;
      if (current.stage === "done") {
        await showResult("jobs/" + job);
      } else if (current.stage === "upload") {
        $("status").textContent = "Передача ещё не завершена. Если исходная вкладка закрыта, удалите эту задачу и выберите файл снова.";
      } else if (current.stage === "error") {
        $("status").textContent = current.message;
      } else {
        busy = true;
        controller = new AbortController();
        const signal = controller.signal;
        controls();
        try {
          await followJob("jobs/" + job, signal);
        } catch (error) {
          if (!signal.aborted) $("status").textContent = error.message;
        } finally {
          await finishJob(signal);
        }
      }
    }
  } catch (error) {
    connected = false;
    $("status").textContent = error instanceof TypeError
      ? "Сервис недоступен. Запустите его, разрешите доступ к устройству в браузере или откройте интерфейс локально."
      : error.message;
  }
  controls();
}

function select(fileToUse) {
  if (busy || !fileToUse) return;
  file = fileToUse;
  $("filename").textContent = file.name + " · " + (file.size / 1048576).toFixed(1) + " МБ";
  controls();
}

async function showResult(route, signal) {
  result = await api(route + "/result", {signal});
  render(route);
  $("status").textContent = result.segments.length
    ? `Готово · ${stamp(result.duration)} · ${result.language ?? ""} · ${result.codec}`
    : "Готово. Речь не найдена.";
}

async function followJob(route, signal) {
  while (!signal.aborted) {
    const status = await api(route, {signal});
    if (status.stage === "error") throw new Error(status.message);
    if (status.stage === "done") return showResult(route, signal);
    showProgress(stages[status.stage] ?? "Обработка", status.progress);
    await new Promise(resolve => setTimeout(resolve, 600));
  }
}

function showProgress(stage, progress) {
  $("progress").hidden = false;
  if (Number.isFinite(progress)) $("progress").value = progress;
  else $("progress").removeAttribute("value");
  $("status").textContent = stage + (Number.isFinite(progress) ? " · " + Math.floor(progress * 100) + "%" : "");
}

function resetResult() {
  audio.pause();
  clipEnd = undefined;
  audio.removeAttribute("src");
  audio.load();
  $("result").hidden = true;
  $("exportStatus").textContent = "";
  names.clear();
  labels.clear();
  result = null;
}

async function removeJob() {
  if (job) await api("jobs/" + job, {method: "DELETE"});
  job = null;
  resetResult();
}

async function finishJob(signal, canCancel = true) {
  if (signal.aborted && canCancel) {
    try {
      await removeJob();
      $("status").textContent = "Обработка отменена. Временные файлы удалены.";
    } catch (error) { $("status").textContent = error.message; }
  }
  busy = false;
  $("progress").hidden = true;
  controls();
}

async function start() {
  if (busy) return;
  const recording = file;
  busy = true;
  controller = new AbortController();
  const signal = controller.signal;
  let created = false;
  controls();
  try {
    ({id: job} = await api("jobs", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({filename: recording.name, size: recording.size,
        language: $("language").value, speakers: $("speakers").checked}),
    }));
    created = true;
    resetResult();
    resultName = recording.name;
    const route = "jobs/" + job;
    let offset = 0;
    while (offset < recording.size) {
      showProgress("Передача на Mac", offset / recording.size);
      ({offset} = await api(route + "/upload", {
        method: "PUT", signal, body: recording.slice(offset, offset + chunkSize),
        headers: {"X-Upload-Offset": String(offset), "Content-Type": "application/octet-stream"},
      }));
    }
    await api(route + "/start", {method: "POST", signal});
    await followJob(route, signal);
  } catch (error) {
    if (!signal.aborted) {
      if (created) {
        try { await removeJob(); } catch { /* The same job can be cleared after reconnecting. */ }
      }
      $("status").textContent = error.message;
    }
  } finally {
    await finishJob(signal, created);
  }
}

function stamp(seconds, separator = "") {
  const ms = Math.round(seconds * 1000);
  const fields = [Math.floor(ms / 3600000), Math.floor(ms / 60000) % 60, Math.floor(ms / 1000) % 60];
  const clock = fields.map(value => String(value).padStart(2, "0")).join(":");
  return separator ? clock + separator + String(ms % 1000).padStart(3, "0") : clock;
}

function voiceName(id) {
  return id === null ? "" : names.get(id) || "Голос " + id;
}

function node(tag, value = "") {
  const element = document.createElement(tag);
  element.textContent = value;
  return element;
}

function button(label, action) {
  const element = node("button", label);
  element.type = "button";
  element.addEventListener("click", action);
  return element;
}

async function play(start, end) {
  try {
    clipEnd = end;
    audio.currentTime = start;
    await audio.play();
  } catch {
    $("warning").textContent = "Плеер не запустился. Проверьте соединение или откройте интерфейс локально.";
    $("warning").hidden = false;
  }
}

function render(route) {
  $("result").hidden = false;
  audio.src = localURL + "/api/" + route + "/audio";
  $("warning").textContent = result.warning;
  $("warning").hidden = !result.warning;
  const voices = result.voices.map(voice => {
    const row = node("div");
    row.className = "voice";
    const field = node("input");
    field.placeholder = voiceName(voice.id);
    field.setAttribute("aria-label", "Имя для «" + field.placeholder + "»");
    field.addEventListener("input", () => {
      names.set(voice.id, field.value.trim().replace(/\s+/g, " "));
      for (const label of labels.get(voice.id) ?? []) label.textContent = voiceName(voice.id);
    });
    row.append(field);
    for (const sample of voice.samples) {
      row.append(button("▶ " + stamp(sample.start), () => play(sample.start, sample.end)));
    }
    return row;
  });
  $("voices").replaceChildren(...voices);
  const transcript = document.createDocumentFragment();
  for (const segment of result.segments) {
    const row = node("div");
    row.className = "segment";
    const meta = node("div");
    const label = node("small", voiceName(segment.speaker));
    if (!labels.has(segment.speaker)) labels.set(segment.speaker, []);
    labels.get(segment.speaker).push(label);
    meta.append(button(stamp(segment.start), () => play(segment.start)), label);
    const field = node("textarea");
    field.rows = 2;
    field.value = segment.text;
    field.setAttribute("aria-label", "Текст на " + stamp(segment.start));
    field.addEventListener("input", () => { segment.text = field.value; });
    row.append(meta, field);
    transcript.append(row);
  }
  $("transcript").replaceChildren(transcript);
}

function joined(segment) {
  const voice = voiceName(segment.speaker);
  return (voice ? voice + ": " : "") + segment.text.trim();
}

function asText() {
  if ($("timestamps").checked) return result.segments.map(s => "[" + stamp(s.start) + "] " + joined(s)).join("\n\n");
  const paragraphs = [];
  let previous;
  for (const segment of result.segments) {
    if (!segment.text.trim()) continue;
    if (previous && segment.speaker === previous.speaker && segment.start - previous.end < 2
        && paragraphs.at(-1).length < 500) paragraphs[paragraphs.length - 1] += " " + segment.text.trim();
    else paragraphs.push(joined(segment));
    previous = segment;
  }
  return paragraphs.join("\n\n");
}

function exportText(format) {
  if (format === "txt") return asText();
  if (format === "json") return JSON.stringify({
    ...result,
    voices: result.voices.map(v => ({...v, name: voiceName(v.id)})),
    segments: result.segments.map(s => ({...s, speaker_name: voiceName(s.speaker) || null})),
  }, null, 2);
  const vtt = format === "vtt";
  const separator = vtt ? "." : ",";
  const cues = result.segments.filter(s => s.text.trim()).map((s, i) => {
    let line = joined(s).replace(/\s+/g, " ");
    if (vtt) line = line.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
    return (vtt ? "" : (i + 1) + "\n") + stamp(s.start, separator) + " --> " + stamp(s.end, separator) + "\n" + line;
  });
  return (vtt ? "WEBVTT\n\n" : "") + cues.join("\n\n") + "\n";
}

$("connection").hidden = !hosted;
$("connect").addEventListener("click", connect);
$("key").addEventListener("keydown", event => { if (event.key === "Enter") connect(); });
$("file").addEventListener("change", event => select(event.target.files[0]));
for (const name of ["dragover", "dragleave", "drop"]) {
  $("drop").addEventListener(name, event => {
    event.preventDefault();
    $("drop").classList.toggle("active", name === "dragover");
    if (name === "drop") select(event.dataTransfer.files[0]);
  });
}
$("start").addEventListener("click", start);
$("clear").addEventListener("click", async () => {
  if (busy) return controller.abort();
  try { await removeJob(); $("status").textContent = "Временные файлы удалены."; }
  catch (error) { $("status").textContent = error.message; }
  controls();
});
audio.addEventListener("timeupdate", () => {
  if (clipEnd !== undefined && audio.currentTime >= clipEnd) {
    audio.pause();
    clipEnd = undefined;
  }
});
$("copy").addEventListener("click", async () => {
  try { await navigator.clipboard.writeText(asText()); $("exportStatus").textContent = "Текст скопирован."; }
  catch { $("exportStatus").textContent = "Браузер заблокировал копирование. Скачайте TXT."; }
});
for (const element of document.querySelectorAll("[data-export]")) {
  element.addEventListener("click", () => {
    const format = element.dataset.export;
    const url = URL.createObjectURL(new Blob([exportText(format)], {
      type: format === "json" ? "application/json" : "text/plain;charset=utf-8",
    }));
    const link = node("a");
    link.href = url;
    link.download = (resultName.replace(/\.[^.]+$/, "") || "transcript") + "." + format;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 5000);
  });
}
if (!hosted) connect();
