"use strict";

const $ = (id) => document.getElementById(id);

const state = {
    file: null,
    audioUrl: null,
    result: null,
    activePlot: "waveform",
    serverReady: false,
    busy: false,
    revision: 0,
    controller: null,
};

const plotIds = {
    waveform: "waveformPlot",
    spectrogram: "spectrogramPlot",
    mfcc: "mfccPlot",
};

function setStatus(message) {
    $("progressStatus").textContent = message;
}

function showError(message) {
    $("errorMessage").textContent = message;
    $("errorMessage").hidden = false;
}

function clearError() {
    $("errorMessage").textContent = "";
    $("errorMessage").hidden = true;
}

function updateControls() {
    $("transcribeButton").disabled =
        !state.file || !state.serverReady || state.busy;

    $("modelSelect").disabled = state.busy;
    $("speakerSelect").disabled = state.busy;

    $("transcribeButton").textContent = state.busy
        ? "Processing recording..."
        : "Transcribe recording";

    const hasRows = Boolean(
        state.result?.segments.length
    );

    $("searchInput").disabled = !hasRows;
    $("exportTxt").disabled = !hasRows;
    $("exportJson").disabled = !hasRows;
}

function formatTime(seconds) {
    if (!Number.isFinite(seconds) || seconds < 0) {
        return "--:--";
    }

    const total = Math.round(seconds * 100);
    const minutes = Math.floor(total / 6000);
    const secs = Math.floor((total % 6000) / 100);
    const fraction = total % 100;

    return (
        String(minutes).padStart(2, "0") + ":" +
        String(secs).padStart(2, "0") + "." +
        String(fraction).padStart(2, "0")
    );
}

function clearResults() {
    state.result = null;

    $("chunkValue").textContent = "—";
    $("speakerValue").textContent = "—";
    $("elapsedValue").textContent = "—";
    $("durationValue").textContent = "—";

    $("transcriptBody").replaceChildren();
    $("transcriptEmpty").textContent =
        "Upload and process an audio recording.";

    $("transcriptEmpty").hidden = false;
    $("searchInput").value = "";
    $("searchStatus").textContent = "";

    $("reviewNotice").replaceChildren();
    $("reviewNotice").hidden = true;

    for (const id of Object.values(plotIds)) {
        $(id).removeAttribute("src");
        $(id).hidden = true;
    }

    $("plotPlaceholder").hidden = false;

    updateControls();
}

async function checkHealth() {
    try {
        const response = await fetch("/api/health", {
            cache: "no-store"
        });

        if (!response.ok) {
            throw new Error("Server unavailable.");
        }

        const health = await response.json();

        state.serverReady = health.ok === true;

        if (!state.serverReady) {
            throw new Error("Server is not ready.");
        }

        const status = $("serverStatus");
        const banner = $("modeBanner");

        if (health.inference_mode === "mock") {
            status.textContent = "Demo mode";
            status.dataset.state = "mock";

            banner.textContent =
                "DEMO MODE: Audio processing is real, " +
                "but transcript text and speaker labels " +
                "are illustrative. AI inference is not running.";

            banner.hidden = false;

        } else if (!health.real_engine_configured) {
            status.textContent = "Models unavailable";
            status.dataset.state = "error";

            banner.textContent =
                "Real inference is not configured yet. " +
                "The application will not substitute fake results.";

            banner.hidden = false;

        } else {
            status.textContent = "Server connected";
            status.dataset.state = "ready";
            banner.hidden = true;
        }

    } catch (error) {
        state.serverReady = false;

        $("serverStatus").textContent = "Server disconnected";
        $("serverStatus").dataset.state = "error";

        showError(
            "Cannot connect to MeetingAI. " +
            "Start the local server and reload this page."
        );
    }

    updateControls();
}

$("audioFile").addEventListener("change", () => {
    state.revision += 1;

    if (state.controller) {
        state.controller.abort();
        state.controller = null;
    }

    state.busy = false;
    state.file = null;

    const player = $("audioPlayer");

    player.pause();
    player.removeAttribute("src");
    player.load();

    if (state.audioUrl) {
        URL.revokeObjectURL(state.audioUrl);
        state.audioUrl = null;
    }

    clearError();
    clearResults();

    const file = $("audioFile").files[0];

    if (!file) {
        $("fileName").textContent = "No file selected";
        setStatus("Select a recording to begin.");
        return;
    }

    const name = file.name;

    if (!/\.(wav|mp3)$/i.test(name)) {
        showError("Only WAV and MP3 files are supported.");
        $("fileName").textContent = "Invalid file format";
        return;
    }

    if (file.size === 0) {
        showError("The selected audio file is empty.");
        $("fileName").textContent = "Empty file";
        return;
    }

    if (file.size > 128 * 1024 * 1024) {
        showError("The selected file exceeds 128 MiB.");
        $("fileName").textContent = "File too large";
        return;
    }

    state.file = file;
    state.audioUrl = URL.createObjectURL(file);

    $("fileName").textContent =
        `${name} (${(file.size / 1024**2).toFixed(2)} MiB)`;

    player.src = state.audioUrl;
    player.load();

    setStatus("Recording ready for processing.");

    updateControls();
});

$("audioPlayer").addEventListener("loadedmetadata", () => {
    if (!state.result) {
        $("durationValue").textContent =
            formatTime($("audioPlayer").duration);
    }
});

$("audioPlayer").addEventListener("error", () => {
    if (state.file) {
        showError(
            "The browser could not play this recording. " +
            "Please check that it is a readable audio file."
        );
    }
});

for (const id of ["modelSelect", "speakerSelect"]) {
    $(id).addEventListener("change", () => {
        clearResults();

        if (state.file) {
            $("durationValue").textContent =
                formatTime($("audioPlayer").duration);

            setStatus("Ready to process the selected options.");
        }
    });
}

function showPlot(name) {
    state.activePlot = name;

    for (const [key, id] of Object.entries(plotIds)) {
        $(id).hidden = !state.result || key !== name;
    }

    for (const button of document.querySelectorAll(".plot-tab")) {
        const active = button.dataset.plot === name;

        button.classList.toggle("active", active);
        button.setAttribute("aria-selected", String(active));
    }

    $("plotPlaceholder").hidden = Boolean(state.result);
}

for (const button of document.querySelectorAll(".plot-tab")) {
    button.addEventListener("click", () => {
        showPlot(button.dataset.plot);
    });
}

function seekAudio(seconds) {
    const player = $("audioPlayer");

    if (!state.file || !Number.isFinite(seconds)) {
        return;
    }

    if (player.readyState === 0) {
        showError("Audio metadata is not ready. Please try again.");
        return;
    }

    player.currentTime = Math.max(
        0,
        Math.min(seconds, player.duration)
    );

    player.play().catch(() => {
        setStatus(
            "Timestamp selected. Press Play to continue."
        );
    });
}

function appendHighlightedText(element, text, query) {
    if (!query) {
        element.textContent = text;
        return;
    }

    const escaped = query.replace(
        /[.*+?^${}()|[\]\\]/g,
        "\\$&"
    );

    const pattern = new RegExp(`(${escaped})`, "gi");
    const parts = text.split(pattern);

    parts.forEach((part, index) => {
        if (index % 2 === 1) {
            const mark = document.createElement("mark");
            mark.textContent = part;
            element.append(mark);
        } else {
            element.append(document.createTextNode(part));
        }
    });
}

function renderTranscript() {
    const body = $("transcriptBody");
    const empty = $("transcriptEmpty");

    body.replaceChildren();

    if (!state.result) {
        return;
    }

    const rows = state.result.segments;
    const query = $("searchInput").value.trim();

    const filtered = rows.filter(row =>
        row.text.toLowerCase().includes(query.toLowerCase())
    );

    $("searchStatus").textContent = query
        ? `${filtered.length} of ${rows.length} segments`
        : `${rows.length} transcript segments`;

    for (const row of filtered) {
        const tr = document.createElement("tr");

        const timeCell = document.createElement("td");

        const timeButton = document.createElement("button");

        timeButton.type = "button";
        timeButton.className = "timestamp-button";

        timeButton.textContent =
            `${formatTime(row.start_sec)} – ` +
            `${formatTime(row.end_sec)}`;

        timeButton.addEventListener("click", () => {
            seekAudio(row.start_sec);
        });

        timeCell.append(timeButton);

        const speakerCell = document.createElement("td");
        const speaker = document.createElement("span");

        speaker.className = "speaker-label";
        speaker.textContent = row.speaker_id;
        speakerCell.append(speaker);

        const textCell = document.createElement("td");

        appendHighlightedText(
            textCell, row.text, query
        );

        const languageCell = document.createElement("td");
        languageCell.textContent = row.language || "—";

        tr.append(
            timeCell,
            speakerCell,
            textCell,
            languageCell
        );

        body.append(tr);
    }

    empty.hidden = filtered.length > 0;

    if (filtered.length === 0) {
        if (query && rows.length) {
            empty.textContent = "No matching transcript segments.";
        } else if (state.result.reason === "NO_SPEECH") {
            empty.textContent = "No speech detected in this recording.";
        } else {
            empty.textContent = "No transcript was produced.";
        }
    }
}

function renderReview() {
    const notice = $("reviewNotice");

    notice.replaceChildren();
    notice.hidden = true;

    const report = state.result.asr_report || [];
    const bounds = state.result.chunk_bounds || [];

    const flagged = report.filter(item => {
        const review = Array.isArray(item.review)
            ? item.review
            : item.review ? [item.review] : [];

        const timing = Array.isArray(item.timing)
            ? item.timing
            : [item.timing];

        return review.length > 0 ||
            timing.includes("clipped") ||
            timing.includes("chunk_bounds");
    });

    if (!flagged.length) {
        return;
    }

    notice.hidden = false;

    const message = document.createElement("p");

    message.textContent =
        `${flagged.length} chunk(s) have review notices.`;

    notice.append(message);

    for (const item of flagged) {
        const interval = bounds.find(
            chunk => chunk.chunk_id === item.chunk_id
        );

        if (!interval) {
            continue;
        }

        const button = document.createElement("button");

        button.type = "button";
        button.className = "secondary";
        button.textContent =
            `Review chunk ${item.chunk_id} ` +
            `(${formatTime(interval.start_sec)})`;

        button.addEventListener("click", () => {
            seekAudio(interval.start_sec);
        });

        notice.append(button);
    }
}

function validateResponse(result) {
    if (
        !result ||
        !["real", "mock"].includes(result.inference_mode) ||
        !Array.isArray(result.segments) ||
        !Number.isFinite(result.duration_sec) ||
        result.duration_sec <= 0
    ) {
        throw new Error("Invalid server response.");
    }

    for (const name of Object.keys(plotIds)) {
        if (
            typeof result.plots?.[name] !== "string" ||
            !result.plots[name].startsWith(
                "data:image/png;base64,"
            )
        ) {
            throw new Error("Invalid visualization response.");
        }
    }

    for (const row of result.segments) {
        if (
            typeof row.text !== "string" ||
            typeof row.speaker_id !== "string" ||
            !Number.isFinite(row.start_sec) ||
            !Number.isFinite(row.end_sec) ||
            row.start_sec < 0 ||
            row.end_sec <= row.start_sec ||
            row.end_sec > result.duration_sec + 0.001
        ) {
            throw new Error("Invalid transcript segment.");
        }
    }
}

$("uploadForm").addEventListener("submit", async (event) => {
    event.preventDefault();

    if (!state.file || state.busy || !state.serverReady) {
        return;
    }

    clearError();
    clearResults();

    const requestRevision = ++state.revision;

    state.busy = true;
    state.controller = new AbortController();

    const controller = state.controller;

    updateControls();
    setStatus("Processing audio. Please wait...");

    const form = new FormData();

    form.append("file", state.file);
    form.append("model_id", $("modelSelect").value);
    form.append("n_speakers", $("speakerSelect").value);

    try {
        const response = await fetch("/api/transcribe", {
            method: "POST",
            body: form,
            signal: controller.signal
        });

        const result = await response.json();

        if (requestRevision !== state.revision) {
            return;
        }

        if (!response.ok) {
            throw new Error(
                result.detail?.message ||
                `Request failed (${response.status}).`
            );
        }

        validateResponse(result);

        state.result = result;

        $("durationValue").textContent =
            formatTime(result.duration_sec);

        $("chunkValue").textContent =
            String(result.chunk_count);

        $("speakerValue").textContent =
            String(result.speaker_count);

        $("elapsedValue").textContent =
            `${Number(result.elapsed_sec).toFixed(2)} s`;

        for (const [name, id] of Object.entries(plotIds)) {
            $(id).src = result.plots[name];
        }

        showPlot("waveform");
        renderTranscript();
        renderReview();

        if (result.inference_mode === "mock") {
            $("modeBanner").textContent =
                "DEMO MODE: Transcript text and speaker labels " +
                "are illustrative, not actual AI predictions.";

            $("modeBanner").hidden = false;
        }

        setStatus(
            result.empty
                ? "Processing completed with no transcript."
                : "Processing completed successfully."
        );

    } catch (error) {
        if (requestRevision !== state.revision) {
            return;
        }

        if (error.name !== "AbortError") {
            clearResults();
            showError(error.message || "Processing failed.");
            setStatus("Processing failed. Please try again.");
        }

    } finally {
        if (requestRevision === state.revision) {
            state.busy = false;
            state.controller = null;
            updateControls();
        }
    }
});

$("searchInput").addEventListener("input", renderTranscript);

function downloadFile(content, type, filename) {
    const blob = new Blob([content], { type });
    const url = URL.createObjectURL(blob);

    const link = document.createElement("a");

    link.href = url;
    link.download = filename;

    document.body.append(link);
    link.click();
    link.remove();

    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function exportName(extension) {
    const prefix = state.result.inference_mode === "mock"
        ? "meetingai_demo"
        : "meetingai_transcript";

    return `${prefix}.${extension}`;
}

$("exportTxt").addEventListener("click", () => {
    if (!state.result?.segments.length) {
        return;
    }

    const lines = state.result.segments.map(row =>
        `[${formatTime(row.start_sec)}–${formatTime(row.end_sec)}] ` +
        `${row.speaker_id} (${row.language || "Unknown"}) ` +
        row.text
    );

    if (state.result.inference_mode === "mock") {
        lines.unshift(
            "DEMO ONLY — Not actual model predictions.",
            ""
        );
    }

    downloadFile(
        lines.join("\n"),
        "text/plain;charset=utf-8",
        exportName("txt")
    );
});

$("exportJson").addEventListener("click", () => {
    if (!state.result?.segments.length) {
        return;
    }

    downloadFile(
        JSON.stringify(state.result.segments, null, 2),
        "application/json;charset=utf-8",
        exportName("json")
    );
});

window.addEventListener("beforeunload", () => {
    if (state.audioUrl) {
        URL.revokeObjectURL(state.audioUrl);
    }

    state.controller?.abort();
});

clearResults();
checkHealth();