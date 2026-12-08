const uploadModeButton =
    document.getElementById("uploadModeButton");

const cameraModeButton =
    document.getElementById("cameraModeButton");

const uploadView =
    document.getElementById("uploadView");

const cameraView =
    document.getElementById("cameraView");

const dropZone =
    document.getElementById("dropZone");

const browseButton =
    document.getElementById("browseButton");

const uploadActionButton =
    document.getElementById("uploadActionButton");

const fileInput =
    document.getElementById("fileInput");

const previewContainer =
    document.getElementById("previewContainer");

const pcbPreview =
    document.getElementById("pcbPreview");

const inspectButton =
    document.getElementById("inspectButton");

const captureButton =
    document.getElementById("captureButton");

const liveInspectionButton =
    document.getElementById("liveInspectionButton");

const cameraFeed =
    document.getElementById("cameraFeed");

const cameraPlaceholder =
    document.getElementById("cameraPlaceholder");

const cameraTitle =
    document.getElementById("cameraTitle");

const cameraMessage =
    document.getElementById("cameraMessage");


let currentMode = "upload";
let selectedFile = null;
let cameraFrozen = false;
let lastDrawArgs = null;


/* ========================================
   MODE SWITCHING
======================================== */

function setMode(mode) {
    stopLiveInspection();

    currentMode = mode;

    resetResultPanel();

    const uploadActive =
        mode === "upload";

    uploadModeButton.classList.toggle(
        "active",
        uploadActive
    );

    cameraModeButton.classList.toggle(
        "active",
        !uploadActive
    );

    uploadView.classList.toggle(
        "active",
        uploadActive
    );

    cameraView.classList.toggle(
        "active",
        !uploadActive
    );

    if (uploadActive) {
        stopCameraPreview();

        // The live session summary belongs to the camera view.
        liveSessionCard.classList.add("hidden");

        captureButton.disabled = true;
        liveInspectionButton.disabled = true;

        if (selectedFile) {
            previewContainer.classList.remove(
                "hidden"
            );

            inspectButton.disabled = false;
        } else {
            previewContainer.classList.add(
                "hidden"
            );

            inspectButton.disabled = true;
        }

    } else {
        previewContainer.classList.add(
            "hidden"
        );

        inspectButton.disabled = true;

        /*
         * Capture Frame and Start Live Inspection are enabled by
         * startCameraPreview() once the stream is requested.
         */
        liveInspectionButton.disabled = true;

        startCameraPreview();
    }
}


uploadModeButton.addEventListener(
    "click",
    () => setMode("upload")
);


cameraModeButton.addEventListener(
    "click",
    () => setMode("camera")
);


/* ========================================
   FILE SELECTION
======================================== */

function openFilePicker() {
    fileInput.click();
}


browseButton.addEventListener(
    "click",
    openFilePicker
);


uploadActionButton.addEventListener(
    "click",
    () => {
        setMode("upload");
        openFilePicker();
    }
);


fileInput.addEventListener(
    "change",
    (event) => {
        const file =
            event.target.files[0];

        if (file) {
            loadSelectedFile(file);
        }
    }
);


/* ========================================
   DRAG AND DROP
======================================== */

dropZone.addEventListener(
    "dragover",
    (event) => {
        event.preventDefault();

        dropZone.classList.add(
            "drag-active"
        );
    }
);


dropZone.addEventListener(
    "dragleave",
    () => {
        dropZone.classList.remove(
            "drag-active"
        );
    }
);


dropZone.addEventListener(
    "drop",
    (event) => {
        event.preventDefault();

        dropZone.classList.remove(
            "drag-active"
        );

        const file =
            event.dataTransfer.files[0];

        if (file) {
            loadSelectedFile(file);
        }
    }
);


/* ========================================
   IMAGE PREVIEW
======================================== */

function loadSelectedFile(file) {
    const allowedTypes = [
        "image/jpeg",
        "image/png",
        "image/bmp"
    ];

    if (!allowedTypes.includes(file.type)) {
        alert(
            "Please select a JPG, JPEG, PNG, or BMP image."
        );

        return;
    }

    selectedFile = file;

    resetResultPanel();

    const reader =
        new FileReader();

    reader.onload = (event) => {
        pcbPreview.src =
            event.target.result;

        previewContainer.classList.remove(
            "hidden"
        );

        inspectButton.disabled = false;
    };

    reader.readAsDataURL(file);
}


/* ========================================
   API HEALTH
======================================== */

const apiStatus =
    document.getElementById("apiStatus");

const inspectionBadge =
    document.getElementById("inspectionBadge");

const resultEmptyState =
    document.getElementById("resultEmptyState");

const resultContent =
    document.getElementById("resultContent");

const defectCount =
    document.getElementById("defectCount");

const detectionsList =
    document.getElementById("detectionsList");

const decisionReason =
    document.getElementById("decisionReason");

const pipelineLatency =
    document.getElementById("pipelineLatency");

const detectionCanvas =
    document.getElementById("detectionCanvas");


async function checkApiHealth() {
    try {
        const response =
            await fetch("/health");

        if (!response.ok) {
            throw new Error(
                "Health endpoint returned an error."
            );
        }

        const data =
            await response.json();

        if (
            data.status === "ok" &&
            data.model_loaded === true
        ) {
            apiStatus.textContent =
                "Online";

            apiStatus.classList.remove(
                "offline"
            );

            apiStatus.classList.add(
                "online"
            );
        } else {
            throw new Error(
                "Model is not ready."
            );
        }

    } catch (error) {
        apiStatus.textContent =
            "Offline";

        apiStatus.classList.remove(
            "online"
        );

        apiStatus.classList.add(
            "offline"
        );
    }
}


/* ========================================
   PCB INSPECTION
======================================== */

inspectButton.addEventListener(
    "click",
    inspectSelectedPCB
);


async function inspectSelectedPCB() {
    if (!selectedFile) {
        return;
    }

    setInspectionLoading(true);

    clearDetectionCanvas();

    const formData =
        new FormData();

    formData.append(
        "file",
        selectedFile
    );

    try {
        const response =
            await fetch(
                "/inspect",
                {
                    method: "POST",
                    body: formData
                }
            );

        if (!response.ok) {
            let message =
                "Inspection failed.";

            try {
                const errorData =
                    await response.json();

                if (errorData.detail) {
                    message =
                        errorData.detail;
                }
            } catch {
                // Keep default message.
            }

            throw new Error(message);
        }

        const result =
            await response.json();

        displayInspectionResult(result);

    } catch (error) {
        displayInspectionError(
            error.message
        );

    } finally {
        setInspectionLoading(false);
    }
}


/* ========================================
   LOADING STATE
======================================== */

function setInspectionLoading(isLoading) {
    if (isLoading) {
        inspectButton.disabled = true;

        inspectButton.textContent =
            "Inspecting…";

        inspectionBadge.textContent =
            "RUNNING";

        inspectionBadge.className =
            "result-badge idle";

    } else {
        inspectButton.disabled =
            !selectedFile;

        inspectButton.textContent =
            "Inspect PCB";
    }
}


/* ========================================
   DISPLAY RESULT
======================================== */

function displayInspectionResult(result) {
    defectLabel.textContent =
        "Detected defects";

    resultEmptyState.classList.add(
        "hidden"
    );

    resultContent.classList.remove(
        "hidden"
    );

    const status =
        String(result.status).toUpperCase();

    inspectionBadge.textContent =
        status;

    inspectionBadge.className =
        "result-badge";

    if (status === "FAIL") {
        inspectionBadge.classList.add(
            "fail"
        );

    } else if (
        status === "UNCERTAIN"
    ) {
        inspectionBadge.classList.add(
            "uncertain"
        );

    } else if (
        status === "PASS"
    ) {
        inspectionBadge.classList.add(
            "pass"
        );

    } else {
        inspectionBadge.classList.add(
            "idle"
        );
    }


    defectCount.textContent =
        result.defect_count;


    decisionReason.textContent =
        result.reason;


    pipelineLatency.textContent =
        `${result.inference_pipeline_ms.toFixed(2)} ms`;


    renderDetections(
        result.detections
    );


    drawDetections(
        result.detections,
        result.image_width,
        result.image_height
    );
}


/* ========================================
   DETECTION LIST
======================================== */

function renderDetections(
    detections,
    confirmedKeys = null,
    limit = null
) {
    detectionsList.innerHTML = "";

    if (!detections.length) {
        const emptyMessage =
            document.createElement("div");

        emptyMessage.className =
            "detection-item";

        emptyMessage.innerHTML = `
            <span class="detection-name">
                No qualifying detections
            </span>
        `;

        detectionsList.appendChild(
            emptyMessage
        );

        return;
    }


    // In live mode a blurred or empty frame can produce dozens of weak
    // detections: show the strongest few so the session summary stays in view.
    let shown = detections;

    if (limit !== null && detections.length > limit) {
        shown = [...detections]
            .sort((a, b) => b.confidence - a.confidence)
            .slice(0, limit);
    }

    shown.forEach(
        (detection, index) => {
            const item =
                document.createElement("div");

            // In live mode, detections not yet confirmed over several
            // frames are marked, so the list agrees with the overlay.
            const unconfirmed =
                confirmedKeys !== null &&
                !confirmedKeys.has(detectionKey(detection));

            item.className =
                unconfirmed
                    ? "detection-item unconfirmed"
                    : "detection-item";

            const confidence =
                (
                    detection.confidence *
                    100
                ).toFixed(1);

            item.innerHTML = `
                <span class="detection-name">
                    ${index + 1}.
                    ${formatClassName(
                        detection.class_name
                    )}
                    ${unconfirmed
                        ? '<span class="detection-tag">unconfirmed</span>'
                        : ""}
                </span>

                <span class="detection-confidence">
                    ${confidence}%
                </span>
            `;

            detectionsList.appendChild(
                item
            );
        }
    );

    if (shown.length < detections.length) {
        const more =
            document.createElement("div");

        more.className =
            "detection-item detection-more";

        more.textContent =
            `+ ${detections.length - shown.length} more weaker detections in this frame`;

        detectionsList.appendChild(more);
    }
}


function formatClassName(name) {
    return name
        .replaceAll("_", " ")
        .replace(
            /\b\w/g,
            character =>
                character.toUpperCase()
        );
}


/* ========================================
   DRAW BOUNDING BOXES
======================================== */

function drawDetections(
    detections,
    sourceWidth,
    sourceHeight
) {
    lastDrawArgs = [
        detections,
        sourceWidth,
        sourceHeight
    ];

    if (!pcbPreview.complete) {
        pcbPreview.onload = () => {
            drawDetections(
                detections,
                sourceWidth,
                sourceHeight
            );
        };

        return;
    }


    const containerRect =
        previewContainer
            .getBoundingClientRect();


    const containerWidth =
        containerRect.width;

    const containerHeight =
        containerRect.height;


    detectionCanvas.width =
        containerWidth;

    detectionCanvas.height =
        containerHeight;


    const context =
        detectionCanvas.getContext(
            "2d"
        );


    context.clearRect(
        0,
        0,
        containerWidth,
        containerHeight
    );


    /*
     * Use the image's actual rendered rectangle. The CSS only caps
     * the image size (max-width / max-height) and never enlarges it,
     * so a small image is shown at its natural size rather than
     * stretched to fill the container.
     */
    const imageRect =
        pcbPreview.getBoundingClientRect();

    const offsetX =
        imageRect.left - containerRect.left;

    const offsetY =
        imageRect.top - containerRect.top;

    const scaleX =
        imageRect.width / sourceWidth;

    const scaleY =
        imageRect.height / sourceHeight;


    detections.forEach(
        detection => {
            const [
                x1,
                y1,
                x2,
                y2
            ] = detection.bbox;


            const boxX =
                offsetX +
                x1 * scaleX;

            const boxY =
                offsetY +
                y1 * scaleY;

            const boxWidth =
                (x2 - x1) *
                scaleX;

            const boxHeight =
                (y2 - y1) *
                scaleY;


            context.lineWidth = 3;

            context.strokeStyle =
                "#ff4d5a";

            context.fillStyle =
                "#ff4d5a";


            context.strokeRect(
                boxX,
                boxY,
                boxWidth,
                boxHeight
            );


            const confidence =
                (
                    detection.confidence *
                    100
                ).toFixed(1);


            const label =
                `${formatClassName(
                    detection.class_name
                )} ${confidence}%`;


            context.font =
                "bold 14px system-ui";


            const textWidth =
                context.measureText(
                    label
                ).width;


            const labelHeight = 26;


            let labelY =
                boxY - labelHeight;

            if (labelY < 0) {
                labelY =
                    boxY;
            }


            context.fillRect(
                boxX,
                labelY,
                textWidth + 16,
                labelHeight
            );


            context.fillStyle =
                "#ffffff";

            context.fillText(
                label,
                boxX + 8,
                labelY + 18
            );
        }
    );
}


function clearDetectionCanvas() {
    const context =
        detectionCanvas.getContext(
            "2d"
        );

    context.clearRect(
        0,
        0,
        detectionCanvas.width,
        detectionCanvas.height
    );
}


/* ========================================
   ERROR DISPLAY
======================================== */

function displayInspectionError(message) {
    resultEmptyState.classList.add(
        "hidden"
    );

    resultContent.classList.remove(
        "hidden"
    );

    inspectionBadge.textContent =
        "ERROR";

    // Neutral style: an error is not a defect verdict.
    inspectionBadge.className =
        "result-badge error";

    defectCount.textContent =
        "—";

    detectionsList.innerHTML = "";

    decisionReason.textContent =
        message;

    pipelineLatency.textContent =
        "—";
}


/* ========================================
   WINDOW RESIZE
======================================== */

window.addEventListener(
    "resize",
    () => {
        const previewVisible =
            !previewContainer.classList.contains(
                "hidden"
            );

        if (lastDrawArgs && previewVisible) {
            drawDetections(...lastDrawArgs);
        } else {
            clearDetectionCanvas();
        }
    }
);


/* ========================================
   LIVE CAMERA
======================================== */

function startCameraPreview() {
    cameraFrozen = false;

    captureButton.textContent = "Capture Frame";
    captureButton.disabled = false;
    liveInspectionButton.disabled = false;

    cameraTitle.textContent = "Jetson Camera";
    cameraMessage.textContent =
        "Live camera preview will appear here.";

    cameraPlaceholder.classList.add("hidden");
    cameraFeed.classList.remove("hidden");

    // Cache-busting query so the browser opens a fresh stream.
    cameraFeed.src = `/camera/stream?t=${Date.now()}`;
}


function stopCameraPreview() {
    // Removing src closes the stream connection to the Jetson.
    cameraFeed.removeAttribute("src");
    cameraFeed.classList.add("hidden");

    cameraPlaceholder.classList.remove("hidden");

    cameraFrozen = false;
    captureButton.textContent = "Capture Frame";
    liveInspectionButton.disabled = true;
}


async function showCameraUnavailable() {
    let message =
        "Camera unavailable. Check that the camera is connected.";

    try {
        const response =
            await fetch("/camera/status");

        const status =
            await response.json();

        if (status.error) {
            message = status.error;
        }
    } catch {
        // Keep the default message.
    }

    cameraFeed.removeAttribute("src");
    cameraFeed.classList.add("hidden");

    cameraTitle.textContent =
        "Camera unavailable";

    cameraMessage.textContent =
        message;

    cameraPlaceholder.classList.remove("hidden");

    stopLiveInspection();

    captureButton.disabled = true;
    liveInspectionButton.disabled = true;
}


cameraFeed.addEventListener(
    "error",
    () => {
        if (currentMode === "camera" && !cameraFrozen) {
            showCameraUnavailable();
        }
    }
);


function resumeLiveCamera() {
    selectedFile = null;

    previewContainer.classList.add("hidden");
    inspectButton.disabled = true;

    resetResultPanel();

    startCameraPreview();
}


async function handleCaptureClick() {
    if (cameraFrozen) {
        resumeLiveCamera();
        return;
    }

    captureButton.disabled = true;
    captureButton.textContent = "Capturing…";

    try {
        const response =
            await fetch(
                "/camera/snapshot",
                { cache: "no-store" }
            );

        if (!response.ok) {
            let message =
                "Could not capture a frame.";

            try {
                const errorData =
                    await response.json();

                if (errorData.detail) {
                    message = errorData.detail;
                }
            } catch {
                // Keep default message.
            }

            throw new Error(message);
        }

        const blob =
            await response.blob();

        const stamp =
            new Date()
                .toISOString()
                .replace(/[:.]/g, "-");

        const file =
            new File(
                [blob],
                `camera_${stamp}.jpg`,
                { type: "image/jpeg" }
            );

        // Same path as an uploaded image: preview, then Inspect.
        loadSelectedFile(file);

        // Freeze: stop the live stream and offer a way back.
        cameraFeed.removeAttribute("src");
        cameraFrozen = true;
        captureButton.textContent = "Resume Live";
        liveInspectionButton.disabled = true;

    } catch (error) {
        captureButton.textContent = "Capture Frame";
        displayInspectionError(error.message);

    } finally {
        captureButton.disabled = false;
    }
}


captureButton.addEventListener(
    "click",
    handleCaptureClick
);


/* ========================================
   RUNTIME INFO
======================================== */

async function loadRuntimeInfo() {
    const setText = (id, value) => {
        const element =
            document.getElementById(id);

        if (element) {
            element.textContent = value;
        }
    };

    try {
        const response =
            await fetch("/runtime");

        if (!response.ok) {
            throw new Error(
                "Runtime endpoint returned an error."
            );
        }

        const info =
            await response.json();

        const engineLabel =
            [info.engine, info.precision]
                .filter(Boolean)
                .join(" ") || "—";

        const inputSize =
            Array.isArray(info.input_size)
                ? `${info.input_size[0]} × ${info.input_size[1]}`
                : "—";

        const device =
            info.device || "—";

        const model =
            info.model || "—";

        setText("headerDevice", device);
        setText("headerEngine", engineLabel);

        setText("runtimeDevice", device);
        setText("runtimeEngine", engineLabel);
        setText("runtimeModel", model);
        setText("runtimeInput", inputSize);

        setText(
            "footerRuntime",
            [
                model,
                engineLabel,
                info.device_detail || device
            ].join(" · ")
        );

    } catch {
        // Keep the "—" placeholders. An unknown value is better
        // than a label that might be wrong.
    }
}


/* ========================================
   RESET RESULT PANEL
======================================== */

function resetResultPanel() {
    defectLabel.textContent = "Detected defects";

    resultContent.classList.add("hidden");
    resultEmptyState.classList.remove("hidden");

    inspectionBadge.textContent = "READY";
    inspectionBadge.className = "result-badge idle";

    detectionsList.innerHTML = "";

    lastDrawArgs = null;

    clearDetectionCanvas();
}


/* ========================================
   LIVE INSPECTION
   The server grabs the camera frame itself, runs the detector and applies
   the stream decision (a defect must be seen in 3 of the last 5 frames).
   This page only asks for the next step and draws what comes back.
======================================== */

const liveCanvas =
    document.getElementById("liveCanvas");

const liveSessionCard =
    document.getElementById("liveSessionCard");

const newBoardButton =
    document.getElementById("newBoardButton");

const verdictStrip =
    document.getElementById("verdictStrip");

const defectLabel =
    document.getElementById("defectLabel");

const sessFrames = document.getElementById("sessFrames");
const sessFps = document.getElementById("sessFps");
const sessLatency = document.getElementById("sessLatency");
const sessElapsed = document.getElementById("sessElapsed");
const sessFail = document.getElementById("sessFail");
const sessUncertain = document.getElementById("sessUncertain");
const sessPass = document.getElementById("sessPass");
const sessError = document.getElementById("sessError");
const sessTally = document.getElementById("sessTally");
const sessUnusable = document.getElementById("sessUnusable");
const sessPassNote = document.getElementById("sessPassNote");

const LIVE_INTERVAL_MS = 100;
const LIVE_ERROR_RETRY_MS = 1000;
const HISTORY_SLOTS = 40;

let liveRunning = false;
let liveToken = 0;


function setLiveButtons(running) {
    liveInspectionButton.textContent =
        running
            ? "Stop Live Inspection"
            : "Start Live Inspection";

    liveInspectionButton.classList.toggle(
        "live-active",
        running
    );

    // A frame cannot be captured or inspected on its own while live.
    captureButton.disabled = running;
}


function clearLiveCanvas() {
    const context =
        liveCanvas.getContext("2d");

    context.setTransform(1, 0, 0, 1, 0, 0);

    context.clearRect(
        0,
        0,
        liveCanvas.width,
        liveCanvas.height
    );
}


async function startLiveInspection() {
    if (liveRunning) {
        return;
    }

    liveRunning = true;

    const token = ++liveToken;

    setLiveButtons(true);

    try {
        const response =
            await fetch(
                "/stream/start",
                { method: "POST" }
            );

        if (!response.ok) {
            throw new Error(
                `Server returned ${response.status}`
            );
        }

        renderSession(await response.json());

    } catch (error) {
        liveRunning = false;
        setLiveButtons(false);

        displayInspectionError(
            `Could not start live inspection: ${error.message}`
        );

        return;
    }

    liveSessionCard.classList.remove("hidden");

    resetResultPanel();

    liveLoop(token);
}


function stopLiveInspection() {
    liveRunning = false;
    liveToken++;

    setLiveButtons(false);
    clearLiveCanvas();
}


async function liveLoop(token) {
    const isCurrent =
        () => liveRunning && token === liveToken;

    while (isCurrent()) {
        const began = performance.now();

        let wait = LIVE_INTERVAL_MS;

        try {
            const response =
                await fetch(
                    "/stream/step",
                    {
                        method: "POST",
                        cache: "no-store"
                    }
                );

            if (!isCurrent()) {
                break;
            }

            if (!response.ok) {
                throw new Error(
                    `Server returned ${response.status}`
                );
            }

            const step =
                await response.json();

            if (!isCurrent()) {
                break;
            }

            displayLiveResult(step);

            if (step.status === "ERROR") {
                wait = LIVE_ERROR_RETRY_MS;
            }

        } catch (error) {
            if (!isCurrent()) {
                break;
            }

            displayInspectionError(
                error.message || "Live inspection failed."
            );

            clearLiveCanvas();

            wait = LIVE_ERROR_RETRY_MS;
        }

        const elapsed =
            performance.now() - began;

        await new Promise(
            resolve => setTimeout(
                resolve,
                Math.max(0, wait - elapsed)
            )
        );
    }
}


function setBadge(status) {
    inspectionBadge.textContent = status;

    const known = {
        FAIL: "fail",
        UNCERTAIN: "uncertain",
        PASS: "pass",
        ERROR: "error"
    };

    inspectionBadge.className =
        "result-badge " + (known[status] || "idle");
}


function displayLiveResult(step) {
    resultEmptyState.classList.add("hidden");
    resultContent.classList.remove("hidden");

    setBadge(String(step.status).toUpperCase());

    defectLabel.textContent =
        "Confirmed defects";

    defectCount.textContent =
        step.status === "ERROR"
            ? "—"
            : step.confirmed_defects.length;

    decisionReason.textContent =
        step.reason;

    pipelineLatency.textContent =
        step.latency_ms == null
            ? "—"
            : `${step.latency_ms.toFixed(1)} ms`;

    // Every detection of this frame; unconfirmed ones are drawn dashed.
    renderDetections(
        step.detections,
        new Set(step.confirmed_defects.map(detectionKey)),
        5
    );

    drawLiveOverlay(step);

    renderSession(step.summary);
}


function detectionKey(d) {
    return `${d.class_name}|${d.bbox.join(",")}`;
}


function drawLiveOverlay(step) {
    const rect =
        liveCanvas.getBoundingClientRect();

    const ratio =
        window.devicePixelRatio || 1;

    liveCanvas.width =
        Math.round(rect.width * ratio);

    liveCanvas.height =
        Math.round(rect.height * ratio);

    const context =
        liveCanvas.getContext("2d");

    context.setTransform(ratio, 0, 0, ratio, 0, 0);

    context.clearRect(0, 0, rect.width, rect.height);

    if (
        !step.image_width ||
        !step.image_height ||
        !step.detections.length
    ) {
        return;
    }

    // The feed is shown with object-fit: contain, so find the
    // rectangle the picture really occupies inside the stage.
    const scale = Math.min(
        rect.width / step.image_width,
        rect.height / step.image_height
    );

    const drawnWidth = step.image_width * scale;
    const drawnHeight = step.image_height * scale;

    const offsetX = (rect.width - drawnWidth) / 2;
    const offsetY = (rect.height - drawnHeight) / 2;

    const confirmed = new Set(
        step.confirmed_defects.map(detectionKey)
    );

    context.font = "bold 13px system-ui";

    step.detections.forEach(detection => {
        const [x1, y1, x2, y2] = detection.bbox;

        const isConfirmed =
            confirmed.has(detectionKey(detection));

        // Red: confirmed and above the FAIL threshold.
        // Amber solid: confirmed but low confidence.
        // Amber dashed with "?": seen in this frame, not yet confirmed.
        const failThreshold =
            step.thresholds ? step.thresholds.fail : 0.45;

        const isReliable =
            isConfirmed &&
            detection.confidence >= failThreshold;

        const colour =
            isReliable ? "#ff4d5a" : "#f5a524";

        const boxX = offsetX + x1 * scale;
        const boxY = offsetY + y1 * scale;
        const boxW = (x2 - x1) * scale;
        const boxH = (y2 - y1) * scale;

        context.lineWidth = 3;
        context.strokeStyle = colour;
        context.fillStyle = colour;
        context.setLineDash(isConfirmed ? [] : [7, 5]);

        context.strokeRect(boxX, boxY, boxW, boxH);

        context.setLineDash([]);

        const label =
            `${isConfirmed ? "" : "? "}` +
            `${formatClassName(detection.class_name)} ` +
            `${(detection.confidence * 100).toFixed(0)}%`;

        const textWidth =
            context.measureText(label).width;

        const labelHeight = 22;

        let labelY = boxY - labelHeight;

        if (labelY < 0) {
            labelY = boxY;
        }

        context.fillRect(
            boxX,
            labelY,
            textWidth + 12,
            labelHeight
        );

        context.fillStyle = "#ffffff";

        context.fillText(
            label,
            boxX + 6,
            labelY + 15
        );
    });
}


function renderSession(summary) {
    sessFrames.textContent = summary.frames;

    sessFps.textContent =
        summary.frames ? `${summary.fps} fps` : "—";

    sessLatency.textContent =
        summary.avg_latency_ms == null
            ? "—"
            : `${summary.avg_latency_ms} ms`;

    sessElapsed.textContent =
        summary.frames ? `${summary.elapsed_s} s` : "—";

    sessFail.textContent = summary.status_counts.FAIL;
    sessUncertain.textContent = summary.status_counts.UNCERTAIN;
    sessPass.textContent = summary.status_counts.PASS;
    sessError.textContent = summary.status_counts.ERROR;

    const tally =
        Object.entries(summary.confirmed_defect_frames)
            .map(
                ([name, count]) =>
                    `${formatClassName(name)} ×${count}`
            )
            .join(", ");

    sessTally.textContent = tally || "None";

    sessUnusable.textContent = summary.unusable_frames;

    sessPassNote.textContent =
        summary.pass_enabled
            ? "PASS is experimental in this build: it was validated on defect-free crops only, not on complete boards."
            : "PASS is disabled until it is validated on whole defect-free boards, so clean frames show UNCERTAIN.";

    verdictStrip.innerHTML = "";

    for (let i = 0; i < HISTORY_SLOTS; i++) {
        const slot = document.createElement("span");

        const status = summary.history[i];

        slot.className =
            status
                ? `verdict-dot ${status.toLowerCase()}`
                : "verdict-dot empty";

        if (status) {
            slot.title = status;
        }

        verdictStrip.appendChild(slot);
    }
}


liveInspectionButton.addEventListener(
    "click",
    () => {
        if (liveRunning) {
            stopLiveInspection();
        } else {
            startLiveInspection();
        }
    }
);


newBoardButton.addEventListener(
    "click",
    async () => {
        try {
            const response =
                await fetch(
                    "/stream/start",
                    { method: "POST" }
                );

            renderSession(await response.json());

            resetResultPanel();
            clearLiveCanvas();

        } catch {
            displayInspectionError(
                "Could not start a new board session."
            );
        }
    }
);


/* ========================================
   INITIAL STATE
======================================== */

setMode("upload");

checkApiHealth();
loadRuntimeInfo();