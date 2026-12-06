"use strict";

(() => {
    const $ = (id) => document.getElementById(id);

    // State
    let activeTab = "webcam";
    let webcamStream = null;
    let webcamWs = null;
    let webcamTimer = null;
    let webcamSending = false;
    let latestDetections = [];

    let activeServerStreamId = null;
    let activeVideoId = null;
    let activeSessionId = null;
    let eventPollTimer = null;
    let editingPersonId = null;
    let addSamplePersonId = null;

    const captureCanvas = document.createElement("canvas");
    const captureCtx = captureCanvas.getContext("2d");

    // ── Config Helpers ────────────────────────────────────────────────────────
    function getConfig() {
        return {
            auto_enroll: $("cfg-auto-enroll").checked,
            enable_liveness: $("cfg-liveness").checked,
            draw_landmarks: $("cfg-landmarks").checked,
            draw_track_id: $("cfg-track-id").checked,
            similarity_threshold: parseFloat($("cfg-sim-thresh").value),
            detection_threshold: parseFloat($("cfg-det-thresh").value),
        };
    }

    function sendWsConfig() {
        if (webcamWs && webcamWs.readyState === WebSocket.OPEN) {
            webcamWs.send(JSON.stringify({ type: "config", ...getConfig() }));
        }
    }

    $("cfg-sim-thresh").addEventListener("input", () => {
        $("val-sim-thresh").textContent = parseFloat($("cfg-sim-thresh").value).toFixed(2);
        sendWsConfig();
    });
    $("cfg-det-thresh").addEventListener("input", () => {
        $("val-det-thresh").textContent = parseFloat($("cfg-det-thresh").value).toFixed(2);
        sendWsConfig();
    });
    ["cfg-auto-enroll", "cfg-liveness", "cfg-landmarks", "cfg-track-id"].forEach((id) => {
        $(id).addEventListener("change", sendWsConfig);
    });

    $("cfg-backbone").addEventListener("change", async () => {
        const backbone = $("cfg-backbone").value;
        try {
            const res = await fetch("/api/pipeline/backbone", {
                method: "POST",
                headers: { "Content-Type": "application/json" },
                body: JSON.stringify({ backbone }),
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                alert(data.detail || "Could not switch backbone.");
                refreshHealth();
                return;
            }
            $("pill-backbone").textContent = data.backbone;
            if (data.stats) updateStatsPills(data.stats);
            refreshGallery();
        } catch {
            refreshHealth();
        }
    });

    // ── Tabs ──────────────────────────────────────────────────────────────────
    document.querySelectorAll(".sidebar .tab").forEach((btn) => {
        btn.addEventListener("click", () => {
            document.querySelectorAll(".sidebar .tab").forEach((b) => b.classList.remove("active"));
            document.querySelectorAll(".sidebar .tab-body").forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            activeTab = btn.dataset.tab;
            $(`tab-${activeTab}`).classList.add("active");

            const isResearch = activeTab === "research";
            $("live-stage-card").classList.toggle("hidden", isResearch);
            $("research-stage-card").classList.toggle("hidden", !isResearch);

            if (activeTab === "server-cam") scanServerCameras();
            if (isResearch) loadResearchResults();
        });
    });

    document.querySelectorAll("[data-gal]").forEach((btn) => {
        btn.addEventListener("click", () => {
            document.querySelectorAll("[data-gal]").forEach((b) => b.classList.remove("active"));
            btn.classList.add("active");
            const showKnown = btn.dataset.gal === "known";
            $("gallery-list").classList.toggle("hidden", !showKnown);
            $("pending-list").classList.toggle("hidden", showKnown);
        });
    });

    // ── Health & Status ───────────────────────────────────────────────────────
    async function refreshHealth() {
        try {
            const res = await fetch("/api/health");
            const data = await res.json();
            $("engine-dot").className = "dot ok";
            const liveFlag = data.models.liveness_available ? " + Liveness" : "";
            const fiqaFlag = data.models.fiqa_available ? " + FIQA" : "";
            $("engine-text").textContent = data.models.loaded
                ? `Ready (${data.models.provider.replace("ExecutionProvider", "")}${liveFlag}${fiqaFlag})`
                : "Standby";
            $("pill-backbone").textContent = data.models.embedder || "arcface_r50";

            const sel = $("cfg-backbone");
            if (Array.isArray(data.models.available_backbones) && data.models.available_backbones.length) {
                sel.innerHTML = "";
                for (const b of data.models.available_backbones) {
                    const opt = document.createElement("option");
                    opt.value = b.name;
                    opt.textContent = b.available ? b.label : `${b.label} (missing)`;
                    opt.disabled = !b.available;
                    opt.selected = Boolean(b.active);
                    sel.appendChild(opt);
                }
            }
            updateStatsPills(data.gallery);
        } catch {
            $("engine-dot").className = "dot err";
            $("engine-text").textContent = "Server Offline";
        }
    }

    function updateStatsPills(stats) {
        if (!stats) return;
        $("pill-gallery").textContent = `${stats.total_identities ?? 0} Identities`;
        $("pill-vectors").textContent = `${stats.faiss_vectors ?? 0} Vectors`;
        $("count-known").textContent = stats.total_identities ?? 0;
        $("count-pending").textContent = stats.pending_count ?? 0;
    }

    // ── Viewport Cleanup ──────────────────────────────────────────────────────
    async function stopAllSources() {
        if (webcamTimer) {
            clearInterval(webcamTimer);
            webcamTimer = null;
        }
        if (webcamWs) {
            try { webcamWs.close(); } catch {}
            webcamWs = null;
        }
        if (webcamStream) {
            webcamStream.getTracks().forEach((t) => t.stop());
            webcamStream = null;
        }
        if (activeServerStreamId) {
            const sid = activeServerStreamId;
            activeServerStreamId = null;
            fetch(`/api/streams/${sid}`, { method: "DELETE" }).catch(() => {});
        }
        if (activeVideoId) {
            const vid = activeVideoId;
            const sess = activeSessionId;
            activeVideoId = null;
            fetch(`/api/videos/${vid}/stop?session_id=${encodeURIComponent(sess || "")}`, {
                method: "POST",
            }).catch(() => {});
        }
        if (eventPollTimer) {
            clearInterval(eventPollTimer);
            eventPollTimer = null;
        }

        $("webcam-video").srcObject = null;
        $("webcam-video").classList.add("hidden");
        $("webcam-overlay").classList.add("hidden");
        $("stream-img").src = "";
        $("stream-img").classList.add("hidden");
        $("viewport-placeholder").classList.remove("hidden");
        $("pill-latency").classList.add("hidden");

        $("btn-webcam-start").classList.remove("hidden");
        $("btn-webcam-stop").classList.add("hidden");
        $("btn-server-start").classList.remove("hidden");
        $("btn-server-stop").classList.add("hidden");
        $("btn-video-start").classList.remove("hidden");
        $("btn-video-stop").classList.add("hidden");
        $("btn-enroll-snapshot").disabled = true;
    }

    // ── 1. Browser Webcam (WebSocket) ─────────────────────────────────────────
    $("btn-webcam-start").addEventListener("click", startWebcam);
    $("btn-webcam-stop").addEventListener("click", stopAllSources);

    async function startWebcam() {
        if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
            alert("Browser camera API is unavailable (requires localhost or HTTPS). Use Cam or Video tab instead.");
            return;
        }
        await stopAllSources();

        try {
            webcamStream = await navigator.mediaDevices.getUserMedia({
                video: { width: { ideal: 960 }, height: { ideal: 540 }, facingMode: "user" },
                audio: false,
            });
        } catch (err) {
            alert("Could not access browser webcam: " + err.message);
            return;
        }

        const video = $("webcam-video");
        video.srcObject = webcamStream;
        await video.play();

        $("viewport-placeholder").classList.add("hidden");
        video.classList.remove("hidden");
        $("webcam-overlay").classList.remove("hidden");
        $("btn-webcam-start").classList.add("hidden");
        $("btn-webcam-stop").classList.remove("hidden");
        $("btn-enroll-snapshot").disabled = false;
        $("stage-title").textContent = "Browser Webcam — Live Detection, Tracking & Liveness";

        activeSessionId = "web_" + Math.random().toString(36).slice(2, 10);
        const proto = location.protocol === "https:" ? "wss:" : "ws:";
        webcamWs = new WebSocket(`${proto}//${location.host}/ws/detect/${activeSessionId}`);

        webcamWs.onopen = () => {
            sendWsConfig();
            webcamTimer = setInterval(sendWebcamFrame, 90);
        };

        webcamWs.onmessage = (evt) => {
            webcamSending = false;
            const msg = JSON.parse(evt.data);
            latestDetections = msg.detections || [];
            drawOverlay(latestDetections);
            renderLiveDetections(latestDetections);
            if (msg.proc_ms !== undefined) {
                $("pill-latency").textContent = `${msg.proc_ms} ms`;
                $("pill-latency").classList.remove("hidden");
            }
            if (msg.stats) updateStatsPills(msg.stats);
            if (msg.event) refreshGallery();
        };

        webcamWs.onerror = () => { webcamSending = false; };
        webcamWs.onclose = () => { webcamSending = false; };
    }

    function sendWebcamFrame() {
        const video = $("webcam-video");
        if (!webcamWs || webcamWs.readyState !== WebSocket.OPEN || webcamSending) return;
        if (!video.videoWidth || !video.videoHeight) return;

        captureCanvas.width = video.videoWidth;
        captureCanvas.height = video.videoHeight;
        captureCtx.drawImage(video, 0, 0);
        webcamSending = true;
        captureCanvas.toBlob(
            (blob) => {
                if (blob && webcamWs && webcamWs.readyState === WebSocket.OPEN) {
                    webcamWs.send(blob);
                } else {
                    webcamSending = false;
                }
            },
            "image/jpeg",
            0.8
        );
    }

    function drawOverlay(detections) {
        const video = $("webcam-video");
        const canvas = $("webcam-overlay");
        const rect = video.getBoundingClientRect();
        if (!rect.width || !rect.height) return;

        canvas.style.left = video.offsetLeft + "px";
        canvas.style.top = video.offsetTop + "px";
        canvas.width = rect.width;
        canvas.height = rect.height;

        const ctx = canvas.getContext("2d");
        ctx.clearRect(0, 0, canvas.width, canvas.height);

        const showKps = $("cfg-landmarks").checked;
        const showTid = $("cfg-track-id").checked;

        for (const d of detections) {
            const [nx1, ny1, nx2, ny2] = d.bbox_norm;
            const x1 = nx1 * canvas.width;
            const y1 = ny1 * canvas.height;
            const w = (nx2 - nx1) * canvas.width;
            const h = (ny2 - ny1) * canvas.height;

            const color =
                d.status === "recognised" ? "#22c55e" :
                d.status === "scanning" ? "#38bdf8" :
                d.status === "unknown" ? "#f59e0b" :
                d.status === "spoof" ? "#ef4444" : "#9ca3af";

            ctx.strokeStyle = color;
            ctx.lineWidth = 2.2;
            ctx.strokeRect(x1, y1, w, h);

            let text = d.label || "";
            if (d.status === "recognised" && d.confidence > 0) {
                text = `${d.label} (${Math.round(d.confidence * 100)}%)`;
            }
            const liveBadge = d.liveness && d.liveness.status !== "BYPASSED" ? ` [${d.liveness.status}]` : "";
            const qTag = d.quality_score !== undefined ? ` Q:${d.quality_score.toFixed(2)}` : "";
            text = `${showTid ? "#" + d.track_id + " " : ""}${text}${d.status === "spoof" ? "" : liveBadge}${qTag}`;

            ctx.font = "600 12px Inter, sans-serif";
            const tw = ctx.measureText(text).width + 10;
            const ty = Math.max(0, y1 - 20);
            ctx.fillStyle = color;
            ctx.fillRect(x1, ty, tw, 20);
            ctx.fillStyle = "#0b1120";
            ctx.fillText(text, x1 + 5, ty + 14);

            if (showKps && Array.isArray(d.kps_norm)) {
                ctx.fillStyle = "#38bdf8";
                for (const [kx, ky] of d.kps_norm) {
                    ctx.beginPath();
                    ctx.arc(kx * canvas.width, ky * canvas.height, 2.5, 0, Math.PI * 2);
                    ctx.fill();
                }
            }
        }
    }

    // ── 2. Server-Connected Camera ────────────────────────────────────────────
    $("btn-refresh-cams").addEventListener("click", scanServerCameras);
    $("btn-server-start").addEventListener("click", startServerCam);
    $("btn-server-stop").addEventListener("click", stopAllSources);

    async function scanServerCameras() {
        try {
            const res = await fetch("/api/cameras");
            const data = await res.json();
            const sel = $("server-cam-select");
            sel.innerHTML = "";
            if (!data.cameras || data.cameras.length === 0) {
                sel.innerHTML = '<option value="0">No camera detected (try index 0)</option>';
                return;
            }
            for (const cam of data.cameras) {
                const opt = document.createElement("option");
                opt.value = String(cam.index);
                opt.textContent = `${cam.name} (${cam.device} · ${cam.width}x${cam.height})`;
                sel.appendChild(opt);
            }
        } catch {}
    }

    async function startServerCam() {
        await stopAllSources();
        const custom = $("server-cam-custom").value.trim();
        const source = custom || $("server-cam-select").value;
        const res = await fetch("/api/streams/connect", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ source }),
        });
        if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            alert(err.detail || "Failed to connect server camera.");
            return;
        }
        const meta = await res.json();
        activeServerStreamId = meta.stream_id;
        activeSessionId = "srv_" + meta.stream_id;

        const cfg = getConfig();
        const qs = new URLSearchParams({
            session_id: activeSessionId,
            auto_enroll: String(cfg.auto_enroll),
            enable_liveness: String(cfg.enable_liveness),
            sim_thresh: String(cfg.similarity_threshold),
            det_thresh: String(cfg.detection_threshold),
            draw_landmarks: String(cfg.draw_landmarks),
            draw_track_id: String(cfg.draw_track_id),
        });

        $("viewport-placeholder").classList.add("hidden");
        const img = $("stream-img");
        img.src = `/api/streams/${meta.stream_id}/feed?${qs.toString()}`;
        img.classList.remove("hidden");

        $("btn-server-start").classList.add("hidden");
        $("btn-server-stop").classList.remove("hidden");
        $("btn-enroll-snapshot").disabled = false;
        $("stage-title").textContent = `Server Camera (${meta.source})`;
        startEventPolling();
    }

    // ── 3. Video File Upload ──────────────────────────────────────────────────
    let selectedVideoFile = null;
    $("video-file-input").addEventListener("change", (e) => {
        selectedVideoFile = e.target.files[0] || null;
        $("video-file-label").textContent = selectedVideoFile ? selectedVideoFile.name : "Choose video file...";
        $("btn-video-start").disabled = !selectedVideoFile;
    });

    $("btn-video-start").addEventListener("click", startVideoAnalysis);
    $("btn-video-stop").addEventListener("click", stopAllSources);

    async function startVideoAnalysis() {
        if (!selectedVideoFile) return;
        await stopAllSources();
        $("btn-video-start").disabled = true;
        $("video-file-label").textContent = "Uploading...";

        const fd = new FormData();
        fd.append("file", selectedVideoFile);
        const res = await fetch("/api/videos/upload", { method: "POST", body: fd });
        if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            alert(err.detail || "Video upload failed.");
            $("btn-video-start").disabled = false;
            $("video-file-label").textContent = selectedVideoFile.name;
            return;
        }
        const meta = await res.json();
        $("video-file-label").textContent = `${meta.filename} (${meta.width}x${meta.height})`;
        activeVideoId = meta.video_id;
        activeSessionId = "vid_" + meta.video_id;

        const cfg = getConfig();
        const qs = new URLSearchParams({
            session_id: activeSessionId,
            auto_enroll: String(cfg.auto_enroll),
            enable_liveness: String(cfg.enable_liveness),
            sim_thresh: String(cfg.similarity_threshold),
            det_thresh: String(cfg.detection_threshold),
            draw_landmarks: String(cfg.draw_landmarks),
            draw_track_id: String(cfg.draw_track_id),
        });

        $("viewport-placeholder").classList.add("hidden");
        const img = $("stream-img");
        img.src = `/api/videos/${meta.video_id}/stream?${qs.toString()}`;
        img.classList.remove("hidden");

        $("btn-video-start").classList.add("hidden");
        $("btn-video-stop").classList.remove("hidden");
        $("stage-title").textContent = `Video File — ${meta.filename}`;
        startEventPolling();
    }

    // ── 4. Single Image Detection & RAG Query ─────────────────────────────────
    let selectedImageFile = null;
    $("image-file-input").addEventListener("change", (e) => {
        selectedImageFile = e.target.files[0] || null;
        $("image-file-label").textContent = selectedImageFile ? selectedImageFile.name : "Choose photo...";
        $("btn-image-analyze").disabled = !selectedImageFile;
    });

    $("btn-image-analyze").addEventListener("click", async () => {
        if (!selectedImageFile) return;
        await stopAllSources();
        const cfg = getConfig();
        const fd = new FormData();
        fd.append("file", selectedImageFile);
        fd.append("sim_thresh", String(cfg.similarity_threshold));
        fd.append("det_thresh", String(cfg.detection_threshold));
        fd.append("enable_liveness", String(cfg.enable_liveness));
        fd.append("draw_landmarks", String(cfg.draw_landmarks));
        fd.append("top_k", "5");

        const res = await fetch("/api/detect/image", { method: "POST", body: fd });
        if (!res.ok) {
            const err = await res.json().catch(() => ({}));
            alert(err.detail || "Image detection failed.");
            return;
        }
        const data = await res.json();
        $("viewport-placeholder").classList.add("hidden");
        $("stream-img").src = data.annotated_image;
        $("stream-img").classList.remove("hidden");
        $("stage-title").textContent = `Image Analysis (${data.face_count} face${data.face_count === 1 ? "" : "s"})`;
        renderImageRagResults(data.detections);
        updateStatsPills(data.stats);
    });

    // ── 5. Research & Metrics View ────────────────────────────────────────────
    $("btn-research-reload").addEventListener("click", loadResearchResults);
    $("btn-research-refresh").addEventListener("click", async () => {
        $("btn-research-refresh").disabled = true;
        $("research-status-text").textContent = "Running quick latency & geometry profiler...";
        try {
            const res = await fetch("/api/research/refresh", { method: "POST" });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                $("research-status-text").textContent = data.detail || "Refresh failed.";
            } else {
                $("research-status-text").textContent = `Updated in ${data.elapsed_sec}s.`;
                await loadResearchResults();
            }
        } catch {
            $("research-status-text").textContent = "Request failed.";
        } finally {
            $("btn-research-refresh").disabled = false;
        }
    });

    async function loadResearchResults() {
        const box = $("research-content");
        try {
            const res = await fetch("/api/research/latest");
            const data = await res.json();
            if (!data.available || !data.metrics) {
                $("research-meta").textContent = "Not generated yet";
                box.innerHTML = `<p class="hint">${escapeHtml(data.message)}</p>`;
                return;
            }
            const m = data.metrics;
            const ds = m.dataset || {};
            const hw = m.hardware || {};
            const exp5 = m.exp5_geometry_latency || {};
            const geom = exp5.geometry || {};
            const lat = exp5.latency || {};
            $("research-meta").textContent = `${ds.n_identities || 0} identities · ${ds.n_samples || 0} faces · ${hw.provider || "CPU"} (${hw.physical_cores || "?"} cores)`;

            let html = `
                <div class="kpi-grid">
                    <div class="kpi-box"><div class="kpi-val">${geom.silhouette_score ?? "—"}</div><div class="kpi-lbl">Silhouette Score</div></div>
                    <div class="kpi-box"><div class="kpi-val">${geom.mean_impostor_margin ?? "—"}</div><div class="kpi-lbl">Impostor Margin</div></div>
                    <div class="kpi-box"><div class="kpi-val">${lat.steady_tracked_fps ?? "—"} FPS</div><div class="kpi-lbl">Tracked FPS (SCRFD+ByteTrack)</div></div>
                    <div class="kpi-box"><div class="kpi-val">${lat.uncommitted_frame_ms ?? "—"} ms</div><div class="kpi-lbl">Full DL Frame</div></div>
                </div>
            `;

            if (lat.stages) {
                html += `<h3 class="sub-title" style="margin-top:8px;">Per-Stage Latency Breakdown</h3><table class="res-table"><thead><tr><th>Stage</th><th>Mean (ms)</th><th>P50 (ms)</th><th>P95 (ms)</th></tr></thead><tbody>`;
                for (const [stage, st] of Object.entries(lat.stages)) {
                    html += `<tr><td>${escapeHtml(stage)}</td><td>${st.mean_ms}</td><td>${st.p50_ms}</td><td>${st.p95_ms}</td></tr>`;
                }
                html += `</tbody></table>`;
            }

            if (Array.isArray(data.plots) && data.plots.length) {
                html += `<h3 class="sub-title" style="margin-top:8px;">Generated Plots</h3><div class="plots-grid">`;
                for (const p of data.plots) {
                    html += `<a href="${p}" target="_blank"><img class="plot-img" src="${p}?t=${Date.now()}" alt=""></a>`;
                }
                html += `</div>`;
            }

            box.innerHTML = html;
        } catch {
            box.innerHTML = '<p class="hint">Failed loading research metrics.</p>';
        }
    }

    // ── Event Polling (Server Cam & Video) ────────────────────────────────────
    function startEventPolling() {
        if (eventPollTimer) clearInterval(eventPollTimer);
        eventPollTimer = setInterval(async () => {
            if (!activeSessionId) return;
            try {
                const res = await fetch(`/api/sessions/${activeSessionId}/events`);
                const data = await res.json();
                renderSessionEvents(data.events || [], data.summary);
                if (data.stats) updateStatsPills(data.stats);
                refreshGallery();
            } catch {}
        }, 1500);
    }

    function _livenessPill(liv) {
        if (!liv || liv.status === "BYPASSED") return "";
        const cls = liv.is_live ? "green" : "red";
        return `<span class="badge ${cls}">${escapeHtml(liv.status)} (${Math.round((liv.live_score || 0) * 100)}%)</span>`;
    }

    function renderLiveDetections(dets) {
        $("live-count").textContent = `${dets.length} in frame`;
        const box = $("events-list");
        if (!dets.length) {
            box.innerHTML = '<p class="hint">No faces currently in frame.</p>';
            return;
        }
        box.innerHTML = dets.map((d) => {
            const cls =
                d.status === "recognised" ? "green" :
                d.status === "unknown" ? "orange" :
                d.status === "spoof" ? "red" : "";
            const conf = d.confidence > 0 ? ` · ${Math.round(d.confidence * 100)}%` : "";
            return `
                <div class="event-item">
                    <div class="event-left">
                        <span class="mono">#${d.track_id}</span>
                        <div>
                            <div><strong>${escapeHtml(d.label)}</strong>${conf}</div>
                            <div class="hint">Det ${Math.round(d.det_score * 100)}% · Q ${Number(d.quality_score || 0).toFixed(2)}</div>
                        </div>
                    </div>
                    <div style="display:flex;gap:6px;align-items:center;">
                        ${_livenessPill(d.liveness)}
                        <span class="badge ${cls}">${escapeHtml(d.status)}</span>
                    </div>
                </div>
            `;
        }).join("");
    }

    function renderSessionEvents(events, summary) {
        const uniq = summary && summary.unique_persons ? summary.unique_persons : [];
        $("live-count").textContent = `${uniq.length} unique recognised`;
        const box = $("events-list");
        if (!events.length && !uniq.length) {
            box.innerHTML = '<p class="hint">Scanning stream for faces...</p>';
            return;
        }
        const items = events.length ? events : uniq;
        box.innerHTML = items.map((ev) => `
            <div class="event-item">
                <div class="event-left">
                    ${ev.thumbnail_url ? `<img class="thumb" src="${ev.thumbnail_url}" alt="">` : ""}
                    <div>
                        <div><strong>${escapeHtml(ev.label)}</strong> (${Math.round((ev.confidence || 0) * 100)}%)</div>
                        <div class="hint">${escapeHtml(ev.person_id || "")}${ev.quality_score ? ` · Q ${Number(ev.quality_score).toFixed(2)}` : ""}</div>
                    </div>
                </div>
                <div style="display:flex;gap:6px;align-items:center;">
                    ${ev.liveness ? `<span class="badge ${ev.liveness === "LIVE" ? "green" : "red"}">${escapeHtml(ev.liveness)}</span>` : ""}
                    <span class="badge green">recognised</span>
                </div>
            </div>
        `).join("");
    }

    function renderImageRagResults(dets) {
        $("live-count").textContent = `${dets.length} face(s) detected`;
        const box = $("events-list");
        if (!dets.length) {
            box.innerHTML = '<p class="hint">No faces detected in this image.</p>';
            return;
        }
        box.innerHTML = dets.map((d) => {
            const topMatches = (d.rag_matches || [])
                .map((m) => `${escapeHtml(m.label)} (${Math.round(m.similarity * 100)}%)`)
                .join(", ");
            const cls =
                d.status === "recognised" ? "green" :
                d.status === "unknown" ? "orange" :
                d.status === "spoof" ? "red" : "";
            const fiqaStr = d.quality && d.quality.fiqa_score !== null ? ` · FIQA ${d.quality.fiqa_score}` : "";
            const normStr = d.quality && d.quality.embedding_norm ? ` · ||e||=${d.quality.embedding_norm}` : "";
            return `
                <div class="event-item">
                    <div>
                        <div><strong>Face #${d.face_index}: ${escapeHtml(d.label)}</strong></div>
                        <div class="hint">Q ${Number(d.quality_score || 0).toFixed(2)}${fiqaStr}${normStr} · Blur ${d.sharpness} · Frontal: ${d.is_frontal ? "Yes" : "No"}</div>
                        ${topMatches ? `<div class="hint">RAG Top-K: ${topMatches}</div>` : ""}
                    </div>
                    <div style="display:flex;gap:6px;align-items:center;">
                        ${_livenessPill(d.liveness)}
                        <span class="badge ${cls}">${escapeHtml(d.status)}</span>
                    </div>
                </div>
            `;
        }).join("");
    }

    // ── Enrollment & Multi-Sample RAG Gallery ─────────────────────────────────
    let enrollFile = null;
    $("enroll-file").addEventListener("change", (e) => {
        enrollFile = e.target.files[0] || null;
        $("enroll-file-label").textContent = enrollFile ? enrollFile.name : "Upload face photo...";
        $("btn-enroll-photo").disabled = !enrollFile;
    });

    function showEnrollFeedback(msg, isErr = false) {
        const el = $("enroll-feedback");
        el.textContent = msg;
        el.className = "feedback" + (isErr ? " err" : "");
        el.classList.remove("hidden");
        setTimeout(() => el.classList.add("hidden"), 4000);
    }

    $("btn-enroll-photo").addEventListener("click", async () => {
        if (!enrollFile) return;
        const fd = new FormData();
        fd.append("file", enrollFile);
        const name = $("enroll-name").value.trim();
        const role = $("enroll-role").value.trim();
        if (name) fd.append("label", name);
        if (role) fd.append("role", role);

        const res = await fetch("/api/identities/enroll", { method: "POST", body: fd });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            showEnrollFeedback(data.detail || "Enrollment failed.", true);
            return;
        }
        showEnrollFeedback(`Enrolled ${data.identity.label} (${data.person_id})`);
        $("enroll-name").value = "";
        $("enroll-role").value = "";
        enrollFile = null;
        $("enroll-file").value = "";
        $("enroll-file-label").textContent = "Upload face photo...";
        $("btn-enroll-photo").disabled = true;
        refreshGallery();
    });

    $("btn-enroll-snapshot").addEventListener("click", async () => {
        const name = $("enroll-name").value.trim();
        const role = $("enroll-role").value.trim();

        if (activeServerStreamId) {
            const qs = new URLSearchParams();
            if (name) qs.set("label", name);
            if (role) qs.set("role", role);
            const res = await fetch(`/api/streams/${activeServerStreamId}/snapshot?${qs.toString()}`, {
                method: "POST",
            });
            const data = await res.json().catch(() => ({}));
            if (!res.ok) {
                showEnrollFeedback(data.detail || "Snapshot failed.", true);
                return;
            }
            showEnrollFeedback(`Enrolled ${data.identity.label}`);
            refreshGallery();
            return;
        }

        const video = $("webcam-video");
        if (webcamStream && video.videoWidth) {
            captureCanvas.width = video.videoWidth;
            captureCanvas.height = video.videoHeight;
            captureCtx.drawImage(video, 0, 0);
            captureCanvas.toBlob(async (blob) => {
                const fd = new FormData();
                fd.append("file", blob, "snapshot.jpg");
                if (name) fd.append("label", name);
                if (role) fd.append("role", role);
                const res = await fetch("/api/identities/enroll", { method: "POST", body: fd });
                const data = await res.json().catch(() => ({}));
                if (!res.ok) {
                    showEnrollFeedback(data.detail || "Snapshot enroll failed.", true);
                    return;
                }
                showEnrollFeedback(`Enrolled ${data.identity.label}`);
                $("enroll-name").value = "";
                $("enroll-role").value = "";
                refreshGallery();
            }, "image/jpeg", 0.92);
        }
    });

    $("add-sample-input").addEventListener("change", async (e) => {
        const file = e.target.files[0];
        const pid = addSamplePersonId;
        addSamplePersonId = null;
        e.target.value = "";
        if (!file || !pid) return;

        const fd = new FormData();
        fd.append("file", file);
        const res = await fetch(`/api/identities/${pid}/add-photo`, { method: "POST", body: fd });
        const data = await res.json().catch(() => ({}));
        if (!res.ok) {
            showEnrollFeedback(data.detail || "Add sample failed.", true);
            return;
        }
        showEnrollFeedback(`Added sample to ${data.identity.label} (${data.identity.sample_count} samples)`);
        refreshGallery();
    });

    $("btn-refresh-gallery").addEventListener("click", refreshGallery);

    async function refreshGallery() {
        try {
            const [idRes, pendRes] = await Promise.all([
                fetch("/api/identities"),
                fetch("/api/pending"),
            ]);
            const idData = await idRes.json();
            const pendData = await pendRes.json();

            if (idData.stats) updateStatsPills(idData.stats);
            renderIdentities(idData.identities || []);
            renderPending(pendData.pending || []);
        } catch {}
    }

    function renderIdentities(items) {
        const list = $("gallery-list");
        if (!items.length) {
            list.innerHTML = '<p class="hint">No identities enrolled yet.</p>';
            return;
        }
        list.innerHTML = items.map((p) => {
            const n = p.sample_count ?? p.face_count ?? 1;
            const modeLabel = p.retrieval_mode || "quality_weighted_centroid";
            return `
                <div class="person-card">
                    ${p.thumbnail_url ? `<img class="thumb" src="${p.thumbnail_url}?t=${Date.now()}" alt="">` : '<div class="thumb"></div>'}
                    <div class="person-info">
                        <div class="person-name">${escapeHtml(p.label)}</div>
                        <div class="person-meta">${escapeHtml(p.person_id)} · ${n} sample${n === 1 ? "" : "s"} · ${escapeHtml(modeLabel)}${p.role ? " · " + escapeHtml(p.role) : ""}</div>
                    </div>
                    <div class="person-actions">
                        <button class="icon-btn" title="Add another angle/photo" onclick="window.__addSample('${p.person_id}')">+ Sample</button>
                        <button class="icon-btn" onclick="window.__editPerson('${p.person_id}', '${escapeAttr(p.label)}', '${escapeAttr(p.role || "")}')">Edit</button>
                        <button class="icon-btn del" onclick="window.__deletePerson('${p.person_id}')">Del</button>
                    </div>
                </div>
            `;
        }).join("");
    }

    function renderPending(items) {
        const list = $("pending-list");
        $("count-pending").textContent = items.length;
        if (!items.length) {
            list.innerHTML = '<p class="hint">No unknown faces queued.</p>';
            return;
        }
        list.innerHTML = items.map((req) => `
            <div class="person-card">
                <img class="thumb" src="${req.thumbnail_url}" alt="">
                <div class="person-info">
                    <input class="input" id="pend-name-${req.req_id}" type="text" placeholder="Enter name..." style="padding:4px 6px;font-size:0.78rem;">
                    <div class="person-meta">${req.vector_count} vecs captured</div>
                </div>
                <div class="person-actions">
                    <button class="icon-btn" onclick="window.__approvePending('${req.req_id}')">Save</button>
                    <button class="icon-btn del" onclick="window.__rejectPending('${req.req_id}')">×</button>
                </div>
            </div>
        `).join("");
    }

    window.__addSample = (pid) => {
        addSamplePersonId = pid;
        $("add-sample-input").click();
    };

    window.__editPerson = (pid, label, role) => {
        editingPersonId = pid;
        $("rename-pid-text").textContent = pid;
        $("rename-label-input").value = label;
        $("rename-role-input").value = role;
        $("rename-modal").classList.remove("hidden");
    };

    $("btn-rename-cancel").addEventListener("click", () => {
        $("rename-modal").classList.add("hidden");
        editingPersonId = null;
    });

    $("btn-rename-save").addEventListener("click", async () => {
        if (!editingPersonId) return;
        await fetch(`/api/identities/${editingPersonId}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({
                label: $("rename-label-input").value.trim(),
                role: $("rename-role-input").value.trim(),
            }),
        });
        $("rename-modal").classList.add("hidden");
        editingPersonId = null;
        refreshGallery();
    });

    window.__deletePerson = async (pid) => {
        await fetch(`/api/identities/${pid}`, { method: "DELETE" });
        refreshGallery();
    };

    window.__approvePending = async (reqId) => {
        const inp = $(`pend-name-${reqId}`);
        const label = inp ? inp.value.trim() : "";
        if (!label) {
            alert("Enter a name first.");
            return;
        }
        await fetch(`/api/pending/${reqId}/approve`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ label }),
        });
        refreshGallery();
    };

    window.__rejectPending = async (reqId) => {
        await fetch(`/api/pending/${reqId}`, { method: "DELETE" });
        refreshGallery();
    };

    function escapeHtml(s) {
        return String(s || "").replace(/[&<>"']/g, (c) => ({
            "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
        }[c]));
    }
    function escapeAttr(s) {
        return String(s || "").replace(/['"\\]/g, "\\$&");
    }

    // Init
    refreshHealth();
    refreshGallery();
    setInterval(refreshHealth, 10000);
})();
