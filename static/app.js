const TOTAL_CELLS = 9;

// Exact WxH presets per aspect/quality shared by image save and Animation Studio.
// All values stay within the server's 8192-px cap; 21:9 is 7:3 so 8K is 8064x3456
// rather than 10080x4320.
const RES_PRESETS = {
    '4:3':  { 'sd': [640, 480],  'hd': [1024, 768],  'fullhd': [1440, 1080], '4k': [2880, 2160],  '8k': [5760, 4320] },
    '16:9': { 'sd': [640, 360],  'hd': [1280, 720],  'fullhd': [1920, 1080], '4k': [3840, 2160],  '8k': [7680, 4320] },
    '21:9': { 'sd': [1120, 480], 'hd': [1680, 720],  'fullhd': [2520, 1080], '4k': [5040, 2160],  '8k': [8064, 3456] },
    '1:1':  { 'sd': [480, 480],  'hd': [720, 720],   'fullhd': [1080, 1080], '4k': [2160, 2160],  '8k': [4320, 4320] },
    '9:16': { 'sd': [360, 640],  'hd': [720, 1280],  'fullhd': [1080, 1920], '4k': [2160, 3840],  '8k': [4320, 7680] },
};

// Cache of the last fetched grid so saveParams can build the JSON client-side.
let gridData = [];

function fileTimestamp() {
    const d = new Date();
    const p = n => String(n).padStart(2, '0');
    return `${d.getFullYear()}${p(d.getMonth() + 1)}${p(d.getDate())}_` +
           `${p(d.getHours())}${p(d.getMinutes())}${p(d.getSeconds())}`;
}

// Saves a blob with the system save dialog (File System Access API).
// Falls back to a regular download on Firefox/Safari.
async function saveBlobLocally(blob, suggestedName) {
    if ('showSaveFilePicker' in window) {
        try {
            const handle = await window.showSaveFilePicker({ suggestedName });
            const writable = await handle.createWritable();
            await writable.write(blob);
            await writable.close();
            return;
        } catch (err) {
            if (err.name === 'AbortError') throw err; // user cancelled — abort
            // any other error: fall through to download fallback
        }
    }
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = suggestedName;
    document.body.appendChild(a);
    a.click();
    a.remove();
    // Revoking synchronously can cancel the download before the browser
    // has started reading the blob (Firefox).
    setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// POSTs JSON and returns the parsed response, throwing with the server's
// {"error": ...} message on failure.
async function postJSON(url, body) {
    const res = await fetch(url, {
        method: 'POST',
        headers: {'Content-Type': 'application/json'},
        body: body === undefined ? undefined : JSON.stringify(body)
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok || data.error) {
        throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
}

async function fetchGrid() {
    showLoading(true);
    try {
        const res = await fetch('/api/grid');
        const data = await res.json();
        renderGrid(data.cells);
    } catch (err) {
        alert('Failed to load grid: ' + err.message);
    } finally {
        showLoading(false);
    }
}

function renderGrid(cells) {
    stopAllPreviews();
    gridGeneration++;
    gridData = cells;
    const grid = document.getElementById('grid');
    grid.innerHTML = '';

    cells.forEach((cell, i) => {
        const cellDiv = document.createElement('div');
        cellDiv.className = 'cell';

        const img = document.createElement('img');
        img.src = cell.image || '';
        img.className = 'cell-img';
        img.onclick = () => evolve(i);

        const btnContainer = document.createElement('div');
        btnContainer.className = 'cell-buttons';

        const lockBtn = document.createElement('button');
        lockBtn.className = cell.locked ? 'btn btn-locked' : 'btn';
        lockBtn.innerText = cell.locked ? '🔒' : '🔓';
        lockBtn.onclick = () => toggleLock(i);

        const loadBtn = document.createElement('button');
        loadBtn.className = 'btn';
        loadBtn.innerText = '📂';
        loadBtn.title = 'Load Parameters';
        loadBtn.onclick = () => loadParams(i);

        const saveParamBtn = document.createElement('button');
        saveParamBtn.className = 'btn';
        saveParamBtn.innerText = '🧬';
        saveParamBtn.title = 'Save Parameters';
        saveParamBtn.onclick = () => saveParams(i);

        const saveImgBtn = document.createElement('button');
        saveImgBtn.className = 'btn';
        saveImgBtn.innerText = '🖼️';
        saveImgBtn.title = 'Save Image';
        saveImgBtn.onclick = () => saveImage(i);

        const undoBtn = document.createElement('button');
        undoBtn.className = 'btn';
        undoBtn.innerText = '↩️';
        undoBtn.title = 'Undo (restore previous genome)';
        undoBtn.onclick = () => undoCell(i);

        const uploadBtn = document.createElement('button');
        uploadBtn.className = 'btn';
        uploadBtn.innerText = '📤';
        uploadBtn.title = 'Upload & Reverse Engineer';
        uploadBtn.onclick = () => uploadImage(i);

        btnContainer.appendChild(lockBtn);
        btnContainer.appendChild(uploadBtn);
        btnContainer.appendChild(loadBtn);
        btnContainer.appendChild(saveParamBtn);
        btnContainer.appendChild(saveImgBtn);
        btnContainer.appendChild(undoBtn);

        const previewBtn = document.createElement('button');
        previewBtn.type = 'button';
        previewBtn.className = 'preview-btn';
        previewBtn.innerText = '▶';
        previewBtn.title = 'Preview live motion (Animation Studio settings)';
        previewBtn.onclick = () => togglePreview(i, img, previewBtn);

        const topLeft = document.createElement('div');
        topLeft.className = 'cell-top-left';

        const numLabel = document.createElement('span');
        numLabel.className = 'cell-number';
        numLabel.innerText = String(i);
        topLeft.appendChild(numLabel);

        const badge = strengthBadge(cell.strength);
        if (badge) topLeft.appendChild(badge);

        cellDiv.appendChild(img);
        cellDiv.appendChild(previewBtn);
        cellDiv.appendChild(topLeft);
        cellDiv.appendChild(btnContainer);

        grid.appendChild(cellDiv);
    });
}

// ---- Live motion preview (per cell) ----
// One loop of the cell's live motion (Animation Studio settings), rendered
// by the server at grid size and played at a low frame rate. Playing
// previews re-render when the motion settings change.

const PREVIEW_FPS = 16;
const MAX_PREVIEW_CACHE = 18;
const PREVIEW_REFRESH_DELAY = 350; // ms of quiet before re-rendering
const previewCache = new Map();   // JSON [genome, motion] -> frame data URLs
// cell index -> {img, btn, timer, frames, k, dir}; dir is the cell's
// random drift direction, kept while other settings change.
const previewPlayers = new Map();
// Bumped on every grid render: a preview that finishes loading after the
// grid was rebuilt must not play into the replaced elements.
let gridGeneration = 0;
// Bumped on every settings refresh, so only the latest one is applied.
let previewRefreshToken = 0;
let previewRefreshTimer = null;

function motionIsStill(m) {
    return !(m.flow > 0 || m.drift > 0 || m.color > 0 || m.morph > 0 ||
        (m.camera > 0 && m.cam_amp > 0) || m.sun_orbit > 0 || m.advect > 0 || m.waves > 0);
}

// The motion a cell previews with: if this cell is queued as a source in the
// Animation Studio, use that source's own motion settings; otherwise fall back
// to the most recently edited (or first) source's motion.
function previewMotionFor(index, dir) {
    const pos = animSources.indexOf(index);
    const srcPos = pos >= 0 ? pos : Math.min(lastEditedSourcePos, animMotions.length - 1);
    const raw = animMotions[srcPos] || defaultSourceMotion();
    const d = (raw.drift_random && raw.drift > 0) ? dir : raw.drift_dir;
    return toMotionSpec(raw, d);
}

async function fetchPreviewFrames(index, motion) {
    const imgFP = (gridData[index].image || '').slice(-32);
    const key = JSON.stringify([gridData[index].genome, motion, imgFP]);
    let frames = previewCache.get(key);
    if (!frames) {
        frames = (await postJSON('/api/preview-motion', { index, motion })).frames;
        previewCache.set(key, frames);
        if (previewCache.size > MAX_PREVIEW_CACHE) {
            previewCache.delete(previewCache.keys().next().value); // oldest
        }
    }
    return frames;
}

function stopAllPreviews() {
    previewPlayers.forEach(p => clearInterval(p.timer));
    previewPlayers.clear();
}

function stopPreview(index) {
    const p = previewPlayers.get(index);
    if (!p) return;
    clearInterval(p.timer);
    previewPlayers.delete(index);
    p.img.src = gridData[index].image || '';
    p.btn.innerText = '▶';
    p.btn.classList.remove('playing', 'updating');
}

async function togglePreview(index, img, btn) {
    if (previewPlayers.has(index)) {
        stopPreview(index);
        return;
    }
    const dir = randomDriftDirs(1)[0];
    const motion = previewMotionFor(index, dir);
    if (motionIsStill(motion)) {
        const pos = animSources.indexOf(index);
        const srcIdx = pos >= 0 ? pos : Math.min(lastEditedSourcePos, animSources.length - 1);
        const which = sourceLabel(srcIdx, animSources.length).replace(':', '');
        alert(`Live motion for ${which} is set to Still. Pick a motion in the Animation Studio to preview it.`);
        return;
    }
    const gen = gridGeneration;
    btn.disabled = true;
    btn.innerText = '⏳';
    let frames;
    try {
        frames = await fetchPreviewFrames(index, motion);
    } catch (err) {
        if (gen === gridGeneration) {
            btn.disabled = false;
            btn.innerText = '▶';
        }
        alert('Preview failed: ' + err.message);
        return;
    }
    if (gen !== gridGeneration) return;
    btn.disabled = false;

    const p = { img, btn, frames, k: 0, dir };
    img.src = frames[0];
    btn.innerText = '■';
    btn.classList.add('playing');
    p.timer = setInterval(() => {
        p.k = (p.k + 1) % p.frames.length;
        p.img.src = p.frames[p.k];
    }, 1000 / PREVIEW_FPS);
    previewPlayers.set(index, p);
}

function schedulePreviewRefresh() {
    if (!previewPlayers.size) return;
    clearTimeout(previewRefreshTimer);
    previewRefreshTimer = setTimeout(refreshPreviews, PREVIEW_REFRESH_DELAY);
}

// Re-renders every playing preview with its resolved source motion settings.
// Each playing cell keeps playing (button pulsing) until its new loop arrives,
// or stops if its source motion is switched to Still.
function refreshPreviews() {
    const token = ++previewRefreshToken;
    const gen = gridGeneration;
    previewPlayers.forEach(async (p, index) => {
        const motion = previewMotionFor(index, p.dir);
        if (motionIsStill(motion)) {
            stopPreview(index);
            return;
        }
        p.btn.classList.add('updating');
        try {
            const frames = await fetchPreviewFrames(index, motion);
            if (token !== previewRefreshToken || gen !== gridGeneration || previewPlayers.get(index) !== p) return;
            p.frames = frames;
            p.k %= frames.length;
        } catch (err) {
            console.error('Preview refresh failed:', err);
        }
        if (token === previewRefreshToken) p.btn.classList.remove('updating');
    });
}

// Mutation strength tiers assigned by the server's slotStrengths
// (gentle 0.5 / normal 1.0 / wild 2.5). 0 = not bred by an evolve step.
function strengthBadge(strength) {
    let tier;
    if (!strength) return null;
    if (strength < 1) tier = 'gentle';
    else if (strength > 1) tier = 'wild';
    else tier = 'normal';
    const badge = document.createElement('span');
    badge.className = 'strength-badge strength-' + tier;
    badge.innerText = tier;
    badge.title = `Bred at mutation strength ${strength}×`;
    return badge;
}

async function evolve(index) {
    const lockEl = document.getElementById('evolve-lock-mode');
    const lock_mode = lockEl ? lockEl.value : 'none';
    showLoading(true);
    try {
        await postJSON('/api/evolve', {clicked_index: index, lock_mode});
    } catch (err) {
        showLoading(false);
        alert('Evolve failed: ' + err.message);
        return;
    }
    await fetchGrid();
}

async function generateAll() {
    const archEl = document.getElementById('world-archetype');
    const archetype = archEl ? archEl.value : 'mixed';
    showLoading(true);
    try {
        await postJSON('/api/generate-all', {archetype});
    } catch (err) {
        showLoading(false);
        alert('Generate failed: ' + err.message);
        return;
    }
    await fetchGrid();
}

async function toggleLock(index) {
    try {
        await postJSON('/api/toggle-lock', {index});
    } catch (err) {
        alert('Lock toggle failed: ' + err.message);
        return;
    }
    await fetchGrid();
}

function updateSaveImageSizeInfo() {
    const aspect = document.getElementById('save-img-aspect').value;
    const quality = document.getElementById('save-img-quality').value;
    const preset = RES_PRESETS[aspect] && RES_PRESETS[aspect][quality];
    const info = document.getElementById('save-img-size-info');
    if (info) {
        info.innerText = preset ? `${preset[0]}x${preset[1]}` : 'invalid';
    }
    return preset;
}

function promptSaveImageOptions(index) {
    const modal = document.getElementById('save-image-modal');
    const titleEl = document.getElementById('save-img-title');
    const aspectEl = document.getElementById('save-img-aspect');
    const qualityEl = document.getElementById('save-img-quality');
    const cancelBtn = document.getElementById('save-img-cancel');
    const confirmBtn = document.getElementById('save-img-confirm');

    if (titleEl) titleEl.innerText = `🖼️ Save Cell ${index} Image`;
    updateSaveImageSizeInfo();
    modal.classList.remove('hidden');

    return new Promise(resolve => {
        const cleanup = () => {
            modal.classList.add('hidden');
            aspectEl.removeEventListener('change', updateSaveImageSizeInfo);
            qualityEl.removeEventListener('change', updateSaveImageSizeInfo);
            cancelBtn.removeEventListener('click', onCancel);
            confirmBtn.removeEventListener('click', onConfirm);
            modal.removeEventListener('click', onBackdrop);
            document.removeEventListener('keydown', onKeyDown);
        };
        const onCancel = () => {
            cleanup();
            resolve(null);
        };
        const onConfirm = () => {
            const aspect = aspectEl.value;
            const quality = qualityEl.value;
            const preset = RES_PRESETS[aspect] && RES_PRESETS[aspect][quality];
            cleanup();
            resolve(preset ? { aspect, quality, width: preset[0], height: preset[1] } : null);
        };
        const onBackdrop = e => {
            if (e.target === modal) onCancel();
        };
        const onKeyDown = e => {
            if (e.key === 'Escape') {
                e.preventDefault();
                onCancel();
            } else if (e.key === 'Enter' && document.activeElement !== cancelBtn) {
                e.preventDefault();
                onConfirm();
            }
        };

        aspectEl.addEventListener('change', updateSaveImageSizeInfo);
        qualityEl.addEventListener('change', updateSaveImageSizeInfo);
        cancelBtn.addEventListener('click', onCancel);
        confirmBtn.addEventListener('click', onConfirm);
        modal.addEventListener('click', onBackdrop);
        document.addEventListener('keydown', onKeyDown);
        confirmBtn.focus();
    });
}

async function saveImage(index) {
    const choice = await promptSaveImageOptions(index);
    if (!choice) return;

    const { aspect, quality, width, height } = choice;
    const size = `${width}x${height}`;
    showLoading(true);
    try {
        const res = await fetch('/api/render-image', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ index, aspect, quality, width, height, size })
        });
        if (!res.ok) {
            const data = await res.json().catch(() => ({}));
            throw new Error(data.error || `HTTP ${res.status}`);
        }
        const blob = await res.blob();
        const w = res.headers.get('X-Image-Width') || String(width);
        const h = res.headers.get('X-Image-Height') || String(height);
        const name = `image_${String(index).padStart(4, '0')}_${w}x${h}_${fileTimestamp()}.png`;
        await saveBlobLocally(blob, name);
    } catch (err) {
        if (err.name !== 'AbortError') alert('Save failed: ' + err.message);
    } finally {
        showLoading(false);
    }
}

async function undoCell(index) {
    try {
        await postJSON('/api/undo', {index});
    } catch (err) {
        alert('Undo failed: ' + err.message);
        return;
    }
    await fetchGrid();
}

async function saveParams(index) {
    // Fetch the FULL genome (luma reference included) on demand — the grid
    // response strips it to keep payloads small.
    showLoading(true);
    let genome;
    try {
        const data = await postJSON('/api/get-genome', {index});
        showLoading(false);
        genome = data.genome;
    } catch (err) {
        showLoading(false);
        alert('Failed to fetch genome: ' + err.message);
        return;
    }
    const saved = {
        version: '1.3',
        cell_index: index,
        timestamp: new Date().toISOString().replace('T', ' ').substring(0, 19),
        genome: genome
    };
    const blob = new Blob([JSON.stringify(saved, null, 2)], { type: 'application/json' });
    const name = `genome_${String(index).padStart(4, '0')}_${fileTimestamp()}.json`;
    try {
        await saveBlobLocally(blob, name);
    } catch (err) {
        if (err.name !== 'AbortError') alert('Save failed: ' + err.message);
    }
}

async function loadParams(index) {
    let file = null;

    // Preferred: native open-file dialog.
    if ('showOpenFilePicker' in window) {
        try {
            const [handle] = await window.showOpenFilePicker({
                types: [{
                    description: 'Genome JSON',
                    accept: { 'application/json': ['.json'] }
                }],
                multiple: false
            });
            file = await handle.getFile();
        } catch (err) {
            if (err.name === 'AbortError') return; // user cancelled
            // other errors: fall through to fallback picker
        }
    }

    // Fallback: classic <input type="file">.
    if (!file) {
        file = await new Promise(resolve => {
            const input = document.createElement('input');
            input.type = 'file';
            input.accept = '.json,application/json';
            input.onchange = e => resolve(e.target.files[0] || null);
            input.oncancel = () => resolve(null);
            input.click();
        });
    }
    if (!file) return;

    let saved;
    try {
        saved = JSON.parse(await file.text());
    } catch (e) {
        alert('Not a valid JSON file: ' + e.message);
        return;
    }

    showLoading(true);
    try {
        await postJSON('/api/load-params', { index, saved });
        await fetchGrid();
    } catch (err) {
        alert('Request failed: ' + err.message);
    } finally {
        showLoading(false);
    }
}

async function uploadImage(index) {
    // File picker MUST be triggered directly from user gesture (no prompts before it)
    const input = document.createElement('input');
    input.type = 'file';
    input.accept = 'image/*,.bmp,.png,.jpg,.jpeg,.gif';

    input.onchange = async (e) => {
        const file = e.target.files[0];
        if (!file) return;

        // NOW ask for method (accepts number or name)
        const methodInput = prompt(
            'Select processing method:\n\n' +
            'Options:\n' +
            '  1 = brute     - Brute Force Search (tries many random genomes)\n' +
            '  2 = hillclimb - Hill Climbing Optimization (refines parameters)\n' +
            '  3 = estimate  - Frequency Analysis + Fine-tune (analyzes FFT)\n' +
            '  4 = precise   - Deterministic parameter fitting (instant, best texture match)\n' +
            '  5 = match     - Phase-preserving match (best visual similarity)\n\n' +
            'Type: 1-5 OR brute, hillclimb, estimate, precise, match',
            '3'
        );
        if (!methodInput) return;

        // Normalize input (trim + lowercase)
        const cleaned = methodInput.trim().toLowerCase();

        // Map number or name to method
        let method = '';
        if (cleaned === '1' || cleaned === 'brute') {
            method = 'brute';
        } else if (cleaned === '2' || cleaned === 'hillclimb') {
            method = 'hillclimb';
        } else if (cleaned === '3' || cleaned === 'estimate') {
            method = 'estimate';
        } else if (cleaned === '4' || cleaned === 'precise') {
            method = 'precise';
        } else if (cleaned === '5' || cleaned === 'match') {
            method = 'match';
        } else {
            alert('Invalid method. Please use 1-5 or brute, hillclimb, estimate, precise, match.');
            return;
        }

        let iterations = 500;
        if (method === 'brute') {
            iterations = parseInt(prompt('Number of candidates to try (100-5000):', '1000')) || 1000;
        } else {
            iterations = parseInt(prompt('Number of optimization iterations (100-3000):', '500')) || 500;
        }

        // Upload and process
        const formData = new FormData();
        formData.append('image', file);
        formData.append('cellIndex', index.toString());
        formData.append('method', method);
        formData.append('iterations', iterations.toString());

        showLoading(true);
        const loadingText = document.getElementById('loading-text');
        if (loadingText) {
            loadingText.innerText =
                `Processing with ${method} (${iterations} iterations)...\nThis may take 10-60 seconds.`;
        }

        try {
            const res = await fetch('/api/upload-image', {
                method: 'POST',
                body: formData
            });
            const data = await res.json().catch(() => ({}));

            showLoading(false);
            if (loadingText) loadingText.innerText = '';

            if (!res.ok || data.error) {
                alert('Error: ' + (data.error || `HTTP ${res.status}`));
            } else {
                await fetchGrid();
                const g = data.genome;
                alert(
                    `Reverse Engineering Complete!\n\n` +
                    `Method: ${data.method}\n` +
                    `Iterations: ${data.iterations}\n` +
                    `Similarity: ${data.similarity.toFixed(1)}%\n\n` +
                    `Genome:\n` +
                    `  Seed: ${g.seed}\n` +
                    `  Exponent: ${g.exponent.toFixed(3)}\n` +
                    `  Band Limit: ${g.band_limit.toFixed(3)}\n` +
                    `  Axis Stretch: ${g.axis_stretch.toFixed(3)}\n` +
                    `  Gamma: ${g.gamma.toFixed(3)}\n` +
                    `  Colorfulness: ${g.colorfulness.toFixed(3)}\n` +
                    `  Mutation Rate: ${g.mutation_rate.toFixed(4)}\n` +
                    `  Mutation Power: ${g.mutation_power.toFixed(2)}\n\n` +
                    `Palette:\n` +
                    `  Pal A: ${g.pal_a.map(v => v.toFixed(2)).join(', ')}\n` +
                    `  Pal B: ${g.pal_b.map(v => v.toFixed(2)).join(', ')}\n` +
                    `  Pal C: ${g.pal_c.map(v => v.toFixed(2)).join(', ')}\n` +
                    `  Pal D: ${g.pal_d.map(v => v.toFixed(2)).join(', ')}`
                );
            }
        } catch (err) {
            showLoading(false);
            if (loadingText) loadingText.innerText = '';
            alert('Request failed: ' + err.message);
        }
    };

    // Trigger file picker immediately (within user gesture)
    input.click();
}

function showLoading(show) {
    let overlay = document.getElementById('loading-overlay');
    if (!overlay) {
        overlay = document.createElement('div');
        overlay.id = 'loading-overlay';
        overlay.className = 'loading-overlay';
        overlay.innerHTML = `
            <div style="text-align:center;">
                <div class="spinner"></div>
                <div id="loading-text" style="margin-top:15px; color:#8b5cf6;"></div>
            </div>
        `;
        document.body.appendChild(overlay);
    }
    overlay.style.display = show ? 'flex' : 'none';
    if (!show) {
        document.getElementById('loading-text').textContent = '';
    }
}

function updateRenderProgressUI(done, total) {
    const safeTotal = Math.max(0, Number(total) || 0);
    const safeDone = Math.max(0, Math.min(safeTotal || Number(done) || 0, Number(done) || 0));
    const pct = safeTotal > 0 ? Math.min(100, Math.round((safeDone * 100) / safeTotal)) : 0;
    const label = `Rendering: frame ${safeDone} from ${safeTotal}`;

    const statusEl = document.getElementById('render-status');
    const barEl = document.getElementById('render-bar');
    const infoEl = document.getElementById('render-info');
    if (statusEl) statusEl.innerText = label;
    if (barEl) barEl.value = pct;
    if (infoEl) infoEl.innerText = `${pct}%`;

    const loadingText = document.getElementById('loading-text');
    if (loadingText) {
        let wrap = loadingText.querySelector('.overlay-progress');
        if (!wrap) {
            loadingText.textContent = '';
            wrap = document.createElement('div');
            wrap.className = 'overlay-progress';
            const header = document.createElement('div');
            header.className = 'progress-header';
            const lblSpan = document.createElement('span');
            lblSpan.className = 'overlay-progress-label';
            const pctSpan = document.createElement('span');
            pctSpan.className = 'progress-percent overlay-progress-pct';
            header.appendChild(lblSpan);
            header.appendChild(pctSpan);
            const prog = document.createElement('progress');
            prog.className = 'progress-line overlay-progress-bar';
            prog.max = 100;
            prog.value = 0;
            wrap.appendChild(header);
            wrap.appendChild(prog);
            loadingText.appendChild(wrap);
        }
        wrap.querySelector('.overlay-progress-label').textContent = label;
        wrap.querySelector('.overlay-progress-pct').textContent = `${pct}%`;
        wrap.querySelector('.overlay-progress-bar').value = pct;
    }
}

// ============================================================================
// RENDERER FEATURE TOGGLES
// ============================================================================

const FEATURE_IDS = ['transform', 'relief', 'spikes', 'chroma', 'cone',
                     'domain_warp', 'symmetry', 'anchor_palette', 'lch_palette', 'layers', 'cellular', 'lic', 'rd',
                     'curl_flow', 'isolines', 'iridescence',
                     'erosion', 'volumetric', 'turing', 'fracture', 'wavetank',
                     'pbr', 'splat', 'refract', 'optics'];

async function loadFeatures() {
    try {
        const res = await fetch('/api/features');
        applyFeatureCheckboxes(await res.json());
    } catch (err) {
        console.error('Failed to load feature settings:', err);
    }
}

function applyFeatureCheckboxes(f) {
    FEATURE_IDS.forEach(id => {
        const cb = document.getElementById('feat-' + id);
        if (cb && typeof f[id] === 'boolean') cb.checked = f[id];
    });
}

function setupFeatures() {
    FEATURE_IDS.forEach(id => {
        const cb = document.getElementById('feat-' + id);
        if (!cb) return;
        cb.onchange = async () => {
            // Build the full toggle state from all checkboxes.
            const payload = {};
            FEATURE_IDS.forEach(k => {
                const el = document.getElementById('feat-' + k);
                if (el) payload[k] = el.checked;
            });
            try {
                await fetch('/api/features', {
                    method: 'POST',
                    headers: {'Content-Type': 'application/json'},
                    body: JSON.stringify(payload)
                });
            } catch (err) {
                alert('Failed to save feature settings: ' + err.message);
            }
        };
    });
}

document.getElementById('generate-btn').onclick = generateAll;
setupFeatures();
loadFeatures();
fetchGrid();

// ============================================================================
// ANIMATION STUDIO
// ============================================================================

// Ordered keyframe cells for the animation. Two cells is the default; up
// to MAX_ANIM_SOURCES unique cells (the whole grid) can be chained, each
// appearing once.
const MAX_ANIM_SOURCES = TOTAL_CELLS;

const DRIFT_DIR_LABELS = [
    '→ East', '↗ North-east', '↑ North', '↖ North-west',
    '← West', '↙ South-west', '↓ South', '↘ South-east',
];
const DRIFT_SHORT_ARROWS = ['→E', '↗NE', '↑N', '↖NW', '←W', '↙SW', '↓S', '↘SE'];
const CAMERA_NAMES = ['', 'Orbit', 'Dolly', '∞Zoom'];

const MOTION_PRESETS = {
    still:       { flow: 0,    drift: 0, color: 0, morph: 0,    camera: 0, cam_amp: 1,    sun_orbit: 0, advect: 0,    waves: 0 },
    gentle:      { flow: 0.5,  drift: 1, color: 0, morph: 0.5,  camera: 0, cam_amp: 1,    sun_orbit: 0, advect: 0,    waves: 0 },
    flowing:     { flow: 1.5,  drift: 1, color: 1, morph: 1,    camera: 0, cam_amp: 1,    sun_orbit: 0, advect: 0.75, waves: 0 },
    psychedelic: { flow: 2.5,  drift: 2, color: 3, morph: 2,    camera: 2, cam_amp: 1.25, sun_orbit: 1, advect: 1.25, waves: 1.5 },
    orbit3d:     { flow: 0.25, drift: 0, color: 0, morph: 0.25, camera: 1, cam_amp: 1.5,  sun_orbit: 1, advect: 0,    waves: 0 },
    golden:      { flow: 0,    drift: 0, color: 0, morph: 0.25, camera: 2, cam_amp: 0.75, sun_orbit: 1, advect: 0,    waves: 0 },
    infzoom:     { flow: 0.25, drift: 0, color: 0, morph: 0.5,  camera: 3, cam_amp: 1,    sun_orbit: 0, advect: 0,    waves: 0 },
    ocean:       { flow: 0.5,  drift: 0, color: 0, morph: 0.25, camera: 1, cam_amp: 0.75, sun_orbit: 1, advect: 0.5,  waves: 1.5 },
};

const MOTION_PRESET_LIST = [
    ['still', 'Still'],
    ['gentle', 'Gentle'],
    ['flowing', 'Flowing'],
    ['psychedelic', 'Psychedelic'],
    ['orbit3d', '3D Orbit'],
    ['golden', 'Golden Hour'],
    ['infzoom', '∞ Zoom'],
    ['ocean', 'Wave & Sun'],
];

function defaultSourceMotion() {
    return {
        flow: 0.5,
        morph: 0.5,
        drift: 1,
        drift_dir: 0,
        drift_random: false,
        color: 0,
        camera: 0,
        cam_amp: 1,
        sun_orbit: 0,
        advect: 0,
        waves: 0,
    };
}

function clampNum(v, lo, hi, fallback) {
    const n = parseFloat(v);
    return Number.isFinite(n) ? Math.min(hi, Math.max(lo, n)) : fallback;
}

function sanitizeSourceMotion(raw) {
    const d = defaultSourceMotion();
    if (!raw || typeof raw !== 'object') return d;
    return {
        flow: clampNum(raw.flow, 0, 5, d.flow),
        morph: clampNum(raw.morph, 0, 3, d.morph),
        drift: Math.round(clampNum(raw.drift, 0, 8, d.drift)),
        drift_dir: ((Math.round(clampNum(raw.drift_dir, 0, 7, d.drift_dir)) % 8) + 8) % 8,
        drift_random: Boolean(raw.drift_random),
        color: Math.round(clampNum(raw.color, 0, 8, d.color)),
        camera: Math.round(clampNum(raw.camera, 0, 3, d.camera)),
        cam_amp: clampNum(raw.cam_amp, 0, 3, d.cam_amp),
        sun_orbit: Math.round(clampNum(raw.sun_orbit, 0, 4, d.sun_orbit)),
        advect: clampNum(raw.advect, 0, 3, d.advect),
        waves: clampNum(raw.waves, 0, 3, d.waves),
    };
}

function toMotionSpec(m, dirOverride) {
    return {
        flow: m.flow,
        drift: m.drift,
        drift_dir: dirOverride !== undefined ? dirOverride : m.drift_dir,
        color: m.color,
        morph: m.morph,
        camera: m.camera,
        cam_amp: m.cam_amp,
        sun_orbit: m.sun_orbit,
        advect: m.advect,
        waves: m.waves,
    };
}

let animSources = [0, 1];
let animMotions = [defaultSourceMotion(), defaultSourceMotion()];
let animMotionOpen = [true, true];
let lastEditedSourcePos = 0;

function syncAnimMotionArrays() {
    while (animMotions.length < animSources.length) {
        const last = animMotions[animMotions.length - 1];
        animMotions.push(last ? { ...last } : defaultSourceMotion());
    }
    if (animMotions.length > animSources.length) animMotions.length = animSources.length;
    while (animMotionOpen.length < animSources.length) animMotionOpen.push(true);
    if (animMotionOpen.length > animSources.length) animMotionOpen.length = animSources.length;
    if (lastEditedSourcePos >= animSources.length) {
        lastEditedSourcePos = Math.max(0, animSources.length - 1);
    }
}

function sourceLabel(pos, count) {
    const letter = String.fromCharCode(65 + pos);
    if (count === 1) return 'Source (loop):';
    if (pos === 0) return `Source ${letter} (Start):`;
    if (pos === count - 1) return `Source ${letter} (End):`;
    return `Source ${letter}:`;
}

function driftDirLabel(d) {
    return DRIFT_DIR_LABELS[d] || DRIFT_DIR_LABELS[0];
}

function matchingPresetKey(m) {
    for (const [key, p] of Object.entries(MOTION_PRESETS)) {
        if (m.flow === p.flow && m.drift === p.drift && m.color === p.color &&
            m.morph === p.morph && m.camera === p.camera && m.cam_amp === p.cam_amp &&
            m.sun_orbit === p.sun_orbit && m.advect === p.advect && m.waves === p.waves) {
            return key;
        }
    }
    return null;
}

function summarizeMotion(m) {
    const presetKey = matchingPresetKey(m);
    const driftTag = m.drift > 0
        ? (m.drift_random ? '🎲' : (DRIFT_SHORT_ARROWS[m.drift_dir] || '→E'))
        : '';
    if (presetKey) {
        const label = MOTION_PRESET_LIST.find(([k]) => k === presetKey)[1];
        return m.drift > 0 ? `${label} · Drift ${m.drift} ${driftTag}` : label;
    }
    const parts = [];
    if (m.flow > 0) parts.push(`Flow ${m.flow}`);
    if (m.morph > 0) parts.push(`Morph ${m.morph}`);
    if (m.drift > 0) parts.push(`Drift ${m.drift} ${driftTag}`);
    if (m.color > 0) parts.push(`Color ${m.color}`);
    if (m.camera > 0 && m.cam_amp > 0) parts.push(`${CAMERA_NAMES[m.camera] || 'Cam'} ${m.cam_amp}`);
    if (m.sun_orbit > 0) parts.push(`Sun ${m.sun_orbit}`);
    if (m.advect > 0) parts.push(`Pour ${m.advect}`);
    if (m.waves > 0) parts.push(`Waves ${m.waves}`);
    return parts.length ? parts.join(' · ') : 'Still';
}

function makeSelectControl(options, value) {
    const sel = document.createElement('select');
    options.forEach(([val, text]) => {
        const opt = document.createElement('option');
        opt.value = val;
        opt.innerText = text;
        sel.appendChild(opt);
    });
    sel.value = String(value);
    return sel;
}

function buildSourceMotionPanel(pos, toggleBtn) {
    const m = animMotions[pos];
    const panel = document.createElement('div');
    panel.className = 'motion-panel' + (animMotionOpen[pos] ? '' : ' hidden');

    const controls = {};
    const presetBtns = {};

    const syncCardUI = () => {
        toggleBtn.innerText = `${animMotionOpen[pos] ? '▾' : '▸'} Motion: ${summarizeMotion(m)}`;
        const activeKey = matchingPresetKey(m);
        Object.entries(presetBtns).forEach(([k, b]) => {
            b.classList.toggle('active', k === activeKey);
        });
        controls.flow.input.value = m.flow;
        controls.flow.val.innerText = parseFloat(m.flow).toString();
        controls.morph.input.value = m.morph;
        controls.morph.val.innerText = parseFloat(m.morph).toString();
        controls.drift.value = String(m.drift);
        controls.drift_dir.value = String(m.drift_dir);
        controls.drift_dir.disabled = m.drift_random;
        controls.drift_random.checked = m.drift_random;
        controls.color.value = String(m.color);
        controls.camera.value = String(m.camera);
        controls.cam_amp.input.value = m.cam_amp;
        controls.cam_amp.val.innerText = parseFloat(m.cam_amp).toString();
        controls.sun_orbit.value = String(m.sun_orbit);
        controls.advect.input.value = m.advect;
        controls.advect.val.innerText = parseFloat(m.advect).toString();
        controls.waves.input.value = m.waves;
        controls.waves.val.innerText = parseFloat(m.waves).toString();
    };

    const onChanged = () => {
        lastEditedSourcePos = pos;
        syncCardUI();
        schedulePreviewRefresh();
    };

    // 1. Live motion presets
    const presetRow = document.createElement('div');
    presetRow.className = 'form-row';
    const presetLbl = document.createElement('label');
    presetLbl.innerText = 'Live motion:';
    presetLbl.title = 'How this source cell moves on its own. Every motion completes whole cycles per cell hold, so a single-cell clip loops seamlessly.';
    const presetWrap = document.createElement('div');
    presetWrap.className = 'motion-presets';
    MOTION_PRESET_LIST.forEach(([key, text]) => {
        const b = document.createElement('button');
        b.type = 'button';
        b.className = 'btn';
        b.dataset.preset = key;
        b.innerText = text;
        b.onclick = () => {
            Object.assign(m, MOTION_PRESETS[key]);
            onChanged();
        };
        presetBtns[key] = b;
        presetWrap.appendChild(b);
    });
    presetRow.appendChild(presetLbl);
    presetRow.appendChild(presetWrap);
    panel.appendChild(presetRow);

    const addRangeRow = (field, labelText, titleText) => {
        const row = document.createElement('div');
        row.className = 'form-row';
        const lbl = document.createElement('label');
        lbl.innerText = labelText;
        lbl.title = titleText;
        const input = document.createElement('input');
        input.type = 'range';
        input.min = '0';
        input.max = '3';
        input.step = '0.25';
        input.value = m[field];
        const valSpan = document.createElement('span');
        valSpan.className = 'motion-val';
        valSpan.innerText = parseFloat(m[field]).toString();
        input.addEventListener('input', () => {
            m[field] = parseFloat(input.value) || 0;
            onChanged();
        });
        row.appendChild(lbl);
        row.appendChild(input);
        row.appendChild(valSpan);
        panel.appendChild(row);
        controls[field] = { input, val: valSpan };
    };

    // 2. Flow & 3. Shape-shift
    addRangeRow('flow', 'Flow:', 'The texture churns in place: fine detail boils faster than large shapes. Reaction-diffusion cells skip flow (it would flicker).');
    addRangeRow('morph', 'Shape-shift:', 'Forms and textures slowly transform and return: the shape genes (spectral slopes, stretch, rotation, warp...) breathe on their own cycles while the shapes wander. Reaction-diffusion and photo-matched cells skip it.');

    // 4. Drift (speed + dir + random)
    const driftRow = document.createElement('div');
    driftRow.className = 'form-row';
    const driftLbl = document.createElement('label');
    driftLbl.innerText = 'Drift:';
    driftLbl.title = 'The image glides through its endlessly repeating texture (symmetric images become a moving kaleidoscope). Speed = texture widths traveled per hold.';
    const driftSel = makeSelectControl([
        ['0', 'Off'],
        ['1', 'Slow (1 width per hold)'],
        ['2', 'Medium (2 widths)'],
        ['3', 'Fast (3 widths)'],
    ], m.drift);
    driftSel.onchange = () => {
        m.drift = parseInt(driftSel.value) || 0;
        onChanged();
    };
    const dirSel = makeSelectControl(DRIFT_DIR_LABELS.map((txt, idx) => [String(idx), txt]), m.drift_dir);
    dirSel.title = 'Drift direction';
    dirSel.onchange = () => {
        m.drift_dir = parseInt(dirSel.value) || 0;
        onChanged();
    };
    const rndLbl = document.createElement('label');
    rndLbl.className = 'inline-check';
    rndLbl.title = 'Pick a random drift direction on each render and each preview (consecutive random cells differ).';
    const rndCheck = document.createElement('input');
    rndCheck.type = 'checkbox';
    rndCheck.checked = m.drift_random;
    rndCheck.onchange = () => {
        m.drift_random = rndCheck.checked;
        onChanged();
    };
    rndLbl.appendChild(rndCheck);
    rndLbl.appendChild(document.createTextNode(' 🎲 Random'));
    driftRow.appendChild(driftLbl);
    driftRow.appendChild(driftSel);
    driftRow.appendChild(dirSel);
    driftRow.appendChild(rndLbl);
    panel.appendChild(driftRow);
    controls.drift = driftSel;
    controls.drift_dir = dirSel;
    controls.drift_random = rndCheck;

    // 5. Color cycle
    const colorRow = document.createElement('div');
    colorRow.className = 'form-row';
    const colorLbl = document.createElement('label');
    colorLbl.innerText = 'Color cycle:';
    colorLbl.title = 'The palette rotates through its colors (anchor ramps swing back and forth).';
    const colorSel = makeSelectControl([
        ['0', 'Off'],
        ['1', '1 cycle per hold'],
        ['2', '2 cycles per hold'],
        ['3', '3 cycles per hold'],
    ], m.color);
    colorSel.onchange = () => {
        m.color = parseInt(colorSel.value) || 0;
        onChanged();
    };
    colorRow.appendChild(colorLbl);
    colorRow.appendChild(colorSel);
    panel.appendChild(colorRow);
    controls.color = colorSel;

    // 6. Camera rig + cam_amp
    const camRow = document.createElement('div');
    camRow.className = 'form-row';
    const camLbl = document.createElement('label');
    camLbl.innerText = 'Camera rig:';
    camLbl.title = 'Virtual 2.5D camera rig: ray-marched height parallax orbit, cinematic dolly, or seamless Shepard fractal zoom.';
    const camSel = makeSelectControl([
        ['0', 'Off'],
        ['1', '2.5D Parallax Orbit'],
        ['2', 'Cinematic Dolly & Sway'],
        ['3', '∞ Infinite Shepard Zoom'],
    ], m.camera);
    camSel.onchange = () => {
        m.camera = parseInt(camSel.value) || 0;
        onChanged();
    };
    const camAmp = document.createElement('input');
    camAmp.type = 'range';
    camAmp.min = '0';
    camAmp.max = '3';
    camAmp.step = '0.25';
    camAmp.value = m.cam_amp;
    camAmp.title = 'Camera orbit amplitude / zoom octaves per loop';
    const camAmpVal = document.createElement('span');
    camAmpVal.className = 'motion-val';
    camAmpVal.innerText = parseFloat(m.cam_amp).toString();
    camAmp.addEventListener('input', () => {
        m.cam_amp = parseFloat(camAmp.value) || 0;
        onChanged();
    });
    camRow.appendChild(camLbl);
    camRow.appendChild(camSel);
    camRow.appendChild(camAmp);
    camRow.appendChild(camAmpVal);
    panel.appendChild(camRow);
    controls.camera = camSel;
    controls.cam_amp = { input: camAmp, val: camAmpVal };

    // 7. Sun orbit
    const sunRow = document.createElement('div');
    sunRow.className = 'form-row';
    const sunLbl = document.createElement('label');
    sunLbl.innerText = 'Sun orbit:';
    sunLbl.title = 'Sweeps the light azimuth and solar elevation across terrain shadows, Fresnel water glints, and SSS.';
    const sunSel = makeSelectControl([
        ['0', 'Off'],
        ['1', '1 orbit per hold (Golden hour)'],
        ['2', '2 orbits per hold'],
        ['3', '3 orbits per hold'],
    ], m.sun_orbit);
    sunSel.onchange = () => {
        m.sun_orbit = parseInt(sunSel.value) || 0;
        onChanged();
    };
    sunRow.appendChild(sunLbl);
    sunRow.appendChild(sunSel);
    panel.appendChild(sunRow);
    controls.sun_orbit = sunSel;

    // 8. Fluid pour & 9. Waves / Pulse
    addRangeRow('advect', 'Fluid pour:', 'Continuous dual-phase curl-noise pouring (lava, clouds, liquid eddies) with exact loop reset.');
    addRangeRow('waves', 'Waves / Pulse:', 'Dispersive water ripples and travelling bioluminescent contour waves.');

    syncCardUI();
    return panel;
}

function renderAnimSources() {
    syncAnimMotionArrays();
    const container = document.getElementById('anim-sources');
    container.innerHTML = '';
    const count = animSources.length;

    animSources.forEach((cell, pos) => {
        const card = document.createElement('div');
        card.className = 'source-card';

        const header = document.createElement('div');
        header.className = 'form-row source-header-row';

        const label = document.createElement('label');
        label.innerText = sourceLabel(pos, count);

        // Cells already used by other rows are disabled, so every cell
        // appears in the sequence at most once.
        const select = document.createElement('select');
        for (let c = 0; c < TOTAL_CELLS; c++) {
            const opt = document.createElement('option');
            opt.value = c;
            opt.innerText = `Cell ${c}`;
            opt.disabled = c !== cell && animSources.includes(c);
            select.appendChild(opt);
        }
        select.value = cell;
        select.onchange = () => {
            animSources[pos] = parseInt(select.value);
            renderAnimSources();
            schedulePreviewRefresh();
        };

        const toggleBtn = document.createElement('button');
        toggleBtn.type = 'button';
        toggleBtn.className = 'btn btn-source-toggle';
        toggleBtn.title = 'Expand or collapse Live motion options for this source frame';

        const panel = buildSourceMotionPanel(pos, toggleBtn);
        toggleBtn.onclick = () => {
            animMotionOpen[pos] = !animMotionOpen[pos];
            panel.classList.toggle('hidden', !animMotionOpen[pos]);
            toggleBtn.innerText = `${animMotionOpen[pos] ? '▾' : '▸'} Motion: ${summarizeMotion(animMotions[pos])}`;
        };

        header.appendChild(label);
        header.appendChild(select);
        header.appendChild(toggleBtn);

        if (count > 1) {
            const copyBtn = document.createElement('button');
            copyBtn.type = 'button';
            copyBtn.className = 'btn btn-copy-motion';
            copyBtn.innerText = 'Copy to all';
            copyBtn.title = 'Copy this source cell’s live motion settings to all other source frames';
            copyBtn.onclick = () => {
                const src = { ...animMotions[pos] };
                animMotions = animSources.map(() => ({ ...src }));
                lastEditedSourcePos = pos;
                renderAnimSources();
                schedulePreviewRefresh();
            };
            header.appendChild(copyBtn);
        }

        const removeBtn = document.createElement('button');
        removeBtn.type = 'button';
        removeBtn.className = 'btn btn-remove-source';
        removeBtn.innerText = '✕';
        removeBtn.title = 'Remove this source cell';
        if (count > 1) {
            removeBtn.onclick = () => {
                animSources.splice(pos, 1);
                animMotions.splice(pos, 1);
                animMotionOpen.splice(pos, 1);
                if (lastEditedSourcePos >= animSources.length) {
                    lastEditedSourcePos = Math.max(0, animSources.length - 1);
                }
                renderAnimSources();
                schedulePreviewRefresh();
            };
        } else {
            removeBtn.classList.add('placeholder');
        }
        header.appendChild(removeBtn);

        card.appendChild(header);
        card.appendChild(panel);
        container.appendChild(card);
    });

    document.getElementById('add-source-btn').disabled = count >= MAX_ANIM_SOURCES;
    document.getElementById('anim-sources-info').innerText = count === 1
        ? '1 cell · single-cell loop'
        : `${count}/${MAX_ANIM_SOURCES} cells · ${count - 1} transition${count > 2 ? 's' : ''}`;
    updateAnimTotal();
}

// ---- Timeline (frames per cell / per transition) and live motion ----

// Frame count the server will render for the current settings (mirrors
// handleRenderAnimation): holds plus transitions; without holds,
// transitions share their keyframes and the clip ends on the last cell.
function animTotalFrames() {
    const n = animSources.length;
    const hold = Math.max(0, parseInt(document.getElementById('anim-hold').value) || 0);
    const trans = Math.max(0, parseInt(document.getElementById('anim-trans').value) || 0);
    if (hold > 0) return n * hold + (n - 1) * trans;
    return n > 1 ? (n - 1) * trans + 1 : 0;
}

function updateAnimTotal() {
    const info = document.getElementById('anim-total-info');
    if (!info) return;
    const n = animSources.length;
    const hold = parseInt(document.getElementById('anim-hold').value) || 0;
    const fps = parseInt(document.getElementById('anim-fps').value) || 24;
    const total = animTotalFrames();
    if (n === 1 && hold < 2) {
        info.innerText = 'a single cell needs 2+ frames per cell';
        return;
    }
    let text = `total ${total} frames · ${(total / fps).toFixed(1)} s`;
    if (n === 1) text += ' · loops seamlessly';
    info.innerText = text;
}

// ---- Random drift direction helper ----

// One random direction (0..7) per requested cell; consecutive cells differ.
function randomDriftDirs(n) {
    const dirs = [];
    for (let i = 0; i < n; i++) {
        let d;
        do { d = Math.floor(Math.random() * 8); } while (i > 0 && d === dirs[i - 1]);
        dirs.push(d);
    }
    return dirs;
}

function addAnimSource() {
    if (animSources.length >= MAX_ANIM_SOURCES) return;
    const free = [...Array(TOTAL_CELLS).keys()].find(c => !animSources.includes(c));
    if (free === undefined) return;
    syncAnimMotionArrays();
    animSources.push(free);
    const prev = animMotions[animMotions.length - 1];
    animMotions.push(prev ? { ...prev } : defaultSourceMotion());
    animMotionOpen.push(true);
    renderAnimSources();
}

function updateAnimSizeInfo() {
    const aspect = document.getElementById('anim-aspect').value;
    const quality = document.getElementById('anim-quality').value;
    const preset = RES_PRESETS[aspect] && RES_PRESETS[aspect][quality];
    const info = document.getElementById('anim-size-info');
    if (info) {
        info.innerText = preset ? `${preset[0]}x${preset[1]}` : 'invalid';
    }
}

async function renderAnimation() {
    const hold = Math.max(0, parseInt(document.getElementById('anim-hold').value) || 0);
    const trans = Math.max(0, parseInt(document.getElementById('anim-trans').value) || 0);
    const fps = parseInt(document.getElementById('anim-fps').value);
    const easing = document.getElementById('anim-easing').value;
    const dir = document.getElementById('anim-dir').value;
    const mode = document.getElementById('anim-mode') ?
        document.getElementById('anim-mode').value : 'crossfade';

    // Resolve aspect + quality to an exact WxH preset.
    const aspect = document.getElementById('anim-aspect').value;
    const quality = document.getElementById('anim-quality').value;
    const preset = RES_PRESETS[aspect] && RES_PRESETS[aspect][quality];
    if (!preset) {
        alert('Invalid aspect ratio / quality combination');
        return;
    }
    const width = preset[0];
    const height = preset[1];

    // Show progress
    const progressEl = document.getElementById('render-progress');
    const resultEl = document.getElementById('render-result');
    const expectedTotal = animTotalFrames();

    progressEl.classList.remove('hidden');
    resultEl.classList.add('hidden');
    showLoading(true);
    updateRenderProgressUI(0, expectedTotal);

    syncAnimMotionArrays();
    let prevDir = -1;
    const motions = animMotions.map(m => {
        let dirVal = m.drift_dir;
        if (m.drift > 0 && m.drift_random) {
            let d;
            do { d = Math.floor(Math.random() * 8); } while (prevDir >= 0 && d === prevDir);
            dirVal = d;
            prevDir = d;
        } else if (m.drift > 0) {
            prevDir = dirVal;
        } else {
            prevDir = -1;
        }
        return toMotionSpec(m, dirVal);
    });

    // Send render request
    const payload = {
        source_cells: animSources.slice(),
        hold_frames: hold,
        transition_frames: trans,
        motion: motions[0],
        motions: motions,
        fps: fps,
        width: width,
        height: height,
        easing: easing,
        dir: dir,
        mode: mode
    };

    let pollTimer = null;
    try {
        pollTimer = setInterval(async () => {
            try {
                const pRes = await fetch('/api/render-progress');
                if (!pRes.ok) return;
                const p = await pRes.json();
                if (p.total_frames > 0) {
                    updateRenderProgressUI(p.done_frames, p.total_frames);
                }
            } catch (_) {
                // ignore transient polling errors
            }
        }, 120);

        const res = await fetch('/api/render-animation', {
            method: 'POST',
            headers: {'Content-Type': 'application/json'},
            body: JSON.stringify(payload)
        });

        const data = await res.json();
        clearInterval(pollTimer);
        pollTimer = null;

        if (res.ok && data.status === 'rendered') {
            updateRenderProgressUI(data.total_frames, data.total_frames);
            resultEl.className = 'result-message success';
            const motionLines = payload.source_cells.map((c, i) => {
                const raw = animMotions[i];
                const resolved = motions[i];
                const summary = summarizeMotion({ ...raw, drift_dir: resolved.drift_dir, drift_random: false });
                return `Cell ${c}: ${summary}`;
            }).join(' | ');
            // textContent, not innerHTML: the paths echo the user-typed
            // directory and must not be parsed as markup.
            resultEl.textContent = `
                ✅ Animation Rendered Successfully!
                Sequence: ${payload.source_cells.map(c => 'Cell ' + c).join(' → ')}${payload.source_cells.length === 1 ? ' (seamless loop)' : ''}
                Timeline: ${hold} frames per cell, ${trans} per transition
                Motions: ${motionLines}
                Output: ${data.output_dir}
                Total Frames: ${data.total_frames}
                Duration: ${(data.total_frames/fps).toFixed(1)}s @ ${fps}fps
                JSON Metadata: ${data.json_path}

                Next Steps:
                • Import frames into video editor (Premiere, Davinci, etc.)
                • Or use FFmpeg to encode: ffmpeg -framerate ${fps} -i "${data.output_dir}/frame_%05d.png" -c:v libx264 -pix_fmt yuv420p output.mp4
            `;
            console.log('Animation rendered:', data);
        } else {
            throw new Error(data.error || 'Rendering failed');
        }
    } catch (err) {
        resultEl.className = 'result-message error';
        resultEl.textContent = `❌ Error:\n${err.message}`;
        console.error('Animation error:', err);
    } finally {
        if (pollTimer !== null) clearInterval(pollTimer);
        showLoading(false);
        progressEl.classList.add('hidden');
    }
}

document.getElementById('render-btn').onclick = renderAnimation;
document.getElementById('add-source-btn').onclick = addAnimSource;
['anim-hold', 'anim-trans', 'anim-fps'].forEach(id => {
    document.getElementById(id).addEventListener('input', updateAnimTotal);
});
renderAnimSources();
document.getElementById('anim-aspect').onchange = updateAnimSizeInfo;
document.getElementById('anim-quality').onchange = updateAnimSizeInfo;
updateAnimSizeInfo();

// ============================================================================
// SESSIONS
// ============================================================================

// Animation Studio inputs saved with a session, by element id. Values are
// stored as the inputs' strings and only applied when still valid, so
// sessions survive options being added or removed later. Per-source motion
// configs are saved separately in `source_motions`.
const ANIM_FIELD_IDS = ['anim-hold', 'anim-trans', 'world-archetype', 'evolve-lock-mode',
    'anim-fps', 'anim-aspect', 'anim-quality', 'anim-mode', 'anim-easing', 'anim-dir'];

// Session last saved or restored, highlighted in the list.
let currentSessionId = null;

function readAnimSettings() {
    syncAnimMotionArrays();
    const fields = {};
    ANIM_FIELD_IDS.forEach(id => {
        const el = document.getElementById(id);
        if (el) fields[id] = el.type === 'checkbox' ? (el.checked ? '1' : '0') : el.value;
    });
    return {
        source_cells: animSources.slice(),
        source_motions: animMotions.map(m => ({ ...m })),
        fields,
    };
}

function applyAnimSettings(a) {
    if (!a || typeof a !== 'object') return;
    if (Array.isArray(a.source_cells)) {
        const cells = [];
        a.source_cells.forEach(c => {
            c = parseInt(c);
            if (c >= 0 && c < TOTAL_CELLS && !cells.includes(c)) cells.push(c);
        });
        if (cells.length) animSources = cells.slice(0, MAX_ANIM_SOURCES);
    }
    const fields = a.fields || {};
    ANIM_FIELD_IDS.forEach(id => {
        const el = document.getElementById(id);
        const v = fields[id];
        if (!el || typeof v !== 'string') return;
        if (el.type === 'checkbox') {
            el.checked = v === '1';
            return;
        }
        if (el.tagName === 'SELECT' && ![...el.options].some(o => o.value === v)) return;
        el.value = v;
    });
    if (Array.isArray(a.source_motions) && a.source_motions.length) {
        animMotions = animSources.map((_, i) =>
            sanitizeSourceMotion(a.source_motions[i] !== undefined
                ? a.source_motions[i]
                : a.source_motions[a.source_motions.length - 1]));
    } else if (fields['motion-flow'] !== undefined || fields['motion-drift'] !== undefined ||
        fields['motion-morph'] !== undefined || fields['motion-color'] !== undefined ||
        fields['motion-camera'] !== undefined) {
        const legacy = sanitizeSourceMotion({
            flow: fields['motion-flow'],
            morph: fields['motion-morph'],
            drift: fields['motion-drift'],
            drift_dir: fields['motion-drift-dir'],
            drift_random: fields['motion-drift-random'] === '1',
            color: fields['motion-color'],
            camera: fields['motion-camera'],
            cam_amp: fields['motion-cam-amp'],
            sun_orbit: fields['motion-sun-orbit'],
            advect: fields['motion-advect'],
            waves: fields['motion-waves'],
        });
        animMotions = animSources.map(() => ({ ...legacy }));
    } else {
        animMotions = animSources.map(() => defaultSourceMotion());
    }
    animMotionOpen = animSources.map(() => true);
    lastEditedSourcePos = 0;
    renderAnimSources();
    updateAnimSizeInfo();
    schedulePreviewRefresh();
}

function setSessionsOpen(open) {
    document.body.classList.toggle('sessions-open', open);
    try { localStorage.setItem('sessionsOpen', open ? '1' : '0'); } catch (e) {}
    if (open) loadSessions();
}

async function loadSessions() {
    const list = document.getElementById('sessions-list');
    try {
        const res = await fetch('/api/sessions');
        const data = await res.json();
        if (!res.ok || data.error) throw new Error(data.error || `HTTP ${res.status}`);
        renderSessions(data.sessions);
    } catch (err) {
        list.innerHTML = '';
        const msg = document.createElement('div');
        msg.className = 'sessions-empty';
        msg.textContent = 'Failed to load sessions: ' + err.message;
        list.appendChild(msg);
    }
}

function renderSessions(sessions) {
    const list = document.getElementById('sessions-list');
    list.innerHTML = '';
    if (!sessions.length) {
        const msg = document.createElement('div');
        msg.className = 'sessions-empty';
        msg.textContent = 'No saved sessions yet. Click “Save current session” to keep this grid.';
        list.appendChild(msg);
        return;
    }
    sessions.forEach(s => list.appendChild(sessionItem(s)));
}

function sessionItem(s) {
    const item = document.createElement('div');
    item.className = 'session-item' + (s.id === currentSessionId ? ' current' : '');

    const thumb = document.createElement('img');
    thumb.className = 'session-thumb';
    thumb.src = s.thumb;
    thumb.alt = s.name;
    thumb.loading = 'lazy';
    thumb.title = 'Restore this session';
    thumb.onclick = () => restoreSession(s);

    const nameRow = document.createElement('div');
    nameRow.className = 'session-name-row';
    const name = document.createElement('span');
    name.className = 'session-name';
    name.textContent = s.name;
    name.title = s.name;
    const editBtn = document.createElement('button');
    editBtn.type = 'button';
    editBtn.className = 'btn btn-icon';
    editBtn.innerText = '✏️';
    editBtn.title = 'Rename';
    editBtn.onclick = () => startRename(s, nameRow);
    nameRow.appendChild(name);
    nameRow.appendChild(editBtn);

    const meta = document.createElement('div');
    meta.className = 'session-meta';
    const created = new Date(s.created);
    meta.textContent = (isNaN(created) ? s.created : created.toLocaleString()) +
        (s.locked ? ` · ${s.locked} locked` : '');

    const actions = document.createElement('div');
    actions.className = 'session-actions';
    const restoreBtn = document.createElement('button');
    restoreBtn.type = 'button';
    restoreBtn.className = 'btn btn-restore';
    restoreBtn.innerText = '↺ Restore';
    restoreBtn.title = 'Restore grid, renderer features and Animation Studio settings';
    restoreBtn.onclick = () => restoreSession(s);
    const deleteBtn = document.createElement('button');
    deleteBtn.type = 'button';
    deleteBtn.className = 'btn btn-delete';
    deleteBtn.innerText = '🗑️';
    deleteBtn.title = 'Delete session';
    deleteBtn.onclick = () => deleteSession(s);
    actions.appendChild(restoreBtn);
    actions.appendChild(deleteBtn);

    item.appendChild(thumb);
    item.appendChild(nameRow);
    item.appendChild(meta);
    item.appendChild(actions);
    return item;
}

// Swaps the name for an input: Enter or blur saves, Escape cancels.
function startRename(s, nameRow) {
    const input = document.createElement('input');
    input.type = 'text';
    input.className = 'session-name-input';
    input.value = s.name;
    input.maxLength = 120;
    nameRow.replaceChildren(input);
    input.focus();
    input.select();

    let done = false;
    const finish = async (save) => {
        if (done) return;
        done = true;
        const name = input.value.trim();
        if (save && name && name !== s.name) {
            try {
                await postJSON('/api/sessions/rename', { id: s.id, name });
            } catch (err) {
                alert('Rename failed: ' + err.message);
            }
        }
        loadSessions();
    };
    input.onkeydown = e => {
        if (e.key === 'Enter') finish(true);
        else if (e.key === 'Escape') finish(false);
    };
    input.onblur = () => finish(true);
}

async function saveSession() {
    const btn = document.getElementById('session-save-btn');
    btn.disabled = true;
    try {
        const data = await postJSON('/api/sessions/save', { animation: readAnimSettings() });
        currentSessionId = data.id;
        if (!document.body.classList.contains('sessions-open')) setSessionsOpen(true);
        else await loadSessions();
    } catch (err) {
        alert('Save session failed: ' + err.message);
    } finally {
        btn.disabled = false;
    }
}

async function restoreSession(s) {
    showLoading(true);
    document.getElementById('loading-text').innerText = `Restoring “${s.name}”...`;
    try {
        const data = await postJSON('/api/sessions/restore', { id: s.id });
        applyFeatureCheckboxes(data.features || {});
        applyAnimSettings(data.animation);
        currentSessionId = s.id;
        await fetchGrid();
        loadSessions();
    } catch (err) {
        showLoading(false);
        alert('Restore failed: ' + err.message);
    }
}

async function deleteSession(s) {
    if (!confirm(`Delete session “${s.name}”? This cannot be undone.`)) return;
    try {
        await postJSON('/api/sessions/delete', { id: s.id });
        if (currentSessionId === s.id) currentSessionId = null;
    } catch (err) {
        alert('Delete failed: ' + err.message);
    }
    loadSessions();
}

document.getElementById('session-save-btn').onclick = saveSession;
document.getElementById('sessions-toggle').onclick = () =>
    setSessionsOpen(!document.body.classList.contains('sessions-open'));
document.getElementById('sessions-close').onclick = () => setSessionsOpen(false);
(() => {
    let open = false;
    try { open = localStorage.getItem('sessionsOpen') === '1'; } catch (e) {}
    if (open) setSessionsOpen(true);
})();
