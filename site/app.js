/* Vector Search Showcase — vanilla JS, no dependencies */

const BASE_PATH = (function () {
    const p = document.querySelector('base')?.getAttribute('href') || '';
    return p.endsWith('/') ? p : p + '/';
})() || './';

let demoData = null;
let benchData = null;

/* ---- Helpers ---- */
function fetchJSON(url) {
    return fetch(url).then(r => { if (!r.ok) throw new Error(r.statusText); return r.json(); });
}

/* ---- HNSW Demo ---- */
async function initDemo() {
    try {
        demoData = await fetchJSON('data/hnsw_demo.json');
    } catch (e) {
        document.getElementById('demo-stats').innerHTML =
            '<p>Demo data not available. Run <code>bench/export_site_data.py</code> first.</p>';
        return;
    }
    drawGraph();
    updateDemo();

    document.getElementById('query-select').addEventListener('change', updateDemo);
    document.getElementById('ef-select').addEventListener('change', updateDemo);
    document.getElementById('play-btn').addEventListener('click', playSearch);
}

function drawGraph() {
    const svg = document.getElementById('hnsw-svg');
    const edgesG = document.getElementById('edges-group');
    const pointsG = document.getElementById('points-group');
    const pts = demoData.points;

    // Draw edges (layer 0)
    const edges = demoData.edges;
    let edgeLines = '';
    for (let i = 0; i < edges.length; i++) {
        for (const j of edges[i]) {
            if (j > i) { // avoid duplicates
                edgeLines += `<line x1="${pts[i][0]}" y1="${pts[i][1]}" x2="${pts[j][0]}" y2="${pts[j][1]}" stroke="#dee2e6" stroke-width="0.02"/>`;
            }
        }
    }
    edgesG.innerHTML = edgeLines;

    // Draw points
    let circles = '';
    for (let i = 0; i < pts.length; i++) {
        circles += `<circle cx="${pts[i][0]}" cy="${pts[i][1]}" r="0.06" fill="#adb5bd" class="idx-point" data-id="${i}"/>`;
    }
    pointsG.innerHTML = circles;
}

function getTraceForSelection() {
    const qi = parseInt(document.getElementById('query-select').value);
    const ef = parseInt(document.getElementById('ef-select').value);
    const efMap = { 1: 0, 5: 1, 20: 2 };
    const idx = qi * 3 + efMap[ef];
    return demoData.queries[idx];
}

function updateDemo() {
    const trace = getTraceForSelection();
    const searchG = document.getElementById('search-group');
    const queryG = document.getElementById('query-group');
    const pts = demoData.points;

    searchG.innerHTML = '';

    // Highlight results (blue)
    let html = '';
    for (const id of trace.result_ids) {
        html += `<circle cx="${pts[id][0]}" cy="${pts[id][1]}" r="0.1" fill="#1f77b4" opacity="0.7"/>`;
    }

    // Highlight ground truth (green rings)
    for (const id of trace.gt_ids) {
        html += `<circle cx="${pts[id][0]}" cy="${pts[id][1]}" r="0.12" fill="none" stroke="#2ca02c" stroke-width="0.03"/>`;
    }
    searchG.innerHTML = html;

    // Query point (red)
    queryG.innerHTML = `<circle cx="${trace.query[0]}" cy="${trace.query[1]}" r="0.1" fill="#d62728"/>` +
        `<text x="${trace.query[0] + 0.15}" y="${trace.query[1] - 0.1}" font-size="0.25" fill="#d62728">Q</text>`;

    // Compute recall
    const resultSet = new Set(trace.result_ids);
    const gtSet = new Set(trace.gt_ids);
    let overlap = 0;
    for (const id of resultSet) if (gtSet.has(id)) overlap++;
    const recall = overlap / gtSet.size;

    document.getElementById('demo-stats').innerHTML =
        `<p><strong>ef_search=${trace.ef_search}</strong></p>` +
        `<p>Recall@10: ${(recall * 100).toFixed(0)}% (${overlap}/${gtSet.size})</p>` +
        `<p>Results: ${trace.result_ids.length} returned</p>`;
}

function playSearch() {
    const trace = getTraceForSelection();
    const searchG = document.getElementById('search-group');
    const pts = demoData.points;

    // Animate: show results one by one
    searchG.innerHTML = '';
    const allIds = [...trace.result_ids];
    let step = 0;

    function animateStep() {
        if (step >= allIds.length) {
            updateDemo(); // show final state
            return;
        }
        const id = allIds[step];
        const el = document.createElementNS('http://www.w3.org/2000/svg', 'circle');
        el.setAttribute('cx', pts[id][0]);
        el.setAttribute('cy', pts[id][1]);
        el.setAttribute('r', '0.15');
        el.setAttribute('fill', '#1f77b4');
        el.setAttribute('opacity', '0');
        searchG.appendChild(el);

        // Fade in
        let op = 0;
        const fade = setInterval(() => {
            op += 0.1;
            el.setAttribute('opacity', Math.min(op, 0.7));
            el.setAttribute('r', 0.15 - op * 0.05);
            if (op >= 0.7) clearInterval(fade);
        }, 30);

        step++;
        setTimeout(animateStep, 150);
    }

    animateStep();
}

/* ---- Benchmark Chart ---- */
const datasetDescriptions = {
    'fashion-mnist': 'Fashion-MNIST, 20,000 vectors (784 dimensions), L2 distance. Single-threaded, 3 repeats, 100 warm-up queries.',
    'glove-25': 'GloVe-25, 100,000 vectors (25 dimensions), angular distance. Single-threaded, 3 repeats, 100 warm-up queries.',
};
const datasetTitles = {
    'fashion-mnist': 'Recall@10 vs QPS — Fashion-MNIST 20k',
    'glove-25': 'Recall@10 vs QPS — GloVe-25 100k',
};

function switchDataset(dsName) {
    const ds = benchData[dsName];
    if (!ds) return;
    document.getElementById('benchmark-description').textContent =
        datasetDescriptions[dsName] || '';
    drawBenchmarkChart(ds, datasetTitles[dsName] || dsName);
    fillResultsTable(ds);
}

async function initBenchmark() {
    try {
        benchData = await fetchJSON('data/benchmark_summary.json');
    } catch (e) {
        document.getElementById('benchmark-svg').innerHTML =
            '<text x="400" y="250" text-anchor="middle" fill="#888">Benchmark data not available</text>';
        return;
    }

    const selector = document.getElementById('dataset-select');
    if (selector) {
        selector.addEventListener('change', () => switchDataset(selector.value));
    }

    // Use fashion-mnist if available, else first dataset
    const dsName = 'fashion-mnist';
    const ds = benchData[dsName] || Object.values(benchData)[0];
    if (!ds) return;

    drawBenchmarkChart(ds, datasetTitles[dsName]);
    fillResultsTable(ds);
}

function drawBenchmarkChart(data, title) {
    const svg = document.getElementById('benchmark-svg');
    const W = 800, H = 500;
    const margin = { top: 40, right: 30, bottom: 60, left: 70 };
    const w = W - margin.left - margin.right;
    const h = H - margin.top - margin.bottom;

    // Group by method
    const methods = {};
    for (const r of data) {
        if (!methods[r.method]) methods[r.method] = [];
        methods[r.method].push(r);
    }

    // QPS range (log scale)
    const allQPS = data.map(d => d.qps_median).filter(v => v > 0);
    const minQPS = Math.pow(10, Math.floor(Math.log10(Math.min(...allQPS))));
    const maxQPS = Math.pow(10, Math.ceil(Math.log10(Math.max(...allQPS))));
    const logMin = Math.log10(minQPS);
    const logMax = Math.log10(maxQPS);

    function xScale(recall) { return margin.left + recall * w; }
    function yScale(qps) {
        const logQPS = Math.log10(Math.max(qps, 1));
        return margin.top + h - ((logQPS - logMin) / (logMax - logMin)) * h;
    }

    const colours = {
        'flat': '#adb5bd',
        'hnsw_simple': '#1f77b4',
        'hnsw_heuristic': '#2ca02c',
        'ivf': '#9467bd',
        'hnswlib': '#ff7f0e',
        'faiss_hnsw': '#8c564b',
        'faiss_ivf': '#e377c2',
    };
    const markers = { 'flat': 'circle', 'hnsw_simple': 'circle', 'hnsw_heuristic': 'circle',
        'ivf': 'circle', 'hnswlib': 'circle', 'faiss_hnsw': 'circle', 'faiss_ivf': 'circle' };

    let html = '';

    // Grid lines
    for (let r = 0; r <= 1; r += 0.2) {
        const x = xScale(r);
        html += `<line x1="${x}" y1="${margin.top}" x2="${x}" y2="${margin.top + h}" stroke="#eee" stroke-width="0.5"/>`;
        html += `<text x="${x}" y="${H - margin.bottom + 20}" text-anchor="middle" font-size="12" fill="#666">${r.toFixed(1)}</text>`;
    }
    for (let p = logMin; p <= logMax; p++) {
        const y = yScale(Math.pow(10, p));
        html += `<line x1="${margin.left}" y1="${y}" x2="${margin.left + w}" y2="${y}" stroke="#eee" stroke-width="0.5"/>`;
        html += `<text x="${margin.left - 10}" y="${y + 4}" text-anchor="end" font-size="12" fill="#666">${Math.pow(10, p).toLocaleString()}</text>`;
    }

    // Axes
    html += `<line x1="${margin.left}" y1="${margin.top}" x2="${margin.left}" y2="${margin.top + h}" stroke="#333" stroke-width="1"/>`;
    html += `<line x1="${margin.left}" y1="${margin.top + h}" x2="${margin.left + w}" y2="${margin.top + h}" stroke="#333" stroke-width="1"/>`;

    // Labels
    html += `<text x="${margin.left + w / 2}" y="${H - 10}" text-anchor="middle" font-size="14" fill="#333">Recall@10</text>`;
    html += `<text x="15" y="${margin.top + h / 2}" text-anchor="middle" font-size="14" fill="#333" transform="rotate(-90, 15, ${margin.top + h / 2})">QPS (log scale)</text>`;
    html += `<text x="${margin.left + w / 2}" y="${margin.top - 10}" text-anchor="middle" font-size="16" fill="#333" font-weight="bold">${title || 'Recall@10 vs QPS'}</text>`;

    // Plot each method
    let legendY = margin.top + 10;
    for (const [name, points] of Object.entries(methods)) {
        const sorted = [...points].sort((a, b) => a.recall_at_10 - b.recall_at_10);
        const colour = colours[name] || '#888';
        const isRef = name.startsWith('hnswlib') || name.startsWith('faiss');
        const dash = isRef ? 'stroke-dasharray="6,3"' : '';

        // Line
        if (sorted.length > 1) {
            const pathD = sorted.map((p, i) =>
                `${i === 0 ? 'M' : 'L'} ${xScale(p.recall_at_10)} ${yScale(p.qps_median)}`
            ).join(' ');
            html += `<path d="${pathD}" fill="none" stroke="${colour}" stroke-width="2" ${dash}/>`;
        }

        // Points
        for (const p of sorted) {
            html += `<circle cx="${xScale(p.recall_at_10)}" cy="${yScale(p.qps_median)}" r="4" fill="${colour}">` +
                `<title>${name} (${p.params}): recall=${p.recall_at_10.toFixed(3)}, QPS=${p.qps_median.toFixed(0)}</title></circle>`;
        }

        // Legend
        html += `<line x1="${margin.left + w - 150}" y1="${legendY}" x2="${margin.left + w - 130}" y2="${legendY}" stroke="${colour}" stroke-width="2" ${dash}/>`;
        html += `<circle cx="${margin.left + w - 140}" cy="${legendY}" r="3" fill="${colour}"/>`;
        html += `<text x="${margin.left + w - 125}" y="${legendY + 4}" font-size="11" fill="#333">${name}</text>`;
        legendY += 18;
    }

    svg.innerHTML = html;
}

function fillResultsTable(data) {
    const tbody = document.getElementById('results-tbody');
    let rows = '';
    for (const r of data) {
        rows += `<tr>
            <td>${r.method}</td>
            <td>${r.params === '{}' ? '—' : r.params}</td>
            <td>${r.recall_at_10.toFixed(3)}</td>
            <td>${r.qps_median.toLocaleString(undefined, {maximumFractionDigits: 0})}</td>
            <td>${r.p50_ms.toFixed(2)}</td>
            <td>${r.p95_ms.toFixed(2)}</td>
            <td>${r.build_time_s.toFixed(1)}</td>
        </tr>`;
    }
    tbody.innerHTML = rows;
}

/* ---- Init ---- */
document.addEventListener('DOMContentLoaded', () => {
    initDemo();
    initBenchmark();
});
