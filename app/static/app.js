"use strict";
const $ = (s) => document.querySelector(s);
const esc = (s) => String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
let jobId = null, pollTimer = null, map = null, libTimer = null, lastResult = null;

async function api(path, opts = {}) {
  const r = await fetch(path, opts);
  let body = null;
  try { body = await r.json(); } catch (e) { /* 빈 응답 */ }
  if (!r.ok) throw new Error((body && body.detail) || `오류 ${r.status}`);
  return body;
}

// ---------------------------------------------------------------- 탭
document.querySelectorAll("nav button").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
function showTab(t) {
  document.querySelectorAll("nav button").forEach((b) => b.classList.toggle("on", b.dataset.tab === t));
  ["analyze", "history", "library"].forEach((x) => ($("#tab-" + x).hidden = x !== t));
  clearInterval(libTimer);
  if (t === "history") loadHistory();
  if (t === "library") { loadLibrary(); libTimer = setInterval(loadLibrary, 4000); }
  if (t === "analyze" && map) setTimeout(() => map.invalidateSize(), 50);
}

// ---------------------------------------------------------------- 올리기
$("#file").addEventListener("change", () => {
  const f = $("#file").files[0];
  if (!f) return;
  $("#pick-text").textContent = "📷 " + f.name;
  const p = $("#preview");
  p.src = URL.createObjectURL(f);
  p.hidden = false;
  $("#go").disabled = false;
});

$("#go").addEventListener("click", async () => {
  const f = $("#file").files[0];
  if (!f) return;
  $("#go").disabled = true;
  const fd = new FormData();
  fd.append("photo", f);
  fd.append("extra_text", $("#extra").value);
  fd.append("fast", $("#fast").checked ? "true" : "false");
  try {
    const r = await api("/api/analyze", { method: "POST", body: fd });
    openJob(r.id);
  } catch (e) {
    alert(e.message);
    $("#go").disabled = false;
  }
});

$("#new").addEventListener("click", () => {
  jobId = null; history.replaceState(null, "", "#");
  $("#result").hidden = true; $("#progress-card").hidden = true; $("#upload-card").hidden = false;
  $("#file").value = ""; $("#preview").hidden = true; $("#pick-text").textContent = "📷 사진 고르기";
  $("#extra").value = ""; $("#go").disabled = true;
  window.scrollTo(0, 0);
});

function openJob(id) {
  jobId = id;
  history.replaceState(null, "", "#job=" + id);
  showTab("analyze");
  $("#upload-card").hidden = true;
  $("#result").hidden = true;
  $("#progress-card").hidden = false;
  clearTimeout(pollTimer);
  poll();
}

async function poll() {
  if (!jobId) return;
  let st;
  try { st = await api("/api/job/" + jobId); } catch (e) {
    $("#msg").textContent = e.message;
    pollTimer = setTimeout(poll, 4000);
    return;
  }
  renderSteps($("#steps"), st);
  $("#msg").textContent = (st.status === "queued" ? `차례를 기다리는 중 (앞에 ${st.queue}개)` : st.message || "");
  if (st.status === "done" && st.result) {
    $("#progress-card").hidden = true;
    renderResult(st);
  } else if (st.status === "error") {
    $("#msg").textContent = "오류: " + (st.error || "알 수 없음");
  } else {
    pollTimer = setTimeout(poll, 1500);
  }
}

const ICON = { running: "⏳", done: "✅", error: "⚠️" };
function renderSteps(el, st) {
  const steps = st.steps || {};
  el.innerHTML = (st.step_names || []).map(([k, name]) => {
    const s = steps[k];
    return `<li><span class="st">${s ? ICON[s.status] || "" : "·"}</span><span>${esc(name)}</span><span class="nt">${esc(s ? s.note : "")}</span></li>`;
  }).join("");
}

// ---------------------------------------------------------------- 결과
function renderResult(st) {
  const r = st.result;
  lastResult = r;
  $("#result").hidden = false;
  const rk = r.ranking || { candidates: [], confidence: { tier: "모름", text: "" } };
  const c0 = rk.candidates[0];
  const conf = rk.confidence;
  $("#summary").innerHTML = c0
    ? `<div class="muted">가장 유력한 곳</div>
       <div class="big">${esc(c0.province || "")} ${esc(c0.municipality || "")}</div>
       <div><span class="tier ${esc(conf.tier)}">신뢰도 ${esc(conf.tier)}</span>
       ${c0.radius_m ? `<span class="muted"> · 오차 약 ${fmtDist(c0.radius_m)}</span>` : ""}</div>
       <p class="muted">${esc(conf.text)}</p>
       <div class="links">${linkBtns(c0.links)}</div>`
    : `<div class="big">위치를 찾지 못했어요</div><p class="muted">${esc(conf.text)} 아래 '단서 추가'에 간판 글자나 아는 지명을 적고 다시 분석해 보세요.</p>`;

  drawMap(rk.candidates);
  const max = Math.max(1, ...rk.candidates.map((c) => c.score));
  $("#cands").innerHTML = rk.candidates.length ? rk.candidates.map((c, i) => `
    <div class="cand">
      <h3><span class="num">${i + 1}</span>${esc(c.province || "")} ${esc(c.municipality || "")}
        <span class="muted small">점수 ${c.score}</span></h3>
      <div class="bar"><i style="width:${Math.max(3, (100 * c.score) / max)}%"></i></div>
      <ul class="parts">${c.parts.slice(0, 8).map((p) => `<li class="${p.score < 0 ? "neg" : ""}">${esc(p.label)} <b>${p.score > 0 ? "+" : ""}${p.score}</b></li>`).join("")}</ul>
      <div class="muted small">${c.lat.toFixed(5)}, ${c.lon.toFixed(5)}</div>
      <div class="links">${linkBtns(c.links)}</div>
    </div>`).join("") : '<p class="muted">후보가 없습니다.</p>';

  // 사진과 글자
  const img = $("#photo");
  img.onload = () => drawOverlay(r.ocr || [], []);
  img.src = `/api/job/${jobId}/photo?t=${st.finished || ""}`;
  const ex = r.exif || {};
  const exifBits = [ex.camera, ex.datetime && "촬영 " + ex.datetime, ex.lat && `GPS ${ex.lat.toFixed(5)}, ${ex.lon.toFixed(5)}`].filter(Boolean);
  const ocrChips = (r.ocr || []).map((t) => `<span class="chip ocr">${esc(t.text)}</span>`).join("");
  const sceneChips = (r.scene || []).map((t) => `<span class="chip">${esc(t.group)}: ${esc(t.tag)} ${Math.round(t.p * 100)}%</span>`).join("");
  const ev = (r.evidence || []).filter((e) => e.strength >= 0.2).sort((a, b) => b.strength - a.strength);
  $("#found").innerHTML = `
    ${exifBits.length ? `<p class="small muted">${esc(exifBits.join(" · "))}</p>` : ""}
    <h3 class="small">읽은 글자 (${(r.ocr || []).length})</h3><div class="chips">${ocrChips || '<span class="muted small">없음</span>'}</div>
    <h3 class="small">장면</h3><div class="chips">${sceneChips || '<span class="muted small">없음</span>'}</div>
    <h3 class="small">위치 단서 (${ev.length})</h3>
    <ul class="parts">${ev.map((e) => `<li>${esc(e.label)} <span class="muted">· 힘 ${e.strength.toFixed(1)}</span></li>`).join("") || '<li class="muted">없음</li>'}</ul>
    ${terrainText(r.terrain) ? `<p class="small muted">산 능선: ${esc(terrainText(r.terrain))}</p>` : ""}
    ${r.sun && r.sun.sun_elevation ? `<p class="small muted">그림자: 해 높이 ${r.sun.sun_elevation}° → 위도 ${r.sun.lat_band ? r.sun.lat_band.join("~") : "범위 없음"}</p>` : ""}`;

  // 참조 사진
  const refs = r.refmatches || [];
  $("#ref-card").hidden = !refs.length;
  $("#refs").innerHTML = refs.slice(0, 18).map((m) => `
    <a href="${esc(m.page)}" target="_blank" rel="noopener">
      <img loading="lazy" src="${esc(m.thumb)}" alt="">
      <div>비슷함 ${m.sim.toFixed(2)} ${m.inliers >= 25 ? `<span class="v">· 같은 물체 ${m.inliers}</span>` : ""}</div>
      <div class="muted">${esc((m.title || "").replace(/^File:/, "").slice(0, 40))}</div>
    </a>`).join("");

  renderSteps($("#steps-done"), st);
  $("#notes").innerHTML = (r.notes || []).map((n) => `<li>${esc(n)}</li>`).join("");
  $("#extra2").value = (st.options && st.options.extra_text) || "";
  const sh = st.options && st.options.shadow;
  shadow = { pts: [], h: sh ? sh.height : null, s: sh ? sh.shadow : null };
  $("#shadow-read").textContent = sh ? `비율 ${(sh.height / sh.shadow).toFixed(2)}` : "";
  const dt = (sh && sh.time) || (ex.datetime || "").replace(/^(\d{4}):(\d{2}):(\d{2}) (\d{2}:\d{2}).*/, "$1-$2-$3T$4");
  $("#shadow-time").value = /^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$/.test(dt) ? dt : "";
}

function terrainText(t) {
  if (!t) return "";
  return t.reason || t.note || t.error || (t.heading != null ? `맞는 능선 찾음, 바라본 방향 약 ${t.heading}°` : "");
}
function fmtDist(m) { return m >= 1000 ? (m / 1000).toFixed(1) + " km" : Math.round(m) + " m"; }
function linkBtns(l) {
  if (!l) return "";
  return `<a href="${esc(l.kakao_roadview)}" target="_blank" rel="noopener">카카오 로드뷰</a>
    <a href="${esc(l.kakao)}" target="_blank" rel="noopener">카카오맵</a>
    <a href="${esc(l.google)}" target="_blank" rel="noopener">구글 지도</a>
    <a href="${esc(l.osm)}" target="_blank" rel="noopener">OSM</a>`;
}

function drawMap(cands) {
  if (typeof L === "undefined") { $("#map").innerHTML = '<p class="muted">지도를 불러오지 못했어요.</p>'; return; }
  if (!map) {
    map = L.map("map", { zoomControl: true });
    L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 19, attribution: "© OpenStreetMap contributors",
    }).addTo(map);
  }
  map.eachLayer((l) => { if (!(l instanceof L.TileLayer)) map.removeLayer(l); });
  if (!cands.length) { map.setView([36.4, 127.8], 6); return; }
  const pts = [];
  cands.forEach((c, i) => {
    const icon = L.divIcon({ className: "", html: `<span class="num" style="background:${i ? "#14213d" : "#e85d04"}">${i + 1}</span>`, iconSize: [26, 26] });
    L.marker([c.lat, c.lon], { icon }).addTo(map).bindPopup(`${i + 1}. ${esc(c.province || "")} ${esc(c.municipality || "")}<br>점수 ${c.score}`);
    if (c.radius_m) L.circle([c.lat, c.lon], { radius: c.radius_m, color: i ? "#14213d" : "#e85d04", weight: 1, fillOpacity: 0.08 }).addTo(map);
    pts.push([c.lat, c.lon]);
  });
  setTimeout(() => { map.invalidateSize(); map.fitBounds(L.latLngBounds(pts).pad(0.3), { maxZoom: 15 }); }, 60);
}

function drawOverlay(ocr, marks) {
  const img = $("#photo"), cv = $("#overlay");
  cv.width = img.naturalWidth; cv.height = img.naturalHeight;
  const g = cv.getContext("2d");
  g.clearRect(0, 0, cv.width, cv.height);
  g.lineWidth = Math.max(2, cv.width / 400);
  g.strokeStyle = "#e85d04";
  ocr.forEach((t) => { const b = t.box; g.strokeRect(b[0], b[1], b[2] - b[0], b[3] - b[1]); });
  g.fillStyle = "#00b4d8";
  marks.forEach(([x, y], i) => {
    g.beginPath(); g.arc(x, y, Math.max(6, cv.width / 120), 0, 7); g.fill();
    g.font = `${Math.max(16, cv.width / 50)}px sans-serif`; g.fillText(String(i + 1), x + 10, y - 10);
  });
  if (marks.length >= 2) {
    g.strokeStyle = "#00b4d8"; g.beginPath(); g.moveTo(...marks[0]); g.lineTo(...marks[1]);
    if (marks[2]) { g.moveTo(...marks[0]); g.lineTo(...marks[2]); }
    g.stroke();
  }
}

// ---------------------------------------------------------------- 그림자 재기
let shadow = { pts: [], h: null, s: null }, shadowMode = false;
$("#shadow-start").addEventListener("click", () => {
  shadowMode = true; shadow.pts = [];
  $("#photo-wrap").classList.add("shadow-mode");
  $("#shadow-read").textContent = "① 물체 밑을 눌러 주세요";
  $("#photo-wrap").scrollIntoView({ behavior: "smooth", block: "center" });
});
$("#overlay").addEventListener("click", (ev) => {
  if (!shadowMode) return;
  const cv = $("#overlay"), r = cv.getBoundingClientRect();
  const x = ((ev.clientX - r.left) / r.width) * cv.width, y = ((ev.clientY - r.top) / r.height) * cv.height;
  shadow.pts.push([x, y]);
  drawOverlay((lastResult && lastResult.ocr) || [], shadow.pts);
  const msgs = ["① 물체 밑을 눌러 주세요", "② 물체 꼭대기를 눌러 주세요", "③ 그림자 끝을 눌러 주세요"];
  if (shadow.pts.length < 3) { $("#shadow-read").textContent = msgs[shadow.pts.length]; return; }
  const [b, t, s] = shadow.pts, d = (p, q) => Math.hypot(p[0] - q[0], p[1] - q[1]);
  shadow.h = d(b, t); shadow.s = d(b, s); shadowMode = false;
  $("#photo-wrap").classList.remove("shadow-mode");
  $("#shadow-read").textContent = `높이:그림자 = 1 : ${(shadow.s / shadow.h).toFixed(2)} (해 높이 약 ${(Math.atan2(shadow.h, shadow.s) * 180 / Math.PI).toFixed(0)}°)`;
});

$("#rerun").addEventListener("click", async () => {
  if (!jobId) return;
  const body = { extra_text: $("#extra2").value, force_terrain: $("#force-terrain").checked };
  if (shadow.h && shadow.s) {
    body.shadow_height = shadow.h; body.shadow_length = shadow.s;
    const t = $("#shadow-time").value;
    if (t) body.shadow_time = t.replace("T", " ");
  }
  try { await api(`/api/job/${jobId}/rerun`, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) }); openJob(jobId); }
  catch (e) { alert(e.message); }
});

// ---------------------------------------------------------------- 기록
async function loadHistory() {
  const list = await api("/api/jobs").catch(() => []);
  $("#hist").innerHTML = list.length ? list.map((j) => `
    <div class="hist-item">
      <img src="/api/job/${j.id}/photo" loading="lazy" alt="">
      <div class="t"><b>${esc(j.top ? j.top[0] || "후보 없음" : j.status === "done" ? "후보 없음" : "분석 중")}</b>
        ${j.top && j.top[1] ? `<span class="tier ${esc(j.top[1])}">${esc(j.top[1])}</span>` : ""}
        <div class="muted small">${esc(j.name || "")} · ${new Date(j.created * 1000).toLocaleString("ko-KR")}</div></div>
      <button data-open="${j.id}">보기</button><button data-del="${j.id}">삭제</button>
    </div>`).join("") : '<p class="muted">아직 없어요.</p>';
  $("#hist").querySelectorAll("[data-open]").forEach((b) => b.addEventListener("click", () => openJob(b.dataset.open)));
  $("#hist").querySelectorAll("[data-del]").forEach((b) => b.addEventListener("click", async () => {
    if (!confirm("이 분석 기록과 사진을 지울까요?")) return;
    await api("/api/job/" + b.dataset.del, { method: "DELETE" }).catch((e) => alert(e.message));
    loadHistory();
  }));
}

// ---------------------------------------------------------------- 라이브러리
async function loadLibrary() {
  let s;
  try { s = await api("/api/library"); } catch (e) { $("#lib-progress").textContent = e.message; return; }
  const src = $("#lib-source").value;
  const info = s.sources[src] || { photos: 0, areas: {} };
  $("#lib-total").innerHTML = `<p>모아 둔 사진: 위키미디어 <b>${s.sources.commons.photos.toLocaleString()}</b>장
    · Mapillary <b>${s.sources.mapillary.photos.toLocaleString()}</b>장 ${s.mapillary_token ? "" : '<span class="muted small">(Mapillary 토큰 없음)</span>'}</p>`;
  const p = s.progress || {};
  $("#lib-progress").innerHTML = p.running || p.stage ? `<div class="prog">
      <b>${esc(s.areas[p.area] || "")}</b> ${esc(p.stage || "")} ${p.total ? `${p.done.toLocaleString()} / ${p.total.toLocaleString()}` : ""}
      ${p.found ? ` · 찾은 사진 ${p.found.toLocaleString()}` : ""} ${p.elapsed_min ? ` · ${p.elapsed_min}분째` : ""}
      ${p.total ? `<div class="bar"><i style="width:${(100 * p.done) / p.total}%"></i></div>` : ""}
      ${p.error ? `<div class="muted small">최근 오류: ${esc(p.error)}</div>` : ""}</div>` : "";
  $("#areas").innerHTML = Object.entries(s.areas).map(([k, name]) => {
    const a = info.areas[k];
    const txt = a ? (a.finished ? `완료 (${esc(a.updated || "")})` : `${a.cells_done}/${a.cells_total || "?"}칸`) : "아직 없음";
    return `<div class="area"><b>${esc(name)}</b><span class="muted small">${txt}</span>
      <button data-area="${k}" ${p.running ? "disabled" : ""}>${a ? "이어서 받기" : "받기"}</button></div>`;
  }).join("");
  $("#areas").querySelectorAll("[data-area]").forEach((b) => b.addEventListener("click", async () => {
    if (b.dataset.area === "korea" && !confirm("한국 전체는 몇 시간 이상 걸리고 Codespaces 사용 시간을 많이 씁니다. 시작할까요?")) return;
    try { await api("/api/library/build", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ area: b.dataset.area, source: src }) }); loadLibrary(); }
    catch (e) { alert(e.message); }
  }));
  const cp = s.cues.progress || {};
  $("#cue-status").innerHTML = `<p>모아 둔 예시: <b>${s.cues.count}</b>장 ${cp.stage ? `<span class="muted small">· ${esc(cp.stage)} ${cp.total ? `${cp.done}/${cp.total}` : ""}</span>` : ""}</p>`;
  $("#cue-build").disabled = !!cp.running;
  const h = await api("/api/health").catch(() => null);
  if (h) $("#health").textContent = `글자 읽기 모델: ${h.ocr.ready ? "준비됨" : h.ocr.error ? "오류 " + h.ocr.error : "불러오는 중"} · 그림 모델: ${h.clip.ready ? "준비됨" : h.clip.error ? "오류 " + h.clip.error : "불러오는 중"} · 대기 중인 분석 ${h.queue}개`;
}
$("#lib-source").addEventListener("change", loadLibrary);
$("#lib-stop").addEventListener("click", () => api("/api/library/stop", { method: "POST" }).then(loadLibrary));
$("#cue-build").addEventListener("click", () => api("/api/library/cues", { method: "POST" }).then(loadLibrary).catch((e) => alert(e.message)));

// ---------------------------------------------------------------- 시작
const m = location.hash.match(/job=([0-9a-f]{12})/);
if (m) openJob(m[1]);
