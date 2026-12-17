"use strict";
const el = (id) => document.getElementById(id);
let behaviorClasses = [];
const groupTitle = {focused: "Tập trung", distracted: "Mất tập trung"};
function updateBehaviorClasses(classes) {
  if (!classes || JSON.stringify(classes) === JSON.stringify(behaviorClasses)) return;
  behaviorClasses = classes;
  el("testReport").disabled = false;
  el("behaviorGroups").replaceChildren();
  for (const [key, title] of Object.entries(groupTitle)) {
    const line = element("p");
    line.append(element("strong", title + " · "));
    line.append(classes.filter(c => c.group === key).map(c => c.label + " (" + c.id + ")").join(", "));
    el("behaviorGroups").append(line);
  }
  if (typeof renderDefaultTrainingResults === "function") renderDefaultTrainingResults();
}
const format = (t) =>
  [Math.floor(t / 60), Math.floor(t % 60)]
    .map((n) => String(n).padStart(2, "0"))
    .join(":");
const element = (tag, text, cls) => {
  const node = document.createElement(tag);
  if (text !== undefined) node.textContent = text;
  if (cls) node.className = cls;
  return node;
};
let session = null,
  ready = false,
  weightsName = "",
  personWeightsName = "",
  defaultsApplied = false,
  online = false,
  tab = location.hash === "#huan-luyen" ? "trainTab" : "observe",
  points = [],
  students = [];
let frame = null,
  sampleId = null,
  generation = 0,
  playing = null,
  pending = false;
let fileURL = "",
  imageURL = "",
  cameraURL = "";
const busy = () => session && ["starting", "running"].includes(session.phase);
const complete = () => session && ["done", "stopped"].includes(session.phase);
const endpoint = (path) => "/api/" + session.id + "/" + path;
const titleOf = (key) => behaviorClasses.find(c => c.name === key)?.label || key;
function message(id, text) {
  el(id).textContent = text;
  el(id).hidden = !text;
}
async function api(path, options) {
  const res = await fetch(path, options);
  if (!res.ok)
    throw new Error((await res.json()).error || "Không thể đọc dữ liệu.");
  return res;
}
function post(headers, body) {
  return {
    method: "POST",
    headers: { "X-Classroom-Request": "1", ...headers },
    body,
  };
}
function pause() {
  clearInterval(playing);
  playing = null;
  el("play").textContent = "▶";
  el("play").setAttribute("aria-label", "Phát lại");
}
function controls() {
  el("workspace").hidden = !session;
  el("emptySource").hidden = !!session;
  el("name").textContent = session?.name || "";
  el("state").textContent = {
    starting: "Đang mở nguồn",
    running: "Đang phân tích",
    done: "Hoàn tất",
    stopped: "Đã dừng",
    error: "Lỗi nguồn",
  }[session?.phase] || "";
  el("stop").hidden = !busy();
  el("source").disabled = !!busy();
  el("review").disabled = !complete();
  el("title").textContent =
    tab === "observe" ? "Quan sát lớp" : "Xem lại tiết học";
  el("training").hidden = tab !== "trainTab";
  el("observation").hidden = tab === "trainTab";
  document.title = (tab === "trainTab" ? "Huấn luyện" : el("title").textContent) + " · Lớp học";
  for (const id of ["observe", "review", "trainTab"]) {
    if (tab === id) el(id).setAttribute("aria-current", "page");
    else el(id).removeAttribute("aria-current");
  }
  el("report").hidden = tab !== "review";
  el("transport").hidden = !!session?.is_image;
  el("seek").disabled = points.length <= 1 || !!busy();
  el("play").disabled = !points.length || !!busy() || points.length === 1;
  el("seek").max = points.at(-1)?.[1] || session?.total || 0;
  const end = busy() ? session.total : points.at(-1)?.[1];
  el("clock").textContent =
    format(frame?.time || 0) + (end != null ? " / " + format(end) : "");
  if (busy() && session.total)
    el("state").textContent +=
      " · " +
      Math.min(100, Math.round((100 * session.time) / session.total)) +
      "%";
}
function renderFrame() {
  const pic = el("frame");
  el("picture").style.minHeight = frame?.image ? "" : "240px";
  pic.hidden = !frame?.image;
  if (frame?.image) {
    if (pic.getAttribute("src") !== frame.image) pic.src = frame.image;
  }
  el("boxes").replaceChildren();
  for (const [id, key, x, y, right, bottom] of frame?.boxes || []) {
    const isDistracted = behaviorClasses.find((c) => c.name === key)?.group === "distracted";
    const box = element("div", undefined, isDistracted ? "box distracted" : "box");
    Object.assign(box.style, {
      left: x * 100 + "%",
      top: y * 100 + "%",
      width: (right - x) * 100 + "%",
      height: (bottom - y) * 100 + "%",
    });
    box.append(
      element(
        "span",
        (id == null ? "" : "#" + String(id).padStart(2, "0") + " · ") +
          titleOf(key),
      ),
    );
    el("boxes").append(box);
  }
  const frameCounts = frame?.counts || {};
  const total = Object.values(frameCounts).reduce((s, n) => s + n, 0);
  el("count").textContent = frame ? total : "—";
  const groupTotals = {focused: 0, distracted: 0};
  for (const c of behaviorClasses) groupTotals[c.group] += frameCounts[c.name] || 0;
  const grouped = groupTotals.focused + groupTotals.distracted;
  let summary = "";
  if (frame && session?.has_focus_groups) {
    const ratio = grouped ? Math.round(100 * groupTotals.focused / grouped) + "%" : "—";
    summary = `Nhóm tập trung: ${groupTotals.focused} · Nhóm mất tập trung: ${groupTotals.distracted}. Tỉ lệ nhóm tập trung: ${ratio}.`;
  }
  message("groupSummary", summary);
  el("bars").replaceChildren();
  const activeKeys = new Set(
    session?.states?.length
      ? session.states
      : behaviorClasses.map((c) => c.name),
  );
  for (const key of Object.keys(frameCounts)) activeKeys.add(key);
  const groupOf = (key) => behaviorClasses.find((c) => c.name === key)?.group;
  const appendBar = (key, group) => {
    const n = frameCounts[key] || 0;
    const cls = ["barrow", n ? "" : "zero", group === "distracted" ? "distracted" : ""]
      .filter(Boolean)
      .join(" ");
    const row = element("div", undefined, cls),
      line = element("div");
    line.append(element("span", titleOf(key)), element("b", String(n)));
    const track = element("div", undefined, "track"),
      fill = element("i");
    fill.style.width = total ? (n * 100) / total + "%" : "0%";
    track.append(fill);
    row.append(line, track);
    el("bars").append(row);
  };
  const keys = Array.from(activeKeys);
  const hasBothGroups =
    keys.some((k) => groupOf(k) === "focused") &&
    keys.some((k) => groupOf(k) === "distracted");
  if (hasBothGroups) {
    for (const [group, heading] of Object.entries(groupTitle)) {
      const members = keys.filter((k) => groupOf(k) === group);
      if (!members.length) continue;
      el("bars").append(element("div", heading, "bargroup"));
      for (const key of members) appendBar(key, group);
    }
    for (const key of keys.filter((k) => !groupOf(k))) appendBar(key);
  } else {
    for (const key of keys) appendBar(key, groupOf(key));
  }
  el("summaryNote").textContent = !frame
    ? "Đang chờ khung hình."
    : total
      ? "Số lượng theo hành vi quan sát được."
      : "Chưa phát hiện học sinh trong khung hình này.";
  controls();
  el("seek").value = frame?.time || 0;
}
async function selectFrame(index) {
  const token = ++generation;
  const value = await (await api(endpoint("frame/" + index))).json();
  if (token !== generation) return;
  sampleId = index;
  frame = value;
  renderFrame();
  if (tab === "review") highlightChart();
}
function nearest(t) {
  let lo = 0,
    hi = points.length - 1;
  while (lo < hi) {
    const mid = Math.floor((lo + hi + 1) / 2);
    if (points[mid][1] <= t) lo = mid;
    else hi = mid - 1;
  }
  return points[lo];
}
async function seek(t) {
  if (!points.length) return;
  const point = nearest(t);
  if (point[0] !== sampleId) await selectFrame(point[0]);
}
el("seek").oninput = (e) => {
  pause();
  seek(Number(e.target.value)).catch(showError);
};
el("play").onclick = async () => {
  if (playing) return pause();
  if (!points.length) return;
  try {
    if (sampleId === points.at(-1)[0]) await selectFrame(points[0][0]);
    const from = frame.time,
      start = performance.now();
    el("play").textContent = "Ⅱ";
    el("play").setAttribute("aria-label", "Tạm dừng");
    playing = setInterval(async () => {
      if (pending) return;
      pending = true;
      try {
        const t = from + (performance.now() - start) / 1000;
        await seek(t);
        if (t >= points.at(-1)[1]) pause();
      } catch (e) {
        pause();
        showError(e);
      } finally {
        pending = false;
      }
    }, 125);
  } catch (e) {
    showError(e);
  }
};
el("labels").onchange = () => {
  el("boxes").hidden = !el("labels").checked;
};
el("expand").onclick = async () => {
  try {
    await el("stage").requestFullscreen();
  } catch {
    message("notice", "Trình duyệt chưa hỗ trợ phóng to khung hình.");
  }
};
el("frame").onload = () => {
  el("picture").style.setProperty(
    "--ratio",
    el("frame").naturalWidth / el("frame").naturalHeight,
  );
};
const showError = (e) => message("notice", e.message);
function highlightChart() {
  let selected;
  for (const b of el("chart").children) {
    if (+b.dataset.time <= (frame?.time ?? 0)) selected = b;
    b.classList.remove("selected");
  }
  selected?.classList.add("selected");
}
function chart() {
  const key = el("metric").value,
    buckets = [],
    size = Math.max(1, Math.ceil(points.length / 80));
  for (let i = 0; i < points.length; i += size) {
    const group = points.slice(i, i + size);
    buckets.push(
      group.reduce((best, p) =>
        (p[2][key] || 0) > (best[2][key] || 0) ? p : best,
      ),
    );
  }
  const max = Math.max(1, ...buckets.map((p) => p[2][key] || 0));
  el("chart").replaceChildren();
  for (const [id, t, counts] of buckets) {
    const b = element("button"),
      v = counts[key] || 0;
    b.title = format(t) + " · " + v + " học sinh";
    b.setAttribute("aria-label", b.title);
    b.dataset.time = t;
    const bar = element("i");
    bar.style.height = (100 * v) / max + "%";
    b.append(bar);
    b.onclick = () => {
      pause();
      selectFrame(id).catch(showError);
    };
    el("chart").append(b);
  }
  el("chartEnd").textContent = format(points.at(-1)?.[1] || 0);
  highlightChart();
}
function report() {
  const keys = new Set(session?.states || []);
  for (const p of points) Object.keys(p[2]).forEach((k) => keys.add(k));
  const select = el("metric");
  const old = select.value;
  select.replaceChildren();
  for (const k of keys) select.add(new Option(titleOf(k), k));
  if (keys.has(old)) select.value = old;
  select.disabled = !keys.size;
  chart();
  const wrap = el("students");
  wrap.replaceChildren();
  if (students.length) {
    const table = element("table"),
      head = table.createTHead().insertRow();
    ["Mã", "Thời gian xuất hiện", ...Array.from(keys, titleOf)].forEach((s) =>
      head.append(element("th", s)),
    );
    const body = table.createTBody();
    for (const row of students) {
      const tr = body.insertRow();
      [
        "#" + row.track_id,
        row.visible_s + " s",
        ...Array.from(keys, (k) => (row[k + "_s"] || 0) + " s"),
      ].forEach((s) => (tr.insertCell().textContent = s));
    }
    wrap.append(table);
  } else
    wrap.append(element("p", "Chưa có mã theo dõi trong phiên này.", "muted"));
  el("framesCsv").href = endpoint("frames.csv");
  el("studentsCsv").href = endpoint("students.csv");
}
el("metric").onchange = chart;
el("trainTab").onclick = () => {
  pause();
  tab = "trainTab";
  controls();
};
el("observe").onclick = () => {
  tab = "observe";
  controls();
};
el("review").onclick = () => {
  tab = "review";
  report();
  controls();
};
async function finish() {
  const id = session.id;
  const data = await (await api(endpoint("review"))).json();
  if (session?.id !== id) return;
  points = data.points;
  students = data.students;
  if (points.length) await selectFrame(points.at(-1)[0]);
  if (tab === "review") report();
  controls();
}
async function sync() {
  const data = await (await api("/api/status")).json();
  if (!online && el("notice").textContent.startsWith("Mất kết nối"))
    message("notice", "");
  online = true;
  ready = data.ready;
  weightsName = data.weights || "";
  personWeightsName = data.stage1_weights || "";
  el("inferPersonTracker").disabled = !personWeightsName;
  if (data.defaults && !defaultsApplied) {
    defaultsApplied = true;
    el("inferConf").value = String(data.defaults.conf);
    el("inferDistractedConf").value = String(data.defaults.distracted_conf ?? 0.2);
    const size = String(data.defaults.imgsz ?? 0);
    if (![...el("inferImgsz").options].some((o) => o.value === size)) {
      el("inferImgsz").add(new Option(size, size));
    }
    el("inferImgsz").value = size;
    el("inferTracker").value = data.defaults.tracker || "bytetrack.yaml";
    const tfps = String(data.defaults.target_fps ?? 8);
    if (![...el("inferTargetFps").options].some((o) => o.value === tfps)) {
      el("inferTargetFps").add(new Option(tfps + " FPS", tfps));
    }
    el("inferTargetFps").value = tfps;
    el("inferPersonTracker").checked = !!data.defaults.person_tracker && !!personWeightsName;
    el("inferAgnostic").checked = data.defaults.agnostic_nms !== false;
  }
  updateBehaviorClasses(data.classes);
  const next = data.session,
    changed = session?.id !== next?.id;
  const prior = session?.phase;
  if (changed) {
    pause();
    generation++;
    if (tab !== "trainTab") tab = "observe";
    points = [];
    frame = null;
    sampleId = null;
    students = [];
  }
  session = next;
  if (changed) {
    message("notice", "");
    renderFrame();
  }
  if (!session) return;
  if (
    complete() &&
    (changed ||
      prior !== session.phase ||
      (!points.length && session.frame !== null))
  ) {
    await finish();
    message(
      "notice",
      session.phase === "stopped"
        ? "Đã dừng ở " +
            format(session.time) +
            ". Có thể xem lại đoạn đã phân tích."
        : session.is_image
          ? "Đã nhận diện xong bức ảnh. Có thể phóng to, bật/tắt khung hoặc mở “Xem lại tiết học” để tải CSV."
          : "Đã phân tích xong. Chọn “Xem lại tiết học” để mở báo cáo.",
    );
  } else if (busy() && session.frame !== null && sampleId !== session.frame)
    await selectFrame(session.frame);
  else if (session.phase === "error") message("notice", session.error);
  controls();
}
async function poll() {
  try {
    await sync();
  } catch {
    online = false;
    message("notice", "Mất kết nối với ứng dụng. Đang thử kết nối lại.");
  }
  setTimeout(poll, 850);
}
const dialog = el("dialog");
function updateSource() {
  const kind = el("kind").value;
  el("imageRow").hidden = kind !== "image";
  el("fileRow").hidden = kind !== "file";
  el("urlRow").hidden = kind !== "rtsp";
  el("previewCam").hidden = kind === "file" || kind === "image";
  el("targetFpsRow").hidden = kind === "image";
  el("cameraImage").hidden = true;
  const infoParts = [];
  if (ready && weightsName) infoParts.push("Hành vi: " + weightsName);
  if (personWeightsName) infoParts.push("Tầng 1: " + personWeightsName);
  message("weightInfo", infoParts.join(" · "));
  el("weightNote").hidden = ready;
  el("start").disabled = !online || !ready;
  message("sourceError", "");
}
function inferenceHeaders() {
  const conf = Number(el("inferConf").value);
  const distractedConf = Number(el("inferDistractedConf").value);
  if (!Number.isFinite(conf) || conf < 0.05 || conf > 0.95) {
    throw new Error("Ngưỡng tập trung phải từ 0,05 đến 0,95.");
  }
  if (!Number.isFinite(distractedConf) || distractedConf < 0.05 || distractedConf > 0.95) {
    throw new Error("Ngưỡng mất tập trung phải từ 0,05 đến 0,95.");
  }
  return {
    "X-Conf": String(conf),
    "X-Distracted-Conf": String(distractedConf),
    "X-Imgsz": el("inferImgsz").value,
    "X-Tracker": el("inferTracker").value,
    "X-Target-Fps": el("inferTargetFps").value,
    "X-Person-Tracker": el("inferPersonTracker").checked && !el("inferPersonTracker").disabled ? "1" : "0",
    "X-Agnostic-Nms": el("inferAgnostic").checked ? "1" : "0",
  };
}
el("source").onclick = () => {
  updateSource();
  dialog.showModal();
};
el("kind").onchange = updateSource;
el("imageFile").onchange = () => {
  URL.revokeObjectURL(imageURL);
  const f = el("imageFile").files[0];
  imageURL = f ? URL.createObjectURL(f) : "";
  el("previewImage").hidden = !f;
  if (f) el("previewImage").src = imageURL;
  else el("previewImage").removeAttribute("src");
};
el("file").onchange = () => {
  URL.revokeObjectURL(fileURL);
  const f = el("file").files[0];
  fileURL = f ? URL.createObjectURL(f) : "";
  el("previewVideo").hidden = !f;
  if (f) el("previewVideo").src = fileURL;
  else el("previewVideo").removeAttribute("src");
};
el("previewVideo").onerror = () =>
  message(
    "sourceError",
    "Trình duyệt chưa xem thử được định dạng này. Bạn vẫn có thể thử phân tích.",
  );
dialog.onclose = () => el("previewVideo").pause();
function headers() {
  const kind = el("kind").value,
    h = { "X-Source-Type": kind };
  if (kind === "image") {
    const f = el("imageFile").files[0];
    if (!f) throw new Error("Hãy chọn một tệp ảnh.");
    if (!f.size || f.size > 50 * 1024 ** 2)
      throw new Error("Chọn tệp ảnh từ 1 byte đến 50 MB.");
    h["X-File-Name"] = encodeURIComponent(f.name);
  } else if (kind === "file") {
    const f = el("file").files[0];
    if (!f) throw new Error("Hãy chọn một tệp video.");
    h["X-File-Name"] = encodeURIComponent(f.name);
  } else if (kind === "rtsp") {
    const url = el("url").value.trim();
    if (!/^rtsp:\/\//i.test(url))
      throw new Error("Nhập địa chỉ bắt đầu bằng rtsp://.");
    h["X-Source-Url"] = encodeURIComponent(url);
  }
  return h;
}
el("previewCam").onclick = async () => {
  const b = el("previewCam");
  b.disabled = true;
  message("sourceError", "");
  try {
    const res = await api("/api/preview", post(headers()));
    URL.revokeObjectURL(cameraURL);
    cameraURL = URL.createObjectURL(await res.blob());
    el("cameraImage").src = cameraURL;
    el("cameraImage").hidden = false;
  } catch (e) {
    message("sourceError", e.message);
  } finally {
    b.disabled = false;
  }
};
el("start").onclick = async () => {
  const b = el("start");
  b.disabled = true;
  b.textContent = "Đang mở…";
  message("sourceError", "");
  try {
    const h = { ...headers(), ...inferenceHeaders() };
    const body =
      h["X-Source-Type"] === "image"
        ? el("imageFile").files[0]
        : h["X-Source-Type"] === "file"
          ? el("file").files[0]
          : undefined;
    await api("/api/start", post(h, body));
    message("notice", "");
    dialog.close();
    await sync();
  } catch (e) {
    message("sourceError", e.message);
  } finally {
    b.textContent = "Bắt đầu phân tích";
    b.disabled = !ready;
  }
};
el("stop").onclick = async () => {
  el("stop").disabled = true;
  try {
    await api(endpoint("stop"), post({}));
    message("notice", "Đang hoàn tất phần đã phân tích.");
  } catch (e) {
    showError(e);
  } finally {
    el("stop").disabled = false;
  }
};
renderFrame();
poll();
