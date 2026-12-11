"use strict";

function renderDataset(data) {
  const result = el("datasetResults");
  result.replaceChildren();
  message("checkStatus", data.error_count
    ? `Cần xử lý ${data.error_count} lỗi trước khi train.`
    : "Đã kiểm tra xong. Dữ liệu đạt yêu cầu về cấu trúc và nhãn.");
  const splits = Object.entries(data.splits);
  if (splits.length) {
    const table = element("table");
    const heading = table.createTHead().insertRow();
    for (const name of ["Tập", "Ảnh", ...data.classes.map(c => c.label), "Nhãn rỗng"]) {
      heading.append(element("th", name));
    }
    const body = table.createTBody();
    for (const [split, row] of splits) {
      const tr = body.insertRow();
      for (const value of [split, row.images, ...row.counts, row.backgrounds]) {
        tr.insertCell().textContent = value;
      }
    }
    const wrap = element("div", undefined, "tablewrap");
    wrap.append(table);
    result.append(wrap);
  }
  for (const detail of [...data.errors, ...data.warnings]) {
    result.append(element("p", detail, "data-issue"));
  }
  if (data.error_count > data.errors.length) {
    result.append(element("p", `Hiển thị ${data.errors.length} lỗi đầu tiên.`, "muted"));
  }
  const gallery = element("div", undefined, "samples");
  for (const [split, row] of splits) {
    if (!row.sample) continue;
    const item = element("figure");
    const img = element("img");
    img.src = row.sample.image;
    img.alt = "Ảnh có khung gán nhãn trong tập " + split;
    item.append(img, element("figcaption", split + " · " + row.sample.name));
    gallery.append(item);
  }
  result.append(gallery);
}

el("checkData").onclick = async () => {
  el("checkData").disabled = true;
  el("datasetResults").replaceChildren();
  message("checkStatus", "Đang đọc ảnh và kiểm tra nhãn…");
  try {
    const response = await api("/api/training/check", post({}));
    renderDataset(await response.json());
  } catch (e) {
    message("checkStatus", e.message);
  } finally {
    el("checkData").disabled = false;
  }
};

function updateCommand() {
  const form = el("commandForm");
  el("trainCommand").textContent = form.checkValidity()
    ? ["python src/train.py --data configs/data.yaml",
       "--model", el("trainModel").value, "--device", el("device").value,
       "--epochs", String(el("epochs").valueAsNumber), "--name", el("runName").value].join(" ")
    : "";
  message("copyStatus", "");
}
el("commandForm").oninput = updateCommand;
el("commandForm").onsubmit = async (event) => {
  event.preventDefault();
  try {
    await navigator.clipboard.writeText(el("trainCommand").textContent);
    message("copyStatus", "Đã sao chép lệnh.");
  } catch {
    message("copyStatus", "Hãy chọn và sao chép lệnh trong ô phía trên.");
  }
};
updateCommand();

el("trialForm").onsubmit = async (event) => {
  event.preventDefault();
  const model = el("trialWeights").files[0];
  const video = el("trialVideo").files[0];
  if (!model.name.toLowerCase().endsWith(".pt") || !model.size || model.size > 512 * 1024 ** 2) {
    return message("trialStatus", "Chọn trọng số .pt từ 1 byte đến 512 MB.");
  }
  if (!video.size || video.size > 2 * 1024 ** 3) {
    return message("trialStatus", "Chọn tệp video từ 1 byte đến 2 GB.");
  }
  el("trialStart").disabled = true;
  message("trialStatus", "Đang nạp trọng số và video…");
  try {
    await api("/api/training/trial", post({
      "X-Source-Type": "file", "X-File-Name": encodeURIComponent(video.name),
      "X-Model-Bytes": String(model.size)
    }, new Blob([model, video])));
    tab = "observe";
    message("trialStatus", "");
    message("notice", "");
    controls();
    await sync();
  } catch (e) {
    message(tab === "trainTab" ? "trialStatus" : "notice", e.message);
  } finally {
    el("trialStart").disabled = false;
  }
};

// Both training reports use one record per line and comma-separated numeric or label fields.
function reportRows(text, columns) {
  const lines = text.trim().split(/\r?\n/).filter(line => line.trim());
  function fields(line) {
    return line.split(",").map(value => value.trim().replace(/^"([^"]*)"$/, "$1").trim());
  }
  const header = fields(lines.shift() || "");
  const indexes = columns.map(column => header.indexOf(column));
  if (indexes.includes(-1)) {
    throw new Error("Thiếu cột " + columns.filter((_, i) => indexes[i] < 0).join(", ") + ". Kiểm tra loại tệp đã chọn.");
  }
  if (!lines.length) throw new Error("Tệp chỉ có tiêu đề, chưa có số liệu.");
  return lines.map((line, i) => {
    const values = fields(line);
    if (values.length !== header.length) throw new Error(`Sai số cột ở dòng ${i + 2}.`);
    return indexes.map(index => values[index]);
  });
}

function fraction(value, column) {
  const number = Number(value);
  if (!value || !Number.isFinite(number) || number < 0 || number > 1) {
    throw new Error(`Cột ${column} cần giá trị từ 0 đến 1.`);
  }
  return number;
}
const metricPercent = new Intl.NumberFormat("vi-VN", {style: "percent", maximumFractionDigits: 2});

function testMetrics(text) {
  const names = behaviorClasses.map(c => c.name);
  const metrics = ["precision", "recall", "mAP50-95"];
  const data = reportRows(text, ["class_id", "class_name", "instances", ...metrics]);
  const parsed = new Map();
  for (const [id, name, instances, ...values] of data) {
    if (!names.includes(name) || id !== String(names.indexOf(name)) || parsed.has(name)) {
      throw new Error("ID và tên lớp phải khớp configs/data.yaml, mỗi lớp xuất hiện một lần.");
    }
    if (!/^\d+$/.test(instances) || !Number.isSafeInteger(Number(instances))) {
      throw new Error("Số mẫu test phải là số nguyên không âm.");
    }
    const count = Number(instances);
    parsed.set(name, {count, scores: count ? values.map((v, i) => fraction(v, metrics[i])) : []});
  }
  const legacy = parsed.size === 3 && ["raising_hand", "writing", "reading"].every(name => parsed.has(name));
  if (!legacy && parsed.size !== names.length) throw new Error("Báo cáo thiếu lớp trong configs/data.yaml.");

  const table = element("table");
  if (legacy) table.createCaption().textContent = "Kết quả mô hình ba lớp cũ";
  const head = table.createTHead().insertRow();
  for (const label of ["Hành vi", "Nhóm", "Số mẫu", "Precision", "Recall", "AP50-95"]) head.append(element("th", label));
  const body = table.createTBody();
  for (const {name, group, label} of behaviorClasses) {
    if (!parsed.has(name)) continue;
    const {count, scores} = parsed.get(name);
    const row = body.insertRow();
    row.append(element("th", label));
    row.insertCell().textContent = groupTitle[group];
    row.insertCell().textContent = count;
    if (count) {
      for (const score of scores) row.insertCell().textContent = metricPercent.format(score);
    } else {
      const note = row.insertCell();
      note.colSpan = metrics.length;
      note.textContent = "Chưa có mẫu đánh giá";
    }
  }
  return table;
}

function epochMetrics(text) {
  const metric = "metrics/mAP50-95(B)";
  const points = [];
  for (const [epoch, value] of reportRows(text, ["epoch", metric])) {
    const number = Number(epoch);
    if (!/^\d+$/.test(epoch) || !Number.isSafeInteger(number) || number <= (points.at(-1)?.epoch ?? 0)) {
      throw new Error("Epoch phải là số nguyên dương, tăng dần theo từng dòng.");
    }
    points.push({epoch: number, score: fraction(value, metric)});
  }
  const first = points[0], last = points.at(-1);
  const best = points.reduce((a, b) => b.score > a.score ? b : a);
  const fig = element("figure", undefined, "epoch-figure");
  const caption = element("figcaption", `Cao nhất ${metricPercent.format(best.score)} ở epoch ${best.epoch}. Epoch cuối (${last.epoch}) đạt ${metricPercent.format(last.score)}.`);
  function svgNode(tag, attributes, content) {
    const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
    for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
    if (content !== undefined) node.textContent = content;
    return node;
  }
  const svg = svgNode("svg", {viewBox: "0 0 500 190", role: "img", "aria-label": "mAP50-95 trên tập validation theo epoch. " + caption.textContent});
  const x = epoch => first === last ? 263 : 48 + 430 * (epoch - first.epoch) / (last.epoch - first.epoch);
  const y = score => 150 - 130 * score;
  for (const score of [0, 0.5, 1]) {
    svg.append(svgNode("line", {x1: 48, x2: 478, y1: y(score), y2: y(score), stroke: "#cad7d1"}));
    svg.append(svgNode("text", {x: 41, y: y(score) + 4, "text-anchor": "end"}, metricPercent.format(score)));
  }
  svg.append(svgNode("polyline", {points: points.map(p => x(p.epoch) + "," + y(p.score)).join(" "),
    fill: "none", stroke: "#096b60", "stroke-width": 3, "stroke-linejoin": "round"}));
  for (const point of new Set([first, last])) {
    svg.append(svgNode("circle", {cx: x(point.epoch), cy: y(point.score), r: 4, fill: "#096b60"}));
    svg.append(svgNode("text", {x: x(point.epoch), y: 177, "text-anchor": "middle"}, String(point.epoch)));
  }
  if (first !== last) svg.append(svgNode("text", {x: 263, y: 177, "text-anchor": "middle"}, "Epoch"));
  fig.append(svg, caption);
  return fig;
}

function bindReport(inputId, render) {
  const input = el(inputId);
  const view = el(inputId + "View");
  input.onchange = async () => {
    const file = input.files[0];
    view.replaceChildren();
    message(inputId + "Status", file ? "Đang đọc báo cáo…" : "");
    if (!file) return;
    try {
      const text = await file.text();
      if (input.files[0] !== file) return;
      view.replaceChildren(render(text));
      message(inputId + "Status", "");
    } catch (error) {
      if (input.files[0] === file) message(inputId + "Status", error.message || "Không đọc được tệp CSV.");
    }
  };
}
bindReport("testReport", testMetrics);
bindReport("epochReport", epochMetrics);
