"use strict";

function renderDataset(data, result) {
  result.replaceChildren();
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

const issueLabels = {
  all: "Tất cả", auto: "Tự động cách ly", review: "Cần xem lại", leak: "Gần trùng khác tập",
  near: "Ảnh gần trùng", conflict: "Bản trùng khác nhãn", blur: "Ảnh mờ",
  dark: "Ảnh tối", bright: "Ảnh quá sáng", overlap: "Khung chồng lấn",
  edge: "Khung vượt mép", repeat: "Dòng nhãn trùng", sleeping: "Nhãn Ngủ gật",
  looking_front: "Nhãn Nhìn bảng"
};
let datasetScan, cleanResult, issuePage;
const selectedIssues = new Set();
const pageSize = 6;

async function dataRequest(action, params) {
  const response = await api("/api/training/" + action, post({"Content-Type": "application/json"},
    JSON.stringify({scan: datasetScan.scan, ...params})));
  return response.json();
}

function matchesIssue(item, filter) {
  if (filter === "all") return true;
  if (filter === "auto") return !!item.errors.length;
  if (filter === "review") return !item.errors.length;
  return Object.hasOwn(item.notes, filter);
}

function updateSelection() {
  message("selectionCount", selectedIssues.size + " mục được chọn thêm để cách ly");
}

async function showPreview(container, id, label) {
  const fig = element("figure");
  const caption = element("figcaption", "Đang tải ảnh…");
  fig.append(caption);
  container.append(fig);
  try {
    const data = await dataRequest("preview", {id});
    const image = element("img");
    image.alt = label;
    image.src = data.image;
    caption.textContent = label;
    fig.prepend(image);
  } catch (error) {
    caption.textContent = error.message;
  }
}

function renderIssue(item) {
  const card = element("article", undefined, "issue-card");
  const title = element("strong", item.name);
  card.append(title);
  const images = element("div", undefined, "samples");
  if (item.preview) showPreview(images, item.id, "Ảnh đang duyệt");
  if (item.reference != null) showPreview(images, item.reference, "Ảnh đối chiếu");
  card.append(images);
  for (const text of [...item.errors, ...Object.values(item.notes)]) {
    card.append(element("p", text, "data-issue"));
  }
  if (item.errors.length) {
    card.append(element("span", "Tự động cách ly", "auto-tag"));
  } else {
    const check = element("input");
    check.type = "checkbox";
    check.checked = selectedIssues.has(item.id);
    check.onchange = () => {
      if (check.checked) selectedIssues.add(item.id);
      else selectedIssues.delete(item.id);
      updateSelection();
    };
    const label = element("label", undefined, "issue-choice");
    label.append(check, "Cách ly");
    card.append(label);
  }
  return card;
}

function renderIssues() {
  const rows = datasetScan.issues.filter(row => matchesIssue(row, el("issueFilter").value));
  const start = issuePage * pageSize;
  el("issueList").replaceChildren(...rows.slice(start, start + pageSize).map(renderIssue));
  el("issuePages").hidden = rows.length <= pageSize;
  el("prevIssues").disabled = !issuePage;
  el("nextIssues").disabled = start + pageSize >= rows.length;
  message("issuePage", `${start + 1}–${Math.min(rows.length, start + pageSize)} / ${rows.length}`);
}
el("issueFilter").onchange = () => { issuePage = 0; renderIssues(); };
el("prevIssues").onclick = () => { issuePage--; renderIssues(); };
el("nextIssues").onclick = () => { issuePage++; renderIssues(); };

function showScan(data) {
  datasetScan = data;
  const {issues, splits} = data;
  const total = Object.values(splits).reduce((sum, row) => sum + row.images, 0);
  const auto = issues.filter(item => item.errors.length).length;
  message("checkStatus", "Đã quét xong. Bảng dưới đây đếm các khung hợp lệ, mỗi dòng trùng chỉ tính một lần.");
  renderDataset(data, el("datasetResults"));
  const stats = [[total, "Ảnh đã quét"], [auto, "Mục tự động cách ly"], [issues.length - auto, "Mục cần xem lại"]];
  el("cleanSummary").replaceChildren(...stats.map(([value, label]) => {
    const stat = element("div");
    stat.append(element("strong", value.toLocaleString("vi-VN")), label);
    return stat;
  }));
  el("cleanPanel").hidden = false;
  el("reviewPanel").hidden = !issues.length;
  const filter = el("issueFilter");
  filter.replaceChildren();
  for (const [key, label] of Object.entries(issueLabels)) {
    const count = issues.filter(row => matchesIssue(row, key)).length;
    if (count) filter.add(new Option(`${label} (${count})`, key));
  }
  selectedIssues.clear();
  updateSelection();
  if (issues.length) filter.onchange();
}

el("checkData").onclick = async () => {
  el("checkData").disabled = true;
  el("cleanPanel").hidden = true;
  el("cleanResults").hidden = true;
  el("datasetResults").replaceChildren();
  message("cleanStatus", "");
  message("checkStatus", "Đang kiểm tra ảnh, nhãn và tìm ảnh trùng trong ba tập…");
  try {
    const response = await api("/api/training/check", post({}));
    showScan(await response.json());
  } catch (e) {
    message("checkStatus", e.message);
  } finally {
    el("checkData").disabled = false;
  }
};

el("cleanData").onclick = async () => {
  el("cleanData").disabled = el("checkData").disabled = true;
  el("reviewPanel").inert = true;
  message("cleanStatus", "Đang tạo bản sao và tách các mục cách ly…");
  try {
    cleanResult = await dataRequest("clean", {selected: [...selectedIssues]});
    const {classes, data, report, after, quarantined, removed_rows} = cleanResult;
    el("cleanResults").hidden = false;
    renderDataset({...after, classes}, el("afterTable"));
    message("cleanPath", "Cấu hình " + data + " · Báo cáo " + report);
    const ready = !after.error_count;
    message("cleanStatus", `Đã cách ly ${quarantined} mục và bỏ ${removed_rows} dòng lặp. ` +
      (ready ? "Lệnh huấn luyện đã chuyển sang bản sạch." : "Bản sạch còn thiếu dữ liệu. Hãy bổ sung rồi quét lại."));
    const select = el("trainData");
    const name = data.split("/").at(-2);
    select.add(new Option("Bản sạch " + name + (ready ? "" : " · Chưa đủ mẫu"), ready ? data : ""));
    select.selectedIndex = select.options.length - 1;
    updateCommand();
  } catch (error) {
    message("cleanStatus", error.message);
  } finally {
    el("cleanData").disabled = el("checkData").disabled = false;
    el("reviewPanel").inert = false;
  }
};

function downloadJSON(data, name) {
  const file = new Blob([JSON.stringify(data, null, 2)], {type: "application/json"});
  const link = element("a");
  link.href = URL.createObjectURL(file);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
el("downloadScan").onclick = () => {
  const splits = {};
  for (const [key, {sample, ...counts}] of Object.entries(datasetScan.splits)) splits[key] = counts;
  downloadJSON({...datasetScan, splits}, "kiem-tra.json");
};
el("downloadClean").onclick = () => downloadJSON(cleanResult, "lam-sach.json");
