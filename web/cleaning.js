"use strict";

function renderDataset(data, result) {
  result.replaceChildren();
  const splits = Object.entries(data.splits);
  if (splits.length) {
    const table = element("table");
    const heading = table.createTHead().insertRow();
    for (const name of [t("clean.colSplit"), t("clean.colImages"), ...data.classes.map(c => titleOf(c.name)), t("clean.colEmptyLabels")]) {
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
    result.append(element("p", trBackend(detail), "data-issue"));
  }
  const gallery = element("div", undefined, "samples");
  for (const [split, row] of splits) {
    if (!row.sample) continue;
    const item = element("figure");
    const img = element("img");
    img.src = row.sample.image;
    img.alt = t("clean.sampleAlt", { split });
    item.append(img, element("figcaption", split + " · " + row.sample.name));
    gallery.append(item);
  }
  result.append(gallery);
}

const ISSUE_KEYS = [
  "all", "auto", "review", "leak", "near", "conflict", "blur",
  "dark", "bright", "overlap", "edge", "repeat", "sleeping", "looking_front",
];
let datasetScan, cleanResult, issuePage;
const selectedIssues = new Set();
const pageSize = 6;

async function dataRequest(action, params) {
  const response = await api("/api/training/" + action, post({ "Content-Type": "application/json" },
    JSON.stringify({ scan: datasetScan.scan, ...params })));
  return response.json();
}

function matchesIssue(item, filter) {
  if (filter === "all") return true;
  if (filter === "auto") return !!item.errors.length;
  if (filter === "review") return !item.errors.length;
  return Object.hasOwn(item.notes, filter);
}

function updateSelection() {
  message("selectionCount", t("clean.selectedCount", { n: selectedIssues.size }));
}

async function showPreview(container, id, label) {
  const fig = element("figure");
  const caption = element("figcaption", t("clean.loadingImg"));
  fig.append(caption);
  container.append(fig);
  try {
    const data = await dataRequest("preview", { id });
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
  if (item.preview) showPreview(images, item.id, t("clean.imgCurrent"));
  if (item.reference != null) showPreview(images, item.reference, t("clean.imgRef"));
  card.append(images);
  for (const text of [...item.errors, ...Object.values(item.notes)]) {
    card.append(element("p", trBackend(text), "data-issue"));
  }
  if (item.errors.length) {
    card.append(element("span", t("clean.autoTag"), "auto-tag"));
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
    label.append(check, t("clean.quarantineChoice"));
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

function showScan(data, preserveState = false) {
  datasetScan = data;
  const { issues, splits } = data;
  const total = Object.values(splits).reduce((sum, row) => sum + row.images, 0);
  const auto = issues.filter(item => item.errors.length).length;
  message("checkStatus", t("clean.scanDone"));
  renderDataset(data, el("datasetResults"));
  const stats = [
    [total, t("clean.statScanned")],
    [auto, t("clean.statAuto")],
    [issues.length - auto, t("clean.statReview")],
  ];
  el("cleanSummary").replaceChildren(...stats.map(([value, label]) => {
    const stat = element("div");
    stat.append(element("strong", formatInt(value)), label);
    return stat;
  }));
  el("cleanPanel").hidden = false;
  el("reviewPanel").hidden = !issues.length;
  const filter = el("issueFilter");
  const prevFilter = preserveState ? filter.value : "";
  const prevPage = preserveState ? (issuePage || 0) : 0;
  filter.replaceChildren();
  for (const key of ISSUE_KEYS) {
    const count = issues.filter(row => matchesIssue(row, key)).length;
    if (count) filter.add(new Option(`${t("clean.issue." + key)} (${count})`, key));
  }
  if (!preserveState) selectedIssues.clear();
  updateSelection();
  if (issues.length) {
    if (preserveState && [...filter.options].some(o => o.value === prevFilter)) {
      filter.value = prevFilter;
      issuePage = prevPage;
      renderIssues();
    } else {
      filter.onchange();
    }
  }
}

el("checkData").onclick = async () => {
  el("checkData").disabled = true;
  el("cleanPanel").hidden = true;
  el("cleanResults").hidden = true;
  el("datasetResults").replaceChildren();
  message("cleanStatus", "");
  message("checkStatus", t("clean.scanning"));
  try {
    const response = await api("/api/training/check", post({}));
    showScan(await response.json());
  } catch (e) {
    message("checkStatus", e.message);
  } finally {
    el("checkData").disabled = false;
  }
};

function renderCleanResult() {
  if (!cleanResult) return;
  const { classes, data, report, after, quarantined, removed_rows } = cleanResult;
  el("cleanResults").hidden = false;
  renderDataset({ ...after, classes }, el("afterTable"));
  message("cleanPath", t("clean.cleanPath", { data, report }));
  const isReady = !after.error_count;
  message("cleanStatus", t(isReady ? "clean.exportedReady" : "clean.exportedNotReady", {
    quarantined,
    removed: removed_rows,
  }));
}

el("cleanData").onclick = async () => {
  el("cleanData").disabled = el("checkData").disabled = true;
  el("reviewPanel").inert = true;
  message("cleanStatus", t("clean.exporting"));
  try {
    cleanResult = await dataRequest("clean", { selected: [...selectedIssues] });
    renderCleanResult();
    const { data, after } = cleanResult;
    const isReady = !after.error_count;
    const select = el("trainData");
    const name = data.split("/").at(-2);
    const opt = new Option(
      isReady ? t("clean.cleanOption", { name }) : t("clean.cleanOptionIncomplete", { name }),
      isReady ? data : "",
    );
    opt.dataset.cleanName = name;
    opt.dataset.cleanReady = isReady ? "1" : "0";
    select.add(opt);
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
  const file = new Blob([JSON.stringify(data, null, 2)], { type: "application/json" });
  const link = element("a");
  link.href = URL.createObjectURL(file);
  link.download = name;
  link.click();
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
}
el("downloadScan").onclick = () => {
  const splits = {};
  for (const [key, { sample, ...counts }] of Object.entries(datasetScan.splits)) splits[key] = counts;
  downloadJSON({ ...datasetScan, splits }, t("clean.scanFile"));
};
el("downloadClean").onclick = () => downloadJSON(cleanResult, t("clean.cleanFile"));

window.onLangChangeCleaning = () => {
  if (datasetScan) showScan(datasetScan, true);
  if (cleanResult) renderCleanResult();
};
