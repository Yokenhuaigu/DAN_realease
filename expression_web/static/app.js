const $ = (id) => document.getElementById(id);
const predictApi = document.body.dataset.predictApi;
const input = $("photo");
const uploadPanel = $("upload-panel");
const dropArea = $("drop-area");
const photoActions = $("photo-actions");
const previewArea = $("preview-area");
const frame = $("photo-frame");
const image = $("preview-image");
const photoMeta = $("photo-meta");
const fileName = $("file-name");
const imageSize = $("image-size");
const faceBoxes = $("face-boxes");
const faceSelector = $("face-selector");
const status = $("status");
const resultPanel = $("result-panel");
const emptyResult = $("result-empty");
const emptyMessage = $("empty-message");
const activeFaceLabel = $("active-face");
const results = $("results");
const topExpression = $("top-expression");
const topProbability = $("top-probability");
const scoreList = $("score-list");

const MAX_BYTES = 12 * 1024 * 1024;
const FILE_TYPES = new Set(["image/jpeg", "image/png", "image/webp"]);
const percent = new Intl.NumberFormat("zh-CN", {style: "percent", maximumFractionDigits: 2});
const placeholders = {
  idle: "选择照片后，这里会显示识别结果。",
  pending: "正在定位人脸并识别表情。",
  error: "识别失败，请重新选择照片。",
  "no-face": "照片中未检测到人脸。",
};

let activeRequest;
let localPreview;
let faces = [];
let dragDepth = 0;

function textElement(tag, text, className) {
  const element = document.createElement(tag);
  if (text != null) element.textContent = text;
  if (className) element.className = className;
  return element;
}

function formatProbability(value) {
  if (value > 0 && value < 0.000001) return `${(value * 100).toExponential(1)}%`;
  if (value > 0 && value < 0.0001) return `${(value * 100).toPrecision(2)}%`;
  return percent.format(value);
}

function setState(state, message = "") {
  resultPanel.dataset.state = state;
  resultPanel.setAttribute("aria-busy", String(state === "pending"));
  status.dataset.state = state;
  status.textContent = message;
  status.hidden = !message;
  emptyResult.hidden = state === "ready";
  emptyMessage.textContent = placeholders[state] ?? "";
  activeFaceLabel.hidden = state !== "ready";
  results.hidden = state !== "ready";
}

function releasePreview() {
  if (!localPreview) return;
  URL.revokeObjectURL(localPreview);
  localPreview = undefined;
}

function reset() {
  activeRequest?.abort();
  activeRequest = undefined;
  releasePreview();
  input.value = "";
  faces = [];
  faceBoxes.replaceChildren();
  faceSelector.replaceChildren();
  faceSelector.hidden = true;
  activeFaceLabel.textContent = "";
  topExpression.textContent = "";
  topProbability.textContent = "";
  topProbability.removeAttribute("title");
  scoreList.replaceChildren();
  fileName.textContent = "";
  fileName.removeAttribute("title");
  imageSize.textContent = "";
  image.removeAttribute("src");
  previewArea.hidden = true;
  photoMeta.hidden = true;
  photoActions.hidden = true;
  dropArea.hidden = false;
  setState("idle");
}

function showPreview(width, height) {
  frame.style.setProperty("--photo-ratio", String(width / height));
  imageSize.textContent = `${width} × ${height}`;
  previewArea.hidden = false;
  photoMeta.hidden = false;
  dropArea.hidden = true;
}

image.addEventListener("load", () => {
  if (localPreview && image.getAttribute("src") === localPreview) {
    showPreview(image.naturalWidth, image.naturalHeight);
  }
});

function selectFace(index) {
  const scores = [...faces[index].scores].sort((left, right) => right.probability - left.probability);
  const best = scores[0];
  topExpression.textContent = best.name;
  topProbability.textContent = formatProbability(best.probability);
  topProbability.title = `${best.probability * 100}%`;
  activeFaceLabel.textContent = `人脸 ${index + 1}`;

  const rows = scores.map(({label, name, probability}) => {
    const row = document.createElement("li");
    row.dataset.label = label;
    const track = textElement("span", null, "score-track");
    track.setAttribute("aria-hidden", "true");
    const fill = textElement("i", null, "score-fill");
    fill.style.width = `${probability * 100}%`;
    track.append(fill);
    const value = textElement("span", formatProbability(probability), "score-value");
    value.title = `${probability * 100}%`;
    row.append(textElement("span", name), track, value);
    return row;
  });
  scoreList.replaceChildren(...rows);
  for (const controls of [faceBoxes, faceSelector]) {
    for (const control of controls.children) {
      control.setAttribute("aria-pressed", String(Number(control.dataset.faceIndex) === index));
    }
  }
}

function faceButton(index, label, className) {
  const control = textElement("button", null, className);
  control.type = "button";
  control.dataset.faceIndex = String(index);
  control.setAttribute("aria-label", label);
  control.addEventListener("click", () => selectFace(index));
  return control;
}

function renderFaces(width, height) {
  const largest = faces.reduce((maxIndex, {box}, index) => {
    const previous = faces[maxIndex].box;
    return box.width * box.height > previous.width * previous.height ? index : maxIndex;
  }, 0);

  faces.forEach(({box}, index) => {
    const label = `人脸 ${index + 1}`;
    const marker = faceButton(index, `照片中的${label}`, "face-box");
    marker.style.left = `${100 * box.x / width}%`;
    marker.style.top = `${100 * box.y / height}%`;
    marker.style.width = `${100 * box.width / width}%`;
    marker.style.height = `${100 * box.height / height}%`;
    marker.append(textElement("span", String(index + 1)));
    faceBoxes.append(marker);

    if (faces.length < 2) return;
    const item = faceButton(index, `查看${label}的表情`, "button");
    item.textContent = label;
    faceSelector.append(item);
  });
  faceSelector.hidden = faces.length < 2;
  selectFace(largest);
}

function renderPrediction(payload) {
  const {image: photo, faces: predictedFaces, detected_count: detected} = payload ?? {};
  if (!photo || !(photo.width > 0 && photo.height > 0) ||
      !/^data:image\/(jpeg|png|webp);base64,/.test(photo.src) || !Array.isArray(predictedFaces)) {
    throw new Error("识别服务返回的数据不完整，请重试。");
  }
  releasePreview();
  image.src = photo.src;
  showPreview(photo.width, photo.height);
  faces = predictedFaces;
  if (!faces.length) {
    setState("no-face", "未检测到人脸，请试试脸部清晰、光线充足的照片。");
    return;
  }
  renderFaces(photo.width, photo.height);
  const total = Number.isInteger(detected) && detected > faces.length ? detected : faces.length;
  setState("ready", total === faces.length ? `识别到 ${total} 张人脸。` : `识别到 ${total} 张人脸，已分析其中 ${faces.length} 张。`);
}

async function predict(file) {
  reset();
  if (!(FILE_TYPES.has(file.type) || (!file.type && /\.(jpe?g|png|webp)$/i.test(file.name)))) {
    setState("error", "请选择 JPEG、PNG 或 WebP 格式的照片。");
    return;
  }
  if (file.size > MAX_BYTES) {
    setState("error", "照片大小超过 12 MB，请更换较小的照片。");
    return;
  }
  if (file.size === 0) {
    setState("error", "照片文件为空，请重新选择。");
    return;
  }

  const request = new AbortController();
  activeRequest = request;
  photoActions.hidden = false;
  fileName.textContent = file.name;
  fileName.title = file.name;
  setState("pending", "正在分析照片…");
  localPreview = URL.createObjectURL(file);
  image.src = localPreview;

  const form = new FormData();
  form.append("photo", file);
  try {
    const response = await fetch(predictApi, {method: "POST", body: form, signal: request.signal});
    const payload = await response.json().catch(() => null);
    if (activeRequest !== request) return;
    if (!response.ok) throw new Error(payload?.error || "无法识别这张照片，请重试。");
    renderPrediction(payload);
  } catch (error) {
    if (activeRequest !== request) return;
    const message = error instanceof TypeError ? "暂时无法连接识别服务，请重新选择照片。" : error.message;
    setState("error", message);
  } finally {
    if (activeRequest === request) activeRequest = undefined;
  }
}

const chooseFile = () => input.click();
$("upload-button").addEventListener("click", chooseFile);
$("replace-photo").addEventListener("click", chooseFile);
$("clear-photo").addEventListener("click", () => {
  reset();
  $("upload-button").focus();
});
input.addEventListener("change", () => {
  const file = input.files[0];
  if (file) predict(file);
});

const hasFiles = (event) => Array.from(event.dataTransfer?.types ?? []).includes("Files");
const stopDrag = () => {
  dragDepth = 0;
  uploadPanel.classList.remove("is-dragging");
};
uploadPanel.addEventListener("dragenter", (event) => {
  if (!hasFiles(event)) return;
  event.preventDefault();
  dragDepth += 1;
  uploadPanel.classList.add("is-dragging");
});
uploadPanel.addEventListener("dragover", (event) => {
  if (!hasFiles(event)) return;
  event.preventDefault();
  event.dataTransfer.dropEffect = "copy";
});
uploadPanel.addEventListener("dragleave", () => {
  dragDepth -= 1;
  if (dragDepth <= 0) stopDrag();
});
uploadPanel.addEventListener("drop", (event) => {
  if (!hasFiles(event)) return;
  event.preventDefault();
  stopDrag();
  const {files} = event.dataTransfer;
  if (files.length === 1) {
    predict(files[0]);
  } else if (files.length > 1) {
    reset();
    setState("error", "一次只能上传一张照片。");
  }
});
for (const eventName of ["dragover", "drop"]) {
  window.addEventListener(eventName, (event) => {
    if (hasFiles(event)) event.preventDefault();
  });
}
