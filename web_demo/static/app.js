import { danClassifierFlow, drawHeatmap, gapFlow, setupDetail } from "./explainer-detail.js";
import { renderAttention, renderFusion } from "./dan-view.js";

const $ = (id) => document.getElementById(id);
const isDan = document.body.dataset.model === "dan";
const exploreApi = document.body.dataset.exploreApi;
const emotions = {surprise:"惊讶", fear:"恐惧", disgust:"厌恶", happiness:"高兴", sadness:"悲伤", anger:"愤怒", neutral:"中性"};
const labels = Object.values(emotions);
const stageDescriptions = {
  overview: isDan
    ? "沿 ResNet18 主干、并行注意力头和融合层，追踪固定照片如何变成七类概率。"
    : "点击任意特征图展开它的计算。四个残差阶段可继续展开到具体算子。",
  stem: "从 RGB 输入开始，沿归一化、卷积、BN、ReLU 和最大池化追踪特征。",
  layer1: "64 通道，空间尺寸 56 × 56。捷径保留输入。",
  layer2: "首块把通道增至 128，空间尺寸降至 28 × 28。",
  layer3: "首块把通道增至 256，空间尺寸降至 14 × 14。",
  layer4: "首块把通道增至 512，空间尺寸降至 7 × 7。",
  attention: "每个头先对特征图的空间位置加权，再对池化后的 512 个通道加权。",
  fusion: "对同一个特征先在注意力头之间做 LogSoftmax，再把各头的处理结果求和。",
  head: isDan
    ? "Linear 将 512 个融合特征变成七类分数；分数经 BatchNorm 后作为 Softmax 的输入。"
    : "GAP 把每张 7×7 特征图的 49 个值平均成一个数。Linear 用这 512 个均值算出七个类别分数，再由 Softmax 转成概率。",
};
const danStageNotes = {
  attention: "虚线将原始特征送到对应的乘法节点。",
  fusion: "各列使用相同的特征索引，点击数值可查看对应计算。",
  head: "点击融合特征、求和节点、BN 或概率条查看实际计算。",
};
const atlasNote = () => (isDan && danStageNotes[stage])
  || "点击特征图展开算子。实线连接代表通道，虚线跨越折叠阶段。";
const percent = new Intl.NumberFormat("zh-CN", {style:"percent", maximumFractionDigits:2});
const scaleNumber = new Intl.NumberFormat("zh-CN", {maximumFractionDigits: 2});
const overviewStages = ["layer1", "layer2", "layer3", "layer4"];
let graph;
let stage = "overview";
let block = 0;
let attentionHead = 0;
let selection;
let hover;
let returnFocus;
let headRequest;
let headView;
const headAtlas = make("div", "rd-detail rd-head-overview");
const headStatus = make("p", "rd-status");
const danAtlas = isDan ? make("div", "dan-atlas") : null;
headAtlas.hidden = true;
headStatus.hidden = true;
headStatus.setAttribute("role", "status");
headAtlas.append(headStatus);
$("atlas-scroll").append(headAtlas);
if (danAtlas) {
  danAtlas.hidden = true;
  $("atlas-scroll").append(danAtlas);
}

const detail = setupDetail($("operator"), fetchDetail, {
  onClose: clearSelection,
  classLabels: labels,
  loadGapContext,
  onLinearOpen(channel) {
    openNode(graph.nodes.find(({id}) => id === "fc"), channel);
  },
  onChannelChange(node, channel) {
    selection = {id: node.id, channel};
    emphasize();
  },
});

async function json(response) {
  const data = await response.json().catch(() => null);
  if (!response.ok || !data) throw new Error(data?.error || "本地服务未能完成计算。");
  return data;
}

async function fetchDetail(node, params, signal) {
  if (!graph) throw new Error("请先分析一张照片。");
  const query = Object.fromEntries(Object.entries(params).filter(([, value]) => value != null));
  return json(await fetch(`${exploreApi}/${encodeURIComponent(node)}?${new URLSearchParams(query)}`, {signal}));
}

function topClass() {
  return graph.scores.reduce((best, row, index) =>
    row.value > graph.scores[best].value ? index : best, 0);
}

async function loadGapContext(node, signal) {
  if (isDan) return null;
  const input = graph.nodes.find(({id}) => id === node.parents[0]);
  const selected = topClass();
  const linear = await fetchDetail("fc", {channel:selected, maps:0}, signal);
  return {tiles: input.tiles, linear, label:labels[selected]};
}

async function renderHeadAtlas() {
  if (headView) return;
  headRequest?.abort();
  const request = headRequest = new AbortController();
  const nodes = new Map(graph.nodes.map((node) => [node.id, node]));
  const features = nodes.get(isDan ? "fusion" : "gap");
  const logits = nodes.get("class_bn");
  headStatus.textContent = "正在读取七类表情的计算结果…";
  headStatus.hidden = false;
  try {
    const [sample, classes] = await Promise.all([
      fetchDetail(features.id, {channel:isDan ? Math.floor(features.shape[0] / 2) : 0}, request.signal),
      Promise.all(graph.scores.map(async ({label, value}, channel) => ({
        label: emotions[label],
        probability: value,
        probabilityText: scoreText(value),
        linear: await fetchDetail("fc", {channel, maps:0}, request.signal),
        logit: logits?.tiles.find((tile) => tile.channel === channel)?.value,
      }))),
    ]);
    if (request.signal.aborted) return;
    const activeClass = topClass();
    const view = isDan
      ? danClassifierFlow(sample, {classes, activeClass, heads:graph.fusion.heads}, {
        openHead(index, channel) {
          openNode(nodes.get(graph.fusion.heads[index].log_id), channel);
        },
        openFusion: (channel) => openNode(features, channel),
        openLinear: (index) => openNode(nodes.get("fc"), index),
        openClassBN: (index) => openNode(nodes.get("class_bn"), index),
        openSoftmax: (index) => openNode(nodes.get("softmax"), index),
      })
      : renderGapAtlas(sample, classes, activeClass, features, nodes);
    headView = view;
    headAtlas.append(view.container);
    headStatus.hidden = true;
  } catch (error) {
    if (request.signal.aborted) return;
    headStatus.textContent = error.message;
    const retry = make("button", "rd-button", "重试");
    retry.type = "button";
    retry.addEventListener("click", renderHeadAtlas);
    headStatus.append(" ", retry);
  }
}

function renderGapAtlas(sample, classes, activeClass, gap, nodes) {
  const input = nodes.get(gap.parents[0]);
  const context = {tiles:input.tiles, classes, activeClass};
  const openGap = (index = 0) => openNode(gap, index);
  const openLinear = (index) => openNode(nodes.get("fc"), index);

  const view = gapFlow(sample, context, openGap, () => openGap(), openLinear, {
    openInput(index, event) {
      const canvas = event.currentTarget.querySelector("canvas");
      const point = event.detail && canvas ? atlasPoint(event, canvas, input) : undefined;
      openNode(input, index, true, point);
    },
    openHeading(id) {
      if (id === "input") openNode(input, 0);
      else openGap();
    },
    openSoftmax(index) {
      openNode(nodes.get("softmax"), index);
    },
  });
  view.update(sample);
  return view;
}

function status(message, error = false) {
  $("status").hidden = !message;
  $("status").textContent = message;
  $("status").dataset.error = String(error);
  $("status").classList.toggle("with-results", Boolean(graph) && error);
}

function make(tag, className, content) {
  const element = document.createElement(tag);
  if (className) element.className = className;
  if (content !== undefined) element.textContent = content;
  return element;
}

function showScores(scores) {
  $("scores").replaceChildren(...[...scores].sort((a,b) => b.value - a.value).map(({label,value}) => {
    const row = make("li");
    const track = make("span", "score-track");
    const bar = make("i");
    bar.style.width = `${Math.max(0, Math.min(100, 100 * value))}%`;
    track.append(bar);
    const score = make("span", null, scoreText(value));
    score.title = (value * 100).toPrecision(8) + "%";
    row.append(make("span", null, emotions[label] || label), track, score);
    return row;
  }));
}

function scoreText(value) {
  if (value > 0 && value < .00001) return (value * 100).toExponential(1) + "%";
  return value > 0 && value < .0001 ? (value * 100).toPrecision(2) + "%" : percent.format(value);
}

function markPhotoCrop(metadata) {
  if (!metadata) return;
  const {crop:[left, top, right, bottom], width, height} = metadata;
  const outline = $("source-crop");
  outline.style.left = `${left * 100 / width}%`;
  outline.style.top = `${top * 100 / height}%`;
  outline.style.width = `${(right - left) * 100 / width}%`;
  outline.style.height = `${(bottom - top) * 100 / height}%`;
  $("crop-description").textContent = `裁剪框为 ${right - left} × ${bottom - top}，缩放至 224 × 224。`;
  $("photo-source").hidden = false;
}

function selectedNodes() {
  if (!graph) return [];
  if (stage === "overview") {
    const nodes = new Map(graph.nodes.map((node) => [node.id, node]));
    let previous = "maxpool";
    const folded = overviewStages.map((key, index) => {
      const node = nodes.get(`${key}.1.relu2`);
      const summary = {...node, name:`Layer ${index + 1}`, parents:[previous], folded:true};
      previous = node.id;
      return summary;
    });
    if (isDan) {
      const fused = nodes.get("fusion");
      const heads = {
        id:"attention-heads", name:"注意力头", stage:"attention", kind:"head_summary",
        parents:[previous], shape:[graph.head_count, fused.shape[0]], folded:true,
        foldLabel:"并行", headSummary:true, tiles:graph.fusion.heads.map(({values}, index) => ({
          channel:index, label:`头 ${index + 1}`, value:values[0],
        })),
      };
      folded.push(heads, {...fused, parents:[heads.id], folded:true, foldLabel:"跨头处理与求和"});
    }
    return [...graph.nodes.filter(({stage}) => stage === "stem"), ...folded,
      ...graph.nodes.filter(({stage}) => stage === "head")];
  }
  let nodes = graph.nodes.filter((node) => node.stage === stage);
  if (stage.startsWith("layer")) nodes = nodes.filter(({id}) => id.startsWith(`${stage}.${block}.`));
  const ids = new Set(nodes.map(({id}) => id));
  const parents = new Set(nodes.flatMap(({parents}) => parents).filter((id) => !ids.has(id)));
  const inputNodes = graph.nodes.filter(({id}) => parents.has(id));
  return [...inputNodes, ...nodes];
}

function clearSelection() {
  selection = undefined;
  hover = undefined;
  $("atlas-scroll").hidden = !graph;
  syncScanEntry();
  $("atlas-title").textContent = "网络与特征图";
  $("atlas-note").textContent = atlasNote();
  $("columns").querySelectorAll(".is-selected").forEach((element) => {
    element.classList.remove("is-selected");
    element.setAttribute("aria-pressed","false");
  });
  renderEdges();
  if (returnFocus?.isConnected) returnFocus.focus({preventScroll:true});
  returnFocus = undefined;
}

function emphasize() {
  $("columns").querySelectorAll("[data-node-id]").forEach((element) => {
    const active = selection?.id === element.dataset.nodeId &&
      (element.dataset.channel === "" || selection.channel === Number(element.dataset.channel));
    element.classList.toggle("is-selected", active);
    element.setAttribute("aria-pressed",String(active));
  });
  renderEdges();
}

function openNode(node, channel = 0, scroll = true, point, options) {
  const chosen = {id: node.id, channel, point};
  returnFocus = document.activeElement;
  hover = undefined;
  selection = chosen;
  $("atlas-scroll").hidden = true;
  $("conv-scan-entry").hidden = true;
  $("atlas-title").textContent = "算子与通道";
  $("atlas-note").textContent = `${node.id} · 点击图中的位置查看计算，索引从 0 开始。`;
  emphasize();
  detail.show(node, channel, point, options).then(() => {
    if (scroll && selection === chosen && !$("operator").hidden) {
      const reduced = matchMedia("(prefers-reduced-motion: reduce)").matches;
      const bounds = $("operator").getBoundingClientRect();
      if (bounds.top > innerHeight - 200 || bounds.top < 0) {
        $("operator").scrollIntoView({block:"start", behavior:reduced ? "instant" : "smooth"});
      }
    }
  });
}

function openById(id, channel, point) {
  const node = graph.nodes.find((candidate) => candidate.id === id);
  if (node) openNode(node, channel, true, point);
}

function syncScanEntry() {
  $("conv-scan-entry").hidden = !graph || (stage !== "overview" && stage !== "stem") || !$("operator").hidden;
}

function renderColumn(node) {
  const column = make("article", "node");
  column.dataset.kind = node.kind;
  column.dataset.column = node.id;
  const head = make("button","node-head");
  head.type = "button";
  head.dataset.nodeId = node.id;
  head.dataset.channel = "";
  head.title = `${node.id} · ${node.shape.join(" × ")}`;
  if (node.kind === "gap") {
    head.append(make("b", null, `GAP · ${node.shape[0]}`), make("small", null, "全局平均池化"));
  } else {
    head.append(make("b",null,node.name), make("small",null,node.shape.join("×")));
  }
  if (node.folded) head.append(make("span", "fold-label", node.foldLabel || "第 2 块输出"));
  head.addEventListener("click", () => node.folded ? navigate(node.stage) : openNode(node, node.tiles[0]?.channel ?? 0));
  column.append(head);

  const vector = node.shape.length === 1 || node.headSummary;
  const tiles = make("div", vector ? "vector-tiles" : "tiles");
  const entries = (vector && node.shape[0] === 7)
    ? labels.map((label,channel) => ({...node.tiles.find((tile) => tile.channel === channel), label, channel}))
    : node.tiles;
  for (const entry of entries) {
    const index = entry.channel;
    const title = entry.label || (node.kind === "input" ? ["R","G","B"][index] : `C${index}`);
    const tile = make("button","tile");
    tile.type = "button";
    tile.dataset.nodeId = node.id;
    tile.dataset.channel = index;
    tile.setAttribute("aria-label", `${node.name} ${title}`);
    if (!vector) {
      const image = make("canvas");
      image.setAttribute("aria-hidden","true");
      drawHeatmap(image, node.kind === "input" ? {...entry, palette:"gray"} : entry);
      image.addEventListener("pointermove", (event) => {
        const {y, x} = atlasPoint(event, image, node);
        tile.title = `${title} · 行 ${y} / 列 ${x} · 点击展开`;
      });
      tile.append(image, make("span",null,title));
    } else {
      tile.append(make("b",null,title));
      const score = node.kind === "softmax" ? graph.scores[index]?.value : undefined;
      tile.append(make("span",null,score === undefined ? scaleNumber.format(entry.value ?? 0) : scoreText(score)));
      if (node.headSummary) tile.title = `${title} · 注意力头输出 C0 = ${entry.value}`;
      if (score !== undefined) {
        const bar = make("i", "class-bar");
        bar.style.width = `${score * 100}%`;
        tile.append(bar);
      }
    }
    tile.addEventListener("click", (event) => {
      if (node.headSummary) {
        navigate("attention", 0, index);
        return;
      }
      const image = tile.querySelector("canvas");
      const point = image && event.target === image && event.detail !== 0 ? atlasPoint(event, image, node) : undefined;
      const operation = node.folded ? graph.nodes.find(({id}) => id === node.id) : node;
      openNode(operation, index, true, point);
    });
    tile.addEventListener("pointerenter", () => { hover = {id:node.id, channel:index}; renderEdges(); });
    tile.addEventListener("pointerleave", () => { hover = undefined; renderEdges(); });
    tile.addEventListener("focus", () => { hover = {id:node.id, channel:index}; renderEdges(); });
    tile.addEventListener("blur", () => { hover = undefined; renderEdges(); });
    tiles.append(tile);
  }
  column.append(tiles);
  if (!vector) {
    const legend = make("div", "node-legend");
    const scale = node.tiles[0].scale ?? node.range;
    const [low, high] = scale;
    legend.dataset.scale = node.kind === "input" ? "gray" : low < 0 ? "signed" : "positive";
    legend.title = `预览色标 ${scaleNumber.format(low)} 至 ${scaleNumber.format(high)}，供当前列的预览通道共用。`;
    const axis = make("div", "node-legend-axis");
    axis.append(make("span", null, scaleNumber.format(low)));
    if (low < 0) axis.append(make("span", null, "0"));
    axis.append(make("span", null, scaleNumber.format(high)));
    legend.append(make("i"), axis);
    column.append(legend);
  }
  if (node.headSummary) {
    column.append(make("span", "board-note", `C0 示例 · 共 ${node.shape[1]} 维`));
  } else if (node.shape[0] > entries.length) {
    column.append(make("span", "board-note", `展示 ${entries.length} / ${node.shape[0]}`));
  }
  return column;
}

function atlasPoint(event, image, node) {
  const rect = image.getBoundingClientRect();
  const indexAt = (value, size, count) => Math.max(0, Math.min(count - 1, Math.floor(value * count / size)));
  return {y:indexAt(event.clientY - rect.top, rect.height, node.shape[1]),
    x:indexAt(event.clientX - rect.left, rect.width, node.shape[2])};
}

function renderEdges() {
  const graphElement = $("graph");
  if ($("atlas-scroll").hidden || graphElement.hidden) return;
  const canvas = $("edges");
  const width = graphElement.clientWidth;
  const height = graphElement.clientHeight;
  if (!width || !height) return;
  const ratio = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(width * ratio);
  canvas.height = Math.round(height * ratio);
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  const ctx = canvas.getContext("2d");
  ctx.scale(ratio, ratio);
  const ground = graphElement.getBoundingClientRect();
  const columns = new Map(Array.from($("columns").children, (item) => [item.dataset.column, {
    head:item.firstElementChild.getBoundingClientRect(),
    channels:Array.from(item.querySelectorAll(".tile"), (tile) => ({
      channel:Number(tile.dataset.channel), area:(tile.querySelector("canvas") ?? tile).getBoundingClientRect(),
    })),
  }]));
  const visibleNodes = selectedNodes();
  const paths = [];
  for (const node of visibleNodes) {
    const target = columns.get(node.id);
    for (const id of node.parents) {
      const source = columns.get(id);
      if (!source || !target) continue;
      if (node.folded) {
        paths.push({from:source.head, to:target.head, folded:true});
        continue;
      }
      const mixing = ["conv", "fc", "softmax"].includes(node.kind);
      for (const a of source.channels) {
        for (const b of target.channels) {
          if (!mixing && a.channel !== b.channel) continue;
          const active = (hover?.id === id && hover.channel === a.channel) ||
            (hover?.id === node.id && hover.channel === b.channel);
          const shortcut = node.kind === "add" && id === node.parents[1];
          const identity = shortcut && !id.includes(".downsample.");
          const projection = node.id.endsWith(".downsample.0");
          paths.push({from:a.area, to:b.area, active, shortcut, identity, projection,
            branchTop:(shortcut ? source : target).head.top - ground.top, channel:a.channel});
        }
      }
    }
  }
  // Draw highlighted dependencies last so they remain legible over dense fan-in.
  for (const path of [...paths.filter((path) => !path.active), ...paths.filter((path) => path.active)]) {
    const {from, to, active, folded, shortcut, identity, projection, channel} = path;
    const x1 = from.right - ground.left;
    const x2 = to.left - ground.left;
    const y1 = (from.top + from.bottom) / 2 - ground.top;
    const y2 = (to.top + to.bottom) / 2 - ground.top;
    const middle = (x1 + x2) / 2;
    ctx.strokeStyle = active ? "#326d82" : shortcut || projection ? "#54828275" : folded ? "#8d9ca3" : hover ? "#dce2e580" : "#c5cdd1a8";
    ctx.lineWidth = active ? 1.4 : 0.8;
    ctx.setLineDash(folded ? [4, 4] : []);
    ctx.beginPath();
    const returning = shortcut && !identity;
    const topX = returning ? x2 : x1;
    const topY = returning ? y2 : y1;
    ctx.moveTo(topX, topY);
    if (projection || returning) {
      const bottomX = returning ? x1 : x2;
      const bottomY = returning ? y1 : y2;
      const span = bottomX - topX;
      const descent = Math.sign(span) * Math.min(84, Math.abs(span) * 0.2);
      const bendX = topX + descent;
      const bendY = path.branchTop + (bottomY - path.branchTop) * 0.2;
      const tangentX = descent * 0.4;
      const tangentY = Math.min(bendY - topY, bottomY - bendY) * 0.45;
      // Clear the main row before sweeping into the projection, with a shared tangent at the bend.
      ctx.bezierCurveTo(topX + tangentX, topY, bendX - tangentX, bendY - tangentY, bendX, bendY);
      ctx.bezierCurveTo(bendX + tangentX, bendY + tangentY, bottomX - span * 0.38, bottomY, bottomX, bottomY);
    } else if (identity) {
      const rail = height - 49 + channel % 8 * 3;
      const bend = Math.min(72, (x2 - x1) * 0.14);
      const handle = bend * 0.55;
      const fromRail = x1 + bend;
      const toRail = x2 - bend;
      // Match the horizontal tangent where each curve meets the rail.
      ctx.bezierCurveTo(x1 + handle, y1, fromRail - handle, rail, fromRail, rail);
      ctx.lineTo(toRail, rail);
      ctx.bezierCurveTo(toRail + handle, rail, x2 - handle, y2, x2, y2);
    } else {
      ctx.bezierCurveTo(middle, y1, middle, y2, x2, y2);
    }
    ctx.stroke();
  }
}
new ResizeObserver(renderEdges).observe($("graph"));

function renderGraph() {
  for (const button of $("stage-nav").querySelectorAll("button")) button.setAttribute("aria-pressed", String(button.dataset.stage === stage));
  for (const button of $("blocks").querySelectorAll("button")) button.setAttribute("aria-pressed", String(Number(button.dataset.block) === block));
  $("block-controls").hidden = !graph || !stage.startsWith("layer");
  if (isDan) {
    $("attention-controls").hidden = !graph || stage !== "attention";
    for (const button of $("attention-heads").querySelectorAll("button")) {
      button.setAttribute("aria-pressed", String(Number(button.dataset.head) === attentionHead));
    }
  }
  syncScanEntry();
  $("shortcut-note").textContent = stage !== "layer1" && block === 0 ? "上方主路 · 下方 1 × 1 投影捷径" : "上方主路 · 下方恒等捷径";
  $("stage-description").textContent = stageDescriptions[stage];
  const custom = isDan && (stage === "attention" || stage === "fusion");
  const nodes = custom ? [] : selectedNodes();
  $("atlas-scroll").hidden = !graph || !$("operator").hidden || (!custom && !nodes.length);
  if ($("operator").hidden) $("atlas-note").textContent = atlasNote();
  const showHead = Boolean(graph) && stage === "head";
  $("graph").hidden = showHead || custom;
  headAtlas.hidden = !showHead;
  if (danAtlas) danAtlas.hidden = !custom;
  if (showHead) {
    renderHeadAtlas();
    return;
  }
  headRequest?.abort();
  if (custom) {
    if (stage === "attention") renderAttention(danAtlas, {nodes:graph.nodes, head:attentionHead, openNode:openById});
    else renderFusion(danAtlas, {fusion:graph.fusion, node:graph.nodes.find(({id}) => id === "fusion"), openNode:openById});
    return;
  }
  $("graph").classList.toggle("whole-network", stage === "overview");
  const residual = stage.startsWith("layer");
  const projected = residual && nodes.some(({id}) => id.startsWith(`${stage}.${block}.downsample.`));
  $("graph").classList.toggle("identity-layout", residual && !projected);
  $("columns").classList.toggle("residual-layout", residual);
  let main = 0;
  let shortcut = 3;
  $("columns").replaceChildren(...nodes.map((node) => {
    const column = renderColumn(node);
    if (residual) {
      const projection = node.id.startsWith(`${stage}.${block}.downsample.`);
      column.style.gridRow = projection ? "2" : "1";
      column.style.gridColumn = String(projection ? ++shortcut : ++main);
      column.classList.toggle("projection-node", projection);
    }
    return column;
  }));
  emphasize();
}

function navigate(nextStage, nextBlock = 0, nextHead = attentionHead) {
  if (stage === nextStage && block === nextBlock && attentionHead === nextHead && $("operator").hidden) return;
  stage = nextStage;
  block = nextBlock;
  attentionHead = nextHead;
  detail.close();
  clearSelection();
  $("atlas-scroll").scrollLeft = 0;
  renderGraph();
}

async function loadFixedSample() {
  $("stage-nav").querySelectorAll("button").forEach((button) => { button.disabled = true; });
  try {
    const result = await json(await fetch(exploreApi));
    graph = result;
    if (isDan) {
      const heads = Array.from({length:graph.head_count}, (_, index) => {
        const control = make("button", null, `头 ${index + 1}`);
        control.type = "button";
        control.dataset.head = String(index);
        return control;
      });
      $("attention-heads").replaceChildren(...heads);
    }
    $("input-preview").src = `data:image/png;base64,${result.preview}`;
    $("input-preview").hidden = false;
    $("photo-placeholder").hidden = true;
    markPhotoCrop(result.source_photo);
    $("checkpoint").textContent = result.checkpoint;
    $("checkpoint").title = result.checkpoint;
    showScores(result.scores);
    status("");
    renderGraph();
  } catch (error) {
    status(error instanceof TypeError ? "连接本地推理服务失败，请刷新页面重试。" : error.message, true);
  } finally {
    $("stage-nav").querySelectorAll("button").forEach((button) => { button.disabled = !graph; });
  }
}

$("stage-nav").addEventListener("click", ({target}) => {
  if (target.dataset.stage) navigate(target.dataset.stage);
});
$("blocks").addEventListener("click", ({target}) => {
  if (target.dataset.block) navigate(stage, Number(target.dataset.block));
});
$("attention-heads")?.addEventListener("click", ({target}) => {
  if (target.dataset.head) navigate("attention", 0, Number(target.dataset.head));
});
$("conv-scan-start").addEventListener("click", () => {
  const conv = graph.nodes.find(({id}) => id === "conv1");
  openNode(conv, 0, true, {y:0, x:0}, {scan:true});
});
loadFixedSample();
