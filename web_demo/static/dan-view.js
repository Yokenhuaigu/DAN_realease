import {drawHeatmap, number} from "./explainer-detail.js";

const SVG_NS = "http://www.w3.org/2000/svg";
const SPATIAL_NODES = [
  ["backbone", "主干输出", 0, 1],
  ["reduce", "1×1 Conv", 1, 1],
  ["reduce_bn", "BatchNorm", 2, 1],
  ["conv3x3", "3×3 Conv", 3, 0],
  ["bn3x3", "BatchNorm", 4, 0],
  ["conv1x3", "1×3 Conv", 3, 1],
  ["bn1x3", "BatchNorm", 4, 1],
  ["conv3x1", "3×1 Conv", 3, 2],
  ["bn3x1", "BatchNorm", 4, 2],
  ["spatial_add", "逐点相加", 5, 1],
  ["spatial_relu", "ReLU", 6, 1],
  ["spatial_weights", "空间权重", 7, 1],
  ["spatial_scale", "空间加权", 8, 1],
];
const CHANNEL_NODES = [
  ["spatial_scale", "空间加权", 0, 0],
  ["gap", "GAP", 1, 0],
  ["channel_fc1", "Linear", 2, 0],
  ["channel_bn", "BatchNorm", 3, 0],
  ["channel_relu", "ReLU", 4, 0],
  ["channel_fc2", "Linear", 5, 0],
  ["channel_weights", "Sigmoid", 6, 0],
  ["output", "逐通道加权", 7, 0],
];

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function button(text, className, select) {
  const control = element("button", className, text);
  control.type = "button";
  control.addEventListener("click", select);
  return control;
}

function sectionHeader(title, description) {
  const header = element("header", "dan-section-header");
  header.append(element("h3", "", title), element("p", "", description));
  return header;
}

function mapPoint(event, canvas, node) {
  if (!event.detail || event.target !== canvas) return undefined;
  const bounds = canvas.getBoundingClientRect();
  const [, height, width] = node.shape;
  const index = (offset, span, size) => Math.max(0, Math.min(size - 1, Math.floor(offset * size / span)));
  return {
    y: index(event.clientY - bounds.top, bounds.height, height),
    x: index(event.clientX - bounds.left, bounds.width, width),
  };
}

function stageCard({node, label, column, row}, openNode) {
  const card = element("div", "dan-stage-card");
  card.dataset.node = node.id;
  card.dataset.kind = node.kind;
  card.style.gridColumn = String(column + 1);
  card.style.gridRow = String(row + 1);
  const title = button("", "dan-stage-title", () => openNode(node.id, 0));
  title.setAttribute("aria-label", `${node.name}，${node.shape.join(" 乘 ")}，查看计算`);
  title.append(element("strong", "", label), element("small", "", node.shape.join(" × ")));
  card.append(title);

  const tile = node.tiles[0];
  if (tile?.pixels) {
    const canvas = element("canvas", "dan-stage-map");
    drawHeatmap(canvas, tile);
    const preview = button("", "dan-stage-preview", (event) =>
      openNode(node.id, tile.channel, mapPoint(event, canvas, node)));
    preview.setAttribute("aria-label", `${node.name}，通道 C${tile.channel} 特征图`);
    preview.append(canvas, element("span", "", `C${tile.channel}`));
    card.append(preview);
  } else if (tile) {
    const preview = button("", "dan-stage-preview dan-stage-scalar", () => openNode(node.id, tile.channel));
    preview.setAttribute("aria-label", `${node.name}，通道 C${tile.channel}，${number(tile.value)}`);
    preview.title = String(tile.value);
    preview.append(element("span", "", `C${tile.channel}`), element("strong", "", number(tile.value)));
    card.append(preview);
  }
  return card;
}

function graphEdges(cards, columns, rows, bypass) {
  const svg = document.createElementNS(SVG_NS, "svg");
  svg.setAttribute("class", "dan-stage-edges");
  svg.setAttribute("viewBox", `0 0 ${columns * 100} ${rows * 100 + 44}`);
  svg.setAttribute("preserveAspectRatio", "none");
  svg.setAttribute("aria-hidden", "true");
  const byNode = new Map(cards.map((card) => [card.node.id, card]));
  for (const {node, column, row} of cards) {
    const toX = column * 100 + 50;
    const toY = row * 100 + 50;
    for (const parent of node.parents) {
      const source = byNode.get(parent);
      if (!source) continue;
      const fromX = source.column * 100 + 50;
      const fromY = source.row * 100 + 50;
      const middle = (fromX + toX) / 2;
      const path = document.createElementNS(SVG_NS, "path");
      path.dataset.parent = parent;
      path.dataset.target = node.id;
      if (parent === bypass.source && node.id === bypass.target) {
        const lane = rows * 100 + 23;
        const bend = 22;
        path.setAttribute("class", "dan-bypass-edge");
        path.setAttribute("d", `M${fromX} ${fromY} V${lane - bend} Q${fromX} ${lane} ${fromX + bend} ${lane}
          H${toX - bend} Q${toX} ${lane} ${toX} ${lane - bend} V${toY}`);
      } else {
        path.setAttribute("d", `M${fromX} ${fromY} C${middle} ${fromY} ${middle} ${toY} ${toX} ${toY}`);
      }
      svg.append(path);
    }
  }
  return svg;
}

function attentionGraph(definition, nodes, idFor, openNode, bypass) {
  const cards = definition.map(([key, label, column, row]) => {
    const node = nodes.get(idFor(key));
    if (!node) throw new Error(`缺少注意力算子 ${idFor(key)}。`);
    return {node, label, column, row};
  });
  const columns = Math.max(...cards.map(({column}) => column)) + 1;
  const rows = Math.max(...cards.map(({row}) => row)) + 1;
  const graph = element("div", "dan-stage-graph");
  graph.style.setProperty("--dan-columns", String(columns));
  graph.style.setProperty("--dan-rows", String(rows));
  const edges = graphEdges(cards, columns, rows, bypass);
  const railLabel = element("span", "dan-bypass-label", bypass.label);
  const highlight = (event) => {
    const id = event.target.closest(".dan-stage-card")?.dataset.node;
    edges.querySelectorAll("path").forEach((path) =>
      path.classList.toggle("is-related", path.dataset.parent === id || path.dataset.target === id));
  };
  graph.addEventListener("pointerover", highlight);
  graph.addEventListener("focusin", highlight);
  graph.addEventListener("pointerleave", () =>
    edges.querySelectorAll(".is-related").forEach((path) => path.classList.remove("is-related")));
  graph.append(edges, railLabel, ...cards.map((card) => stageCard(card, openNode)));
  return graph;
}

export function renderAttention(board, {nodes, head, openNode}) {
  const byId = new Map(nodes.map((node) => [node.id, node]));
  const idFor = (key) => key === "backbone" ? "layer4.1.relu2" : `cat_head${head}.${key}`;
  const layout = element("div", "dan-view dan-attention-view");
  const spatial = element("section", "dan-section");
  spatial.append(
    sectionHeader(`注意力头 ${head + 1} · 空间注意力`, "三条卷积分支先相加并经过 ReLU，再沿 512 个通道求和。同一张 7×7 权重图逐位置乘到所有通道上。"),
    attentionGraph(SPATIAL_NODES, byId, idFor, openNode, {
      source: idFor("backbone"), label: "原主干特征 X", target: idFor("spatial_scale"),
    }),
  );
  const channel = element("section", "dan-section");
  channel.append(
    sectionHeader("通道注意力", "每张 7×7 图取平均，经 512 → 32 → 512 和 Sigmoid 得到通道权重，再与原池化向量逐通道相乘。"),
    attentionGraph(CHANNEL_NODES, byId, idFor, openNode, {
      source: idFor("gap"), label: "池化特征向量", target: idFor("output"),
    }),
  );
  layout.append(spatial, channel);
  board.replaceChildren(layout);
}

function extent(vectors) {
  const values = vectors.flat();
  return [Math.min(0, ...values), Math.max(0, ...values)];
}

function heatStrip(label, values, scale, select, inspect) {
  const strip = element("div", "dan-heat-strip");
  const canvas = element("canvas", "dan-heat-image");
  const active = element("i", "dan-heat-marker");
  active.setAttribute("aria-hidden", "true");
  const [low, high] = scale;
  const pixels = Uint8Array.from(values, (value) => high === low ? 0 : Math.round(255 * (value - low) / (high - low)));
  drawHeatmap(canvas, {width:1, height:values.length, pixels, scale});

  const indexAt = (event) => {
    const bounds = canvas.getBoundingClientRect();
    return Math.max(0, Math.min(values.length - 1,
      Math.floor((event.clientY - bounds.top) / bounds.height * values.length)));
  };
  const pick = button("", "dan-heat-select", (event) => {
    if (event.detail) select(indexAt(event));
    else inspect(Number(pick.dataset.index));
  });
  pick.addEventListener("keydown", (event) => {
    const index = Number(pick.dataset.index);
    const next = {ArrowUp:index - 1, ArrowDown:index + 1, Home:0, End:values.length - 1}[event.key];
    if (next === undefined) return;
    event.preventDefault();
    select(next);
  });
  pick.addEventListener("pointermove", (event) => {
    const index = indexAt(event);
    pick.title = `${label} · C${index} = ${number(values[index])}`;
  });
  pick.append(canvas, active);
  pick.setAttribute("aria-description", "使用方向键选择通道，按 Enter 查看计算。");
  strip.append(element("span", "", label), pick);
  return {strip, indicate(index) {
    const description = `${label}，C${index}，${number(values[index])}`;
    pick.dataset.index = String(index);
    pick.setAttribute("aria-label", description);
    pick.title = description;
    active.style.top = `${(index + .5) * 100 / values.length}%`;
  }};
}

function stripGroup(title, dimensions, rows, scale, select) {
  const group = element("section", "dan-strip-group");
  group.append(element("h4", "", title), element("small", "", dimensions));
  const strips = element("div", "dan-strip-lanes");
  strips.style.setProperty("--dan-strips", String(rows.length));
  const columns = rows.map(({label, values, inspect}) => heatStrip(label, values, scale, select, inspect));
  strips.append(...columns.map(({strip}) => strip));
  const legend = element("div", "dan-strip-legend");
  legend.dataset.scale = scale[1] === 0 ? "negative" : scale[0] === 0 ? "positive" : "signed";
  const ticks = element("div");
  ticks.append(...scale.map((value) => element("span", "", number(value))));
  legend.append(element("i"), ticks);
  group.append(strips, legend);
  return {group, columns};
}

function connection(label) {
  const arrow = element("div", "dan-fusion-arrow");
  arrow.append(element("span", "", label), element("i", "", "→"));
  return arrow;
}

export function renderFusion(board, {fusion, node, openNode}) {
  const {heads, vector: values} = fusion;
  const length = values.length;
  const layout = element("div", "dan-view dan-fusion-view");
  const multiple = heads.length > 1;
  layout.append(sectionHeader("多头融合", multiple
    ? "选定一个特征通道，比较各头在同一索引的原始值、沿头做 LogSoftmax 后的值，以及最终求和。"
    : "选定一个特征通道，查看单头输出送入融合向量的实际数值。"));

  const raw = heads.map(({id, values}, index) => ({
    label:`头 ${index + 1}`, values, inspect:(channel) => openNode(id, channel),
  }));
  const logged = heads.map(({log_id, log_values}, index) => ({
    label:`头 ${index + 1}`, values:log_values, inspect:(channel) => openNode(log_id, channel),
  }));
  const rawGroup = stripGroup("各头输出", `${heads.length} × ${length}`, raw, extent(raw.map((row) => row.values)), select);
  const logGroup = stripGroup(multiple ? "对数归一化" : "保留单头值", `${heads.length} × ${length}`, logged,
    extent(logged.map((row) => row.values)), select);
  const result = stripGroup("融合向量", `${length} × 1`, [{
    label:"通道和", values, inspect:(channel) => openNode(node.id, channel),
  }], extent([values]), select);

  const chart = element("div", "dan-fusion-chart");
  chart.append(rawGroup.group, connection(multiple ? `沿 ${heads.length} 个头 LogSoftmax` : "单头"), logGroup.group,
    connection("沿头求和"), result.group);
  const chartScroll = element("div", "dan-fusion-scroll");
  chartScroll.tabIndex = 0;
  chartScroll.setAttribute("role", "region");
  chartScroll.setAttribute("aria-label", "融合热图，可横向滚动");
  chartScroll.append(chart);

  const reading = element("div", "dan-fusion-reading");
  const field = element("label", "dan-fusion-index", "特征通道 C");
  const input = element("input");
  input.type = "number";
  input.min = "0";
  input.max = String(length - 1);
  input.step = "1";
  input.addEventListener("change", () => select(input.valueAsNumber));
  field.append(input);
  reading.append(field);
  const activeValue = element("div", "dan-fusion-numeric");
  activeValue.setAttribute("aria-live", "polite");
  reading.append(activeValue);
  layout.append(reading, chartScroll);

  const columns = [...rawGroup.columns, ...logGroup.columns, ...result.columns];
  let active = 0;
  function select(index) {
    active = Number.isFinite(index) ? Math.max(0, Math.min(length - 1, Math.round(index))) : active;
    board.dataset.fusionIndex = String(active);
    input.value = String(active);
    columns.forEach(({indicate}) => indicate(active));
    const entries = heads.map((head, index) => {
      const entry = element("div", "dan-fusion-term");
      entry.append(element("strong", "", `头 ${index + 1}`),
        button(number(head.values[active]), "dan-numeric-link", () => openNode(head.id, active)),
        element("span", "dan-term-arrow", "→"),
        button(number(head.log_values[active]), "dan-numeric-link", () => openNode(head.log_id, active)));
      entry.children[1].title = `头 ${index + 1}的原始输出`;
      entry.children[3].title = multiple ? `头 ${index + 1}的 LogSoftmax` : "单头输出";
      return entry;
    });
    const sum = button(`Σ = ${number(values[active])}`, "dan-sum-button", () => openNode(node.id, active));
    sum.setAttribute("aria-label", `查看 C${active} 的融合求和，结果为 ${number(values[active])}`);
    activeValue.replaceChildren(...entries, sum);
  }
  select(Number(board.dataset.fusionIndex || "0"));
  board.replaceChildren(layout);
}
