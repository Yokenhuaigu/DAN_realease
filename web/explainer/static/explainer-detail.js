const PALE = [241, 245, 235];
const CORAL = [182, 67, 52];
const TEAL = [10, 117, 121];
const INK = [12, 49, 64];
const DIGITS = new Intl.NumberFormat("en", {maximumSignificantDigits: 9, useGrouping: false});
const selectableSources = new Set(["conv", "fc", "softmax", "channel_sum"]);
const operandSymbols = {add: "+", spatial_add: "+", multiply: "×", head_sum: "+", logsoftmax: ""};
const names = {
  input: "输入图像", normalize: "通道归一化", conv: "卷积", bn: "批归一化",
  relu: "ReLU", maxpool: "最大池化", add: "残差相加", gap: "全局平均池化",
  fc: "全连接", softmax: "Softmax", spatial_add: "三分支相加", channel_sum: "通道求和",
  multiply: "逐元素相乘", sigmoid: "Sigmoid", logsoftmax: "LogSoftmax", head_sum: "头间求和",
};
const descriptions = {
  input: "固定照片的人脸裁剪缩放到 224 × 224 后，按红、绿、蓝三个像素通道读取。",
  normalize: "对同一通道中的每个像素减去均值，再除以标准差。",
  conv: "卷积核按步幅扫描输入。每一步先对各通道做逐格乘加，再汇总为一个输出像素。",
  bn: "用模型的运行均值和方差标准化，再按当前通道缩放和平移。",
  relu: "按同一坐标逐点处理，保留正数，其余位置变为 0。",
  maxpool: "每个窗口选出最大值，写入输出图上的一个位置。",
  add: "主分支和捷径在同一通道、同一坐标逐元素相加。",
  gap: "每个通道单独取平均。把当前 7×7 特征图的 49 个值全部加起来，再除以 49，就得到这个通道的一个输出值。",
  fc: "输入特征逐项乘以当前输出对应的权重，全部求和后加上偏置。",
  softmax: "比较所有类别的分数，将当前类别转换为概率。",
  spatial_add: "三个卷积分支在同一通道、同一位置逐元素相加，随后由 ReLU 保留正值。",
  channel_sum: "在选定位置将 512 个通道的激活相加，生成一个空间权重。",
  multiply: "用选定位置或通道的注意力权重乘以对应的输入特征。",
  sigmoid: "将每个通道的分数转换为 0 到 1 之间的权重。",
  logsoftmax: "对同一个特征索引，在各个注意力头之间计算对数归一化。",
  head_sum: "在同一个特征索引上，对各注意力头的值求和。",
};
const ops = {
  normalize: "(x − μ) / σ", bn: "γx̂ + β", relu: "max(0, x)",
  maxpool: "max", gap: "mean", fc: "Σ wx + b", softmax: "exp / Σ exp",
  spatial_add: "Σ", channel_sum: "Σ 通道", multiply: "×", sigmoid: "1 / (1 + exp(−x))",
  logsoftmax: "x − log Σ exp", head_sum: "Σ 注意力头",
};
const termLabels = {
  input: "输入值", mean: "均值", "standard deviation": "标准差", "running mean": "运行均值",
  "running variance": "运行方差", gamma: "缩放 γ", beta: "偏移 β", epsilon: "ε", weight: "权重",
  "selected contribution": "当前通道贡献", "other channels": "其余通道贡献",
  "remaining contributions": "其余特征贡献", bias: "偏置", reconstructed: "重建结果",
  maximum: "最大值", "main branch": "主分支", shortcut: "捷径", sum: "总和", "sample count": "元素数",
  "selected logit": "输出类别分数", "source logit": "所选分母类别分数",
  "source exponential": "所选类别的分母项", shift: "最大类别分数", numerator: "输出类别分子", denominator: "所有类别的分母",
  "log denominator": "对数分母", "logsumexp": "对数分母", "channel value": "所选输入通道值",
  "input value": "输入特征值", "attention weight": "注意力权重", "output": "输出值",
};

function clamp(value, minimum, maximum) {
  return Math.min(maximum, Math.max(minimum, value));
}

export function number(value) {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  if (value !== 0 && Math.abs(value) < 0.0001) return value.toExponential(8);
  return DIGITS.format(Object.is(value, -0) ? 0 : value);
}

function mix(from, to, fraction) {
  return from.map((value, index) => value + (to[index] - value) * fraction);
}

function color(value, low, high) {
  if (low < 0) {
    if (value < 0) return mix(PALE, CORAL, clamp(value / low, 0, 1));
    return mix(PALE, TEAL, high > 0 ? clamp(value / high, 0, 1) : 0);
  }
  const fraction = high > low ? clamp((value - low) / (high - low), 0, 1) : 0;
  return fraction <= 0.72 ? mix(PALE, TEAL, fraction / 0.72) : mix(TEAL, INK, (fraction - 0.72) / 0.28);
}

export function drawHeatmap(canvas, tile) {
  const {width, height, pixels} = tile;
  canvas.width = width;
  canvas.height = height;
  const context = canvas.getContext("2d");
  if (!context || !width || !height || !pixels) return;
  const bytes = typeof pixels === "string" ? atob(pixels) : pixels;
  const [low, high] = tile.scale ?? tile.range ?? [tile.min ?? 0, tile.max ?? 1];
  const palette = Array.from({length: 256}, (_, index) =>
    tile.palette === "gray" ? [index, index, index] : color(low + (high - low) * index / 255, low, high));
  const image = context.createImageData(width, height);
  for (let index = 0; index < width * height; index++) {
    const byte = typeof bytes === "string" ? bytes.charCodeAt(index) : bytes[index];
    const [red, green, blue] = palette[byte] ?? PALE;
    image.data.set([red, green, blue, 255], index * 4);
  }
  context.putImageData(image, 0, 0);
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

function button(label, className, action) {
  const control = element("button", className, label);
  control.type = "button";
  control.addEventListener("click", action);
  return control;
}

function mark(canvas, region, plane) {
  if (!region || !plane) {
    canvas.hidden = true;
    return;
  }
  const top = clamp(region.y, 0, plane.height);
  const left = clamp(region.x, 0, plane.width);
  const bottom = clamp(region.y + (region.height ?? 1), 0, plane.height);
  const right = clamp(region.x + (region.width ?? 1), 0, plane.width);
  canvas.hidden = top === bottom || left === right;
  canvas.style.top = `${top * 100 / plane.height}%`;
  canvas.style.left = `${left * 100 / plane.width}%`;
  canvas.style.width = `${(right - left) * 100 / plane.width}%`;
  canvas.style.height = `${(bottom - top) * 100 / plane.height}%`;
}

function createMap(label, subtitle, tile, region, plane, interaction) {
  const figure = element("figure", "rd-map");
  const frame = interaction ? button("", "rd-map-frame", (event) => interaction.pick(event)) : element("div", "rd-map-frame");
  const map = element("canvas", "rd-map-canvas");
  const grid = element("span", "rd-map-grid");
  const marker = element("span", "rd-map-marker");
  const caption = element("figcaption", "rd-map-caption", label);
  const extent = element("span", "rd-map-subtitle", subtitle);
  marker.setAttribute("aria-hidden", "true");
  grid.setAttribute("aria-hidden", "true");
  if (interaction) {
    frame.setAttribute("aria-label", interaction.label ?? `${label}，选择采样位置`);
    if (interaction.hover) frame.addEventListener("pointermove", interaction.hover);
    if (interaction.key) frame.addEventListener("keydown", interaction.key);
  } else {
    map.setAttribute("role", "img");
    map.setAttribute("aria-label", label);
  }
  frame.append(map, grid, marker);
  figure.append(frame, caption, extent);
  let painted;
  const winners = [];
  const update = (nextTile, nextRegion, nextPlane, nextSubtitle, winnerPoints) => {
    if (nextTile?.width && nextTile?.height) {
      frame.style.aspectRatio = `${nextTile.width} / ${nextTile.height}`;
      frame.style.setProperty("--rd-pixel-width", `${100 / nextTile.width}%`);
      frame.style.setProperty("--rd-pixel-height", `${100 / nextTile.height}%`);
      const changed = nextTile.width !== painted?.width || nextTile.height !== painted?.height
        || nextTile.pixels !== painted?.pixels || nextTile.palette !== painted?.palette
        || String(nextTile.scale) !== String(painted?.scale);
      if (changed) {
        drawHeatmap(map, nextTile);
        painted = nextTile;
      }
      map.hidden = false;
      grid.hidden = nextTile.width > 32 || nextTile.height > 32;
    } else {
      frame.style.aspectRatio = "1";
      map.hidden = true;
      grid.hidden = true;
    }
    mark(marker, nextRegion, nextPlane);
    const points = Array.isArray(winnerPoints) ? winnerPoints : winnerPoints ? [winnerPoints] : [];
    for (let index = 0; index < points.length; index++) {
      if (!winners[index]) {
        const winner = element("span", "rd-map-marker rd-map-winner");
        winner.setAttribute("aria-hidden", "true");
        winners.push(winner);
        frame.append(winner);
      }
      mark(winners[index], points[index], nextPlane);
    }
    winners.slice(points.length).forEach((winner) => { winner.hidden = true; });
    extent.textContent = typeof nextSubtitle === "number" ? number(nextSubtitle) : nextSubtitle ?? "";
    extent.title = nextSubtitle == null ? "" : String(nextSubtitle);
  };
  update(tile, region, plane, subtitle);
  const revealThrough = (point, plane) => {
    if (!point) {
      map.style.clipPath = "";
      return;
    }
    const top = point.y * 100 / plane.height;
    const bottom = (point.y + 1) * 100 / plane.height;
    const right = (point.x + 1) * 100 / plane.width;
    map.style.clipPath = `polygon(0 0, 100% 0, 100% ${top}%, ${right}% ${top}%, ${right}% ${bottom}%, 0 ${bottom}%)`;
  };
  return {figure, frame, caption, update, revealThrough};
}

function kernelMap(kernel, scale) {
  if (!kernel?.length) return null;
  const size = scale?.[1] ?? Math.max(...kernel.flat().map(Math.abs));
  return {
    width: kernel[0].length, height: kernel.length, scale: [-size, size],
    pixels: kernel.flat().map((value) => size === 0 ? 128 : Math.round(127.5 + 127.5 * value / size)),
  };
}

function extent(tile) {
  return tile ? `${tile.height} × ${tile.width}` : "";
}

function samplePoint(detail) {
  return detail.output_point ?? {y: detail.y, x: detail.x};
}

function orderedBranches(detail) {
  return [...(detail.branches ?? [])].sort((left, right) => left.channel - right.channel);
}

function channelLabel(detail, channel) {
  return (detail.node === "conv1" && detail.source_count === 3 ? ["R", "G", "B"][channel] : null) ?? `C${channel}`;
}

function coordinateLabel(point) {
  return `(${point.y}, ${point.x})`;
}

export function vectorIndex(point, tile) {
  return point.y * tile.width + point.x;
}

export function vectorPoint(index, tile) {
  return {y: Math.floor(index / tile.width), x: index % tile.width};
}

export function outputPointForInput(point, detail) {
  const {window, padding = [0, 0], stride = [1, 1]} = detail;
  if (window.height === 1 && window.width === 1
      && ((point.y + padding[0]) % stride[0] || (point.x + padding[1]) % stride[1])) return null;
  return {
    y: Math.round((point.y + padding[0] - (window.height - 1) / 2) / stride[0]),
    x: Math.round((point.x + padding[1] - (window.width - 1) / 2) / stride[1]),
  };
}

function termValue(detail, label) {
  return detail.terms?.find((term) => term.label === label)?.value;
}

function branchLabel(branch, index) {
  return termLabels[branch.label?.toLowerCase()] ?? branch.label ?? `分支 ${index + 1}`;
}

function isVector(node) {
  return node.shape?.length === 1;
}

function isClassOutput(node) {
  return ["fc", "class_bn", "softmax"].includes(node.id);
}

function showOperands(detail, kind) {
  return kind in operandSymbols && detail.branches?.length > 0;
}

function pointOnMap(event, tile) {
  const rect = event.currentTarget.querySelector("canvas").getBoundingClientRect();
  return {
    y: clamp(Math.floor((event.clientY - rect.top) * tile.height / rect.height), 0, tile.height - 1),
    x: clamp(Math.floor((event.clientX - rect.left) * tile.width / rect.width), 0, tile.width - 1),
  };
}

function inputMarker(detail, node, tile, branch) {
  if (branch?.point) return branch.point;
  if (!tile || !isVector(node) || node.kind === "gap") return detail.window ?? samplePoint(detail);
  const channel = ["fc", "softmax"].includes(node.kind) ? detail.source_channel : detail.channel;
  return vectorPoint(channel, tile);
}

function vectorExtent(tile, length) {
  return tile?.height > 1 ? `${length} 项 · 按行排列` : `${length} 项`;
}

function fanPaths(rows, middle) {
  const namespace = "http://www.w3.org/2000/svg";
  const svg = document.createElementNS(namespace, "svg");
  svg.classList.add("rd-fan");
  svg.setAttribute("aria-hidden", "true");
  svg.setAttribute("viewBox", `0 0 100 ${rows.length * 100}`);
  svg.setAttribute("preserveAspectRatio", "none");
  const end = middle * 100 + 50;
  const paths = rows.map((_, index) => {
    const path = document.createElementNS(namespace, "path");
    const start = index * 100 + 50;
    path.setAttribute("d", `M0 ${start} C48 ${start} 54 ${end} 100 ${end}`);
    path.setAttribute("vector-effect", "non-scaling-stroke");
    svg.append(path);
    return path;
  });
  return {svg, paths};
}

function convFlow(detail, interaction, selectSource, explain) {
  const flow = element("div", "rd-conv-flow");
  const rows = orderedBranches(detail);
  const middle = Math.floor((rows.length - 1) / 2);
  const parts = [];
  const fan = fanPaths(rows, middle);
  const inputLabel = detail.node === "conv1" ? "归一化输入" : "输入";
  flow.style.setProperty("--branch-count", rows.length);
  rows.forEach((branch, index) => {
    const row = element("div", "rd-conv-row");
    row.style.gridRow = String(index + 1);
    const channel = button(channelLabel(detail, branch.channel), "rd-row-channel", () => selectSource(branch.channel, true));
    channel.setAttribute("aria-label", `计算输入通道 ${branch.channel}`);
    const input = createMap(inputLabel, extent(detail.input), branch.input ?? detail.input, detail.window, detail.input,
      interaction("input", branch.channel));
    const weights = kernelMap(branch.kernel, detail.kernel_scale);
    const kernel = createMap("卷积核", extent(weights), weights, null, null, interaction("kernel", branch.channel));
    const partial = createMap("单通道贡献", branch.contribution, branch.output, samplePoint(detail), detail.output,
      interaction("partial", branch.channel));
    row.append(channel, input.figure, element("span", "rd-symbol", "∗"), kernel.figure,
      element("span", "rd-symbol", "→"), partial.figure);
    parts.push({row, channel, input, partial});
    flow.append(row);
  });
  flow.append(fan.svg);
  const sum = element("div", "rd-conv-sum");
  sum.style.gridRow = String(middle + 1);
  const total = element("figure", "rd-map rd-sum-figure");
  const bias = detail.terms?.find((term) => term.label === "bias")?.value;
  total.append(element("span", "rd-sum", "Σ"), element("figcaption", "rd-map-caption", `叠加 ${detail.source_count ?? rows.length} 个通道`),
    element("span", "rd-map-subtitle", detail.has_bias ? `偏置 ${number(bias)}` : "无独立偏置"));
  const output = createMap(`输出 C${detail.channel}`, detail.value, detail.output, samplePoint(detail), detail.output,
    interaction("output"));
  sum.append(total, element("span", "rd-symbol", "→"), output.figure);
  flow.append(sum);
  const hint = button("展开窗口内的乘加计算", "rd-link", explain);
  const caption = element("p", "rd-flow-caption");
  const container = element("div", "rd-flow-container");
  container.append(flow);
  const update = (next, scan = false) => {
    const point = samplePoint(next);
    orderedBranches(next).forEach((branch, index) => {
      const {row, channel, input, partial} = parts[index];
      const isSelected = branch.channel === next.source_channel;
      row.classList.toggle("rd-selected", isSelected);
      channel.setAttribute("aria-pressed", String(isSelected));
      fan.paths[index].classList.toggle("rd-fan-selected", isSelected);
      input.update(branch.input ?? next.input, next.window, next.input, extent(next.input));
      partial.update(branch.output, point, next.output, branch.contribution);
      partial.revealThrough(scan ? point : null, next.output);
    });
    output.update(next.output, point, next.output, next.value);
    output.revealThrough(scan ? point : null, next.output);
    const scaleLabel = (scale) => scale?.map(number).join(" 至 ");
    const kernelScale = next.kernel_scale ? ` · 卷积核 ${scaleLabel(next.kernel_scale)}` : "";
    const partialScale = next.partial_scale ?? next.partial?.scale;
    const contributionScale = partialScale ? ` · 单通道贡献 ${scaleLabel(partialScale)}` : "";
    caption.textContent = `展开 ${rows.length} / ${next.source_count ?? rows.length} 个输入通道${kernelScale}${contributionScale}`;
  };
  return {container, caption, hint, update};
}

function colorContributions(fan, linear) {
  linear.connections.forEach(({channel, contribution}) => {
    fan.paths[channel].classList.add(contribution >= 0 ? "rd-gap-positive" : "rd-gap-negative");
  });
}

function classifierFlow(detail, {tiles, classes, activeClass}, openLinear, openSoftmax, openClassBN) {
  const values = detail.vector;
  const rowY = (index) => (index + .5) * 100;
  const column = (name) => element("div", `rd-head-column rd-head-${name}`);
  const sums = column("sums");
  const joins = column("joins");
  const logits = column("logits");
  const outputs = column("outputs");
  const softmax = button("Softmax", "rd-button rd-head-softmax", () => openSoftmax(active));
  const toSoftmax = fanPaths(classes, activeClass);
  const toOutputs = fanPaths(classes, activeClass);
  toSoftmax.svg.setAttribute("class", "rd-gap-links rd-head-to-softmax");
  toOutputs.svg.setAttribute("class", "rd-gap-links rd-head-to-outputs");
  const logitValues = classes.map(({linear, logit}) => logit ?? linear.value);
  const low = Math.min(0, ...logitValues);
  const high = Math.max(0, ...logitValues);
  let active;
  let feature;

  const rows = classes.map(({label, probability, probabilityText, linear}, index) => {
    const fan = fanPaths(values, (index + .5) * values.length / classes.length - .5);
    fan.svg.setAttribute("class", "rd-gap-links rd-head-fan");
    fan.svg.dataset.classIndex = String(index);
    colorContributions(fan, linear);

    const sumRow = element("div", "rd-head-sum-row");
    const bias = termValue(linear, "bias");
    const biasPoint = element("span", "rd-head-bias-point");
    biasPoint.title = `${label}偏置 ${number(bias)}`;
    biasPoint.append(element("small", "", `偏置 ${Number(bias.toPrecision(4))}`));
    const sum = button("+", "rd-head-sum", () => openLinear(index));
    sum.setAttribute("aria-label", `查看${label}的 Linear 计算`);
    sum.title = `${values.length} 项乘积求和，再加偏置 ${number(bias)}`;
    sumRow.append(biasPoint, sum);
    if (openClassBN) {
      const linearReading = element("small", "rd-head-linear-reading", linear.value.toFixed(2));
      linearReading.title = `Linear 分数 ${number(linear.value)}`;
      sumRow.append(linearReading);
    }
    sums.append(sumRow);

    const join = element("div", openClassBN ? "rd-head-bn-join" : "rd-head-join");
    const bn = openClassBN && button("BN", "rd-head-bn-node", () => openClassBN(index));
    const logitValue = logitValues[index];
    if (bn) {
      bn.setAttribute("aria-label", `查看${label}的分类 BatchNorm 计算`);
      bn.title = `分类 BatchNorm：${number(linear.value)} → ${number(logitValue)}`;
      join.append(bn);
    }
    joins.append(join);
    const logit = button("", "rd-head-logit-node", () => (openClassBN ?? openLinear)(index));
    const dot = element("span", "rd-head-logit-dot");
    const shade = high > low ? (logitValue - low) / (high - low) : .5;
    const rgb = mix([247, 220, 185], [173, 74, 23], shade).map(Math.round);
    dot.style.backgroundColor = `rgb(${rgb.join(" ")})`;
    const score = element("span", "rd-head-logit-label", label);
    score.append(element("small", "", logitValue.toFixed(2)));
    logit.append(dot, score);
    logit.setAttribute("aria-label", `${label} logit ${number(logitValue)}，查看 ${openClassBN ? "BatchNorm" : "Linear"} 计算`);
    logit.title = `Softmax 前的分数 ${number(logitValue)}`;
    logits.append(logit);

    const output = button("", "rd-head-probability", () => openSoftmax(index));
    const track = element("span", "rd-head-probability-track");
    const fill = element("span", "rd-head-probability-fill");
    fill.style.width = `${100 * probability}%`;
    track.append(fill);
    output.append(element("span", "rd-head-probability-label", label),
      element("span", "rd-head-probability-value", probabilityText), track);
    output.setAttribute("aria-label", `${label} ${probabilityText}，查看 Softmax 计算`);
    output.title = `Softmax 概率 ${number(probability * 100)}%`;
    outputs.append(output);

    for (const control of [sum, bn, logit, output].filter(Boolean)) {
      control.addEventListener("pointerenter", () => highlight(index));
      control.addEventListener("focus", () => highlight(index));
    }
    return {fan, sumRow, join, logit, output};
  });

  function highlight(index) {
    if (active === index) return;
    active = index;
    const end = rowY(index);
    rows.forEach(({fan, sumRow, join, logit, output}, row) => {
      const start = rowY(row);
      const emphasis = String(row === index);
      for (const item of [fan.svg, sumRow, join, logit, output, toSoftmax.paths[row], toOutputs.paths[row]]) {
        item.dataset.active = emphasis;
      }
      toSoftmax.paths[row].setAttribute("d", `M0 ${start} C48 ${start} 53 ${end} 100 ${end}`);
      toOutputs.paths[row].setAttribute("d", `M0 ${end} C46 ${end} 55 ${start} 100 ${start}`);
    });
    softmax.style.gridRow = String(index + 1);
    softmax.setAttribute("aria-label", `查看${classes[index].label}的 Softmax 计算`);
  }

  function highlightFeature(channel) {
    if (channel === feature) return;
    for (const {fan} of rows) {
      fan.paths[feature]?.classList.remove("rd-gap-link-selected");
      const path = fan.paths[channel];
      path.classList.add("rd-gap-link-selected");
      fan.svg.append(path);
    }
    feature = channel;
  }

  highlight(activeClass);
  const legends = element("div", "rd-head-scales");
  const [inputLow, inputHigh] = tiles[0].scale;
  const [gapLow, gapHigh] = detail.output.scale;
  for (const [kind, label, first, last, mode] of [
    ["input", openClassBN ? "各头参与融合的值" : "ReLU 2 激活值", inputLow.toFixed(2), inputHigh.toFixed(2),
      inputLow < 0 ? (inputHigh > 0 ? "signed" : "negative") : ""],
    ["gap", openClassBN ? "融合特征" : "GAP 通道均值", gapLow.toFixed(2), gapHigh.toFixed(2),
      gapLow < 0 ? (gapHigh > 0 ? "signed" : "negative") : ""],
    ["weights", openClassBN ? "特征 × 权重" : "均值 × 权重", "负贡献", "正贡献"],
    ["logits", "Logit", low.toFixed(2), high.toFixed(2)],
    ["probability", "概率", "0%", "100%"],
  ]) {
    const scale = element("div", `rd-head-scale rd-head-scale-${kind}`);
    if (mode) scale.dataset.mode = mode;
    const ticks = element("div", "rd-head-scale-ticks");
    ticks.append(element("span", "", first), element("span", "", last));
    scale.append(element("span", "", label), element("i", ""), ticks);
    legends.append(scale);
  }
  return {
    elements:[...rows.map(({fan}) => fan.svg), sums, joins, logits, toSoftmax.svg, softmax, toOutputs.svg, outputs],
    legends, highlightFeature,
  };
}

export function danClassifierFlow(detail, context, {openHead, openFusion, openLinear, openClassBN, openSoftmax}) {
  const {heads, classes} = context;
  const values = detail.vector;
  const included = heads.flatMap((head) => head.log_values);
  const headScale = [Math.min(0, ...included), Math.max(0, ...included)];
  const [low, high] = detail.output.scale;
  const container = element("section", "rd-gap-diagram rd-head-diagram rd-dan-classifier");
  const intro = element("div", "rd-gap-intro");
  const current = element("span", "rd-gap-current");
  current.setAttribute("aria-live", "off");
  intro.append(current, button("查看所选特征的头间求和", "rd-button", () => openFusion(feature)));

  const headings = element("div", "rd-gap-headings");
  for (const [name, subtitle] of [
    ["各注意力头", heads.length > 1 ? "LogSoftmax 后" : "单头输出"],
    ["融合向量", `${values.length}×1`], ["Linear", "加权 + 偏置"],
    ["BN", "BatchNorm"], ["Logit", "类别分数"], ["Softmax", "沿类别归一化"], ["输出", "类别概率"],
  ]) {
    const heading = element("div", "");
    heading.append(element("h3", "", name), element("span", "", subtitle));
    headings.append(heading);
  }

  const plot = element("div", "rd-gap-plot");
  plot.style.setProperty("--class-count", String(classes.length));
  const inputs = element("div", "rd-gap-inputs");
  inputs.style.setProperty("--preview-count", String(heads.length));
  const incoming = fanPaths(heads, 0);
  incoming.svg.setAttribute("class", "rd-gap-links rd-gap-from-input");
  const strip = element("div", "rd-gap-strip");
  strip.setAttribute("role", "group");
  strip.setAttribute("aria-label", `融合特征 ${values.length} 行 1 列`);
  strip.style.setProperty("--gap-rows", String(values.length));
  const cells = values.map((value, channel) => {
    const cell = button("", "rd-gap-stripe", () => openFusion(channel));
    const label = `C${channel} 融合特征 ${number(value)}`;
    cell.title = label;
    cell.setAttribute("aria-label", label);
    cell.setAttribute("aria-pressed", "false");
    cell.dataset.channel = String(channel);
    cell.style.backgroundColor = `rgb(${color(value, low, high).map(Math.round).join(" ")})`;
    cell.tabIndex = -1;
    return cell;
  });
  strip.append(...cells);

  const classifier = classifierFlow(detail, {...context, tiles: [{scale: headScale}]}, openLinear, openSoftmax, openClassBN);
  let feature;
  const width = values.length % 32 === 0 ? 32 : values.length;
  const headTiles = heads.map(({log_values: series}, index) => {
    const [from, to] = headScale;
    const pixels = Uint8Array.from(series, (value) => to > from ? Math.round(255 * (value - from) / (to - from)) : 0);
    const tile = {width, height: values.length / width, scale: headScale, pixels};
    const tapped = (event) => vectorIndex(pointOnMap(event, tile), tile);
    const name = `注意力头 ${index + 1}`;
    const map = createMap(name, "", tile, null, tile, {
      pick(event) {
        if (event.detail) selectFeature(tapped(event));
        openHead(index, feature);
      },
      hover(event) {
        if (event.pointerType !== "touch") selectFeature(tapped(event));
      },
      key(event) {
        const delta = {ArrowUp: -width, ArrowDown: width, ArrowLeft: -1, ArrowRight: 1}[event.key];
        if (delta === undefined) return;
        event.preventDefault();
        selectFeature(feature + delta);
      },
    });
    inputs.append(map.figure);
    return {map, tile, series, name};
  });

  function selectFeature(index) {
    const selected = clamp(index, 0, values.length - 1);
    if (feature === selected) return;
    if (feature !== undefined) {
      cells[feature].setAttribute("aria-pressed", "false");
      cells[feature].tabIndex = -1;
    }
    feature = selected;
    cells[feature].setAttribute("aria-pressed", "true");
    cells[feature].tabIndex = 0;
    classifier.highlightFeature(feature);
    const toY = (feature + .5) * heads.length * 100 / values.length;
    headTiles.forEach(({map, tile, series, name}, head) => {
      const label = `C${feature} · ${number(series[feature])}`;
      map.update(tile, vectorPoint(feature, tile), tile, label);
      map.frame.setAttribute("aria-label", `${name}，${label}，查看参与融合的值`);
      const fromY = (head + .5) * 100;
      incoming.paths[head].setAttribute("d", `M0 ${fromY} C48 ${fromY} 52 ${toY} 100 ${toY}`);
      incoming.paths[head].classList.add("rd-gap-link-selected");
    });
    current.textContent = `C${feature} · ${heads.map(({log_values: series}) => `(${number(series[feature])})`).join(" + ")} ≈ ${number(values[feature])}`;
  }

  const selectCell = ({target}) => {
    if (target.matches(".rd-gap-stripe")) selectFeature(Number(target.dataset.channel));
  };
  strip.addEventListener("pointerover", selectCell);
  strip.addEventListener("focusin", selectCell);
  strip.addEventListener("keydown", (event) => {
    const step = {ArrowUp: -1, ArrowDown: 1, Home: -values.length, End: values.length}[event.key];
    if (!event.target.matches(".rd-gap-stripe") || step === undefined) return;
    event.preventDefault();
    cells[clamp(Number(event.target.dataset.channel) + step, 0, values.length - 1)].focus();
  });
  plot.append(inputs, incoming.svg, strip, ...classifier.elements);
  container.append(intro, headings, plot,
    element("p", "rd-gap-hint", "指向任一特征查看各头在同一索引的值，点击可展开实际计算。"), classifier.legends);
  selectFeature(detail.channel ?? 0);
  return {container};
}

export function gapFlow(detail, context, selectOutput, explain, openLinear, overview) {
  const values = detail.vector;
  const {tiles, linear, label} = context;
  const container = element("section", overview ? "rd-gap-diagram rd-head-diagram" : "rd-gap-diagram");
  const intro = element("div", "rd-gap-intro");
  const current = element("span", "rd-gap-current");
  intro.append(current, button("查看 7×7 平均过程", "rd-button", explain));

  const headings = element("div", "rd-gap-headings");
  const titles = [
    ["input", "ReLU 2", overview ? `7×7 · ${tiles.length} / ${values.length}`
      : `7×7 特征图 · 展示 ${tiles.length}/${values.length}`],
    ["gap", "GAP", `${values.length}×1`],
    ...(overview ? [
      ["sum", "Linear", "加权求和 + 偏置"],
      ["logit", "Logit", "归一化前"],
      ["softmax", "Softmax", "七类共同归一化"],
      ["output", "输出", "类别概率"],
    ] : [["fc", "Linear", label]]),
  ];
  for (const [id, name, subtitle] of titles) {
    const heading = element("div", "");
    const title = element("h3", "");
    if (overview && (id === "input" || id === "gap")) title.append(button(name, "rd-gap-heading-link", () => overview.openHeading(id)));
    else title.textContent = name;
    heading.append(title, element("span", "", subtitle));
    headings.append(heading);
  }

  const plot = element("div", "rd-gap-plot");
  const inputs = element("div", "rd-gap-inputs");
  inputs.style.setProperty("--preview-count", String(tiles.length));
  let shown = tiles;
  const maps = tiles.map((_, index) => {
    const map = createMap("", "", null, null, null, {pick(event) {
      const channel = shown[index].channel;
      if (overview) overview.openInput(channel, event);
      else selectOutput(channel);
    }});
    inputs.append(map.figure);
    return map;
  });

  const strip = element("div", "rd-gap-strip");
  strip.style.setProperty("--gap-rows", String(values.length));
  strip.setAttribute("role", "group");
  strip.setAttribute("aria-label", `GAP ${values.length} 行 1 列`);
  const [low, high] = detail.output.scale;
  const cells = values.map((value, channel) => {
    const cell = button("", "rd-gap-stripe", () => selectOutput(channel));
    cell.style.backgroundColor = `rgb(${color(value, low, high).map(Math.round).join(" ")})`;
    cell.dataset.channel = String(channel);
    cell.title = `C${channel} 均值 ${value}`;
    cell.setAttribute("aria-label", `C${channel} 均值 ${number(value)}`);
    cell.setAttribute("aria-pressed", "false");
    cell.tabIndex = -1;
    return cell;
  });
  strip.append(...cells);
  strip.addEventListener("keydown", (event) => {
    const cell = event.target.closest(".rd-gap-stripe");
    const step = {ArrowUp:-1, ArrowDown:1, Home:-values.length, End:values.length}[event.key];
    if (!cell || step === undefined) return;
    const channel = Number(cell.dataset.channel);
    event.preventDefault();
    const next = clamp(channel + step, 0, cells.length - 1);
    cells[next].focus();
    if (!overview) selectOutput(next);
  });

  const classifier = overview ? classifierFlow(detail, context, openLinear, overview.openSoftmax) : null;
  const namespace = "http://www.w3.org/2000/svg";
  const incoming = document.createElementNS(namespace, "svg");
  incoming.classList.add("rd-gap-links", "rd-gap-from-input");
  incoming.setAttribute("viewBox", `0 0 100 ${values.length * 100}`);
  incoming.setAttribute("preserveAspectRatio", "none");
  incoming.setAttribute("aria-hidden", "true");
  const links = tiles.map(() => {
    const path = document.createElementNS(namespace, "path");
    path.setAttribute("vector-effect", "non-scaling-stroke");
    incoming.append(path);
    return path;
  });

  plot.append(inputs, incoming, strip);
  let fan;
  if (classifier) {
    plot.style.setProperty("--class-count", String(context.classes.length));
    plot.append(...classifier.elements);
    strip.addEventListener("pointerover", ({target}) => {
      if (target.matches(".rd-gap-stripe")) classifier.highlightFeature(Number(target.dataset.channel));
    });
    strip.addEventListener("pointerleave", () => classifier.highlightFeature(selected));
  } else {
    fan = fanPaths(values, (values.length - 1) / 2);
    fan.svg.setAttribute("class", "rd-gap-links rd-gap-to-linear");
    colorContributions(fan, linear);
    const target = element("div", "rd-gap-target");
    const sum = button("Σ", "rd-op", () => openLinear(linear.channel));
    sum.setAttribute("aria-label", `查看 ${label} 的 Linear 计算`);
    target.append(element("span", "rd-gap-bias", `偏置 ${number(termValue(linear, "bias"))}`), sum,
      element("div", "rd-gap-logit", `${label} · ${number(linear.value)}`));
    plot.append(fan.svg, target);
  }
  const note = element("p", "rd-gap-hint", overview
    ? "指向某个类别可追踪它的连线。点击特征图、矩阵或节点查看计算。"
    : `从 C0 到 C${values.length - 1}，每行是一个通道的均值。右侧每条线对应 Linear 的一项乘积。`);
  container.append(intro, headings, plot, note);
  if (classifier) container.append(classifier.legends);

  let selected;
  function update(next) {
    if (next.channel === selected) return;
    if (selected !== undefined) {
      cells[selected].setAttribute("aria-pressed", "false");
      cells[selected].tabIndex = -1;
      fan?.paths[selected].classList.remove("rd-gap-link-selected");
    }
    selected = next.channel;
    cells[selected].setAttribute("aria-pressed", "true");
    cells[selected].tabIndex = 0;
    if (classifier) classifier.highlightFeature(selected);
    else {
      fan.paths[selected].classList.add("rd-gap-link-selected");
      fan.svg.append(fan.paths[selected]);
    }

    if (!overview) {
      shown = [...tiles];
      let index = shown.findIndex(({channel}) => channel === selected);
      if (index < 0) index = shown.reduce((closest, {channel}, i) =>
        Math.abs(channel - selected) < Math.abs(shown[closest].channel - selected) ? i : closest, 0);
      shown[index] = {...next.input, channel:selected};
      shown.sort((a, b) => a.channel - b.channel);
    }
    shown.forEach((tile, i) => {
      const isSelected = tile.channel === selected;
      maps[i].caption.textContent = `C${tile.channel}`;
      maps[i].frame.setAttribute("aria-label", `选择输入通道 C${tile.channel}`);
      maps[i].frame.setAttribute("aria-pressed", String(isSelected));
      maps[i].update(tile, null, tile, "");
      const from = (i + 0.5) * values.length * 100 / shown.length;
      const to = (tile.channel + 0.5) * 100;
      links[i].setAttribute("d", `M0 ${from} C48 ${from} 52 ${to} 100 ${to}`);
      links[i].classList.toggle("rd-gap-link-selected", isSelected);
    });

    const total = termValue(next, "sum");
    const count = termValue(next, "sample count");
    current.textContent = `C${selected} · ${number(total)} ÷ ${count} ≈ ${number(next.value)}`;
  }
  return {container, update};
}

function pointFlow(detail, node, interaction, explain, outputName, sourceName) {
  const container = element("div", "rd-flow-container");
  const flow = element("div", "rd-point-flow");
  const {kind} = node;
  const operands = showOperands(detail, kind);
  const symbol = operandSymbols[kind];
  const vector = isVector(node);
  const vectorInput = kind === "fc" || kind === "softmax";
  const length = node.shape?.[0] ?? 1;
  const inputMaps = [];
  if (operands) {
    (detail.branches ?? []).forEach((branch, index) => {
      if (index && symbol) flow.append(element("span", "rd-symbol", symbol));
      const tile = branch.input ?? branch.output;
      const input = createMap(branchLabel(branch, index), branch.contribution, tile,
        inputMarker(detail, node, tile, branch), tile, interaction(`operand-${index}`));
      inputMaps.push(input);
      flow.append(input.figure);
    });
  } else if (detail.input && kind !== "input") {
    const input = createMap("输入", extent(detail.input), detail.input, detail.window, detail.input,
      interaction("input"));
    inputMaps.push(input);
    flow.append(input.figure);
  }
  if (kind !== "input") {
    if (!operands || !symbol) {
      const operator = button(ops[kind] ?? names[kind] ?? kind, "rd-op", explain);
      operator.setAttribute("aria-label", `展开${names[kind] ?? kind}计算`);
      flow.append(element("span", "rd-symbol", "→"), operator);
    }
    flow.append(element("span", "rd-symbol", operands && symbol ? "=" : "→"));
  }
  const position = vector ? length > 1 : detail.output.width * detail.output.height > 1;
  const output = createMap(kind === "input" ? "输入" : "输出", detail.value,
    detail.output, samplePoint(detail), detail.output, position ? interaction("output") : null);
  const outputLayout = vector ? element("span", "rd-map-subtitle") : null;
  if (outputLayout) output.figure.append(outputLayout);
  flow.append(output.figure);
  container.append(flow);
  const update = (next) => {
    if (operands) {
      (next.branches ?? []).forEach((branch, index) => {
        const tile = branch.input ?? branch.output;
        inputMaps[index]?.update(tile, inputMarker(next, node, tile, branch), tile, branch.contribution);
      });
    } else {
      if (inputMaps[0]) {
        inputMaps[0].caption.textContent = vector || kind === "channel_sum" || kind === "gap"
          ? sourceName(node, next) : "输入";
        const region = inputMarker(next, node, next.input);
        inputMaps[0].update(next.input, region, next.input,
          vectorInput ? vectorExtent(next.input, next.source_count) : extent(next.input), next.winners ?? next.winner);
      }
    }
    output.caption.textContent = vector ? outputName(node, next.channel) : `${kind === "input" ? "输入" : "输出"} C${next.channel}`;
    const selected = vector ? vectorPoint(next.channel, next.output) : samplePoint(next);
    output.update(next.output, selected, next.output, next.value);
    if (outputLayout) outputLayout.textContent = vectorExtent(next.output, length);
  };
  update(detail);
  return {container, update};
}

function numericGrid(label, matrix, {winners = [], padding, focused, scale, symmetric = false} = {}) {
  const block = element("figure", "rd-grid-block");
  block.append(element("figcaption", "rd-grid-label", label));
  const grid = element("div", "rd-number-grid");
  const values = matrix.flat().filter(Number.isFinite);
  const maximum = Math.max(0, ...values.map(Math.abs));
  const [low, high] = scale ?? (symmetric ? [-maximum, maximum] : [Math.min(0, ...values), Math.max(0, ...values)]);
  grid.style.setProperty("--cols", matrix[0]?.length ?? 1);
  matrix.forEach((row, y) => row.forEach((value, x) => {
    const cell = element("span", "rd-grid-cell", value == null ? "−∞" : number(value));
    cell.title = value == null ? "填充 −∞" : String(value);
    const isPadded = value == null || padding?.(y, x);
    if (isPadded) {
      cell.classList.add("rd-pad-cell");
      cell.title = value == null ? "填充 −∞" : "填充 0";
    } else {
      cell.style.backgroundColor = `rgb(${color(value, low, high).map((entry) => Math.round(entry * 0.32 + 255 * 0.68)).join(" ")})`;
    }
    const isWinner = winners.some((winner) => winner.x === x && winner.y === y);
    cell.classList.toggle("rd-winner-cell", isWinner);
    cell.classList.toggle("rd-focused-cell", focused?.x === x && focused?.y === y);
    if (isWinner) cell.title = `${value}，${winners.length > 1 ? "并列" : ""}窗口最大值`;
    grid.append(cell);
  }));
  block.append(grid);
  return block;
}

function centeredEquation(detail, kind) {
  const term = (label) => termValue(detail, label);
  const format = (label) => number(term(label));
  const offset = (value) => `${value < 0 ? "−" : "+"} ${number(Math.abs(value))}`;
  const first = detail.patch?.[0]?.[0];
  if (kind === "normalize") {
    return term("mean") == null ? null : `(${format("input")} ${offset(-term("mean"))}) ÷ ${format("standard deviation")}`;
  }
  if (kind === "bn") {
    return `${format("gamma")} × (${format("input")} ${offset(-term("running mean"))}) ÷ √(${format("running variance")} + ${format("epsilon")}) ${offset(term("beta"))}`;
  }
  if (kind === "relu" && first != null) return `max(0, ${number(first)})`;
  if (kind === "conv" || kind === "fc") {
    const sum = term("reconstructed") - (term("bias") ?? 0);
    const bias = detail.has_bias ? ` ${offset(term("bias") ?? 0)}` : "";
    return `Σ(${kind === "conv" ? "输入 × 权重" : "特征 × 权重"}) = ${number(sum)}${bias ? `，${number(sum)}${bias}` : ""}`;
  }
  if (showOperands(detail, kind) && operandSymbols[kind]) {
    const [firstBranch, ...remaining] = detail.branches;
    const rest = remaining.map(({contribution}) => operandSymbols[kind] === "×" ? ` × ${number(contribution)}` : ` ${offset(contribution)}`);
    return number(firstBranch.contribution) + rest.join("");
  }
  if (kind === "maxpool") return `max(${detail.patch.flat().map((value) => value == null ? "−∞" : number(value)).join(", ")})`;
  if (kind === "gap") return `${format("sum")} ÷ ${format("sample count")}`;
  if (kind === "channel_sum") return `Σ ${format("sample count")} 个同位置输入值`;
  if (kind === "logsoftmax") return `${format("input")} ${offset(-term("log denominator"))}`;
  if (kind === "softmax") return `exp(${format("selected logit")} ${offset(-term("shift"))}) ÷ ${format("denominator")}`;
  const formula = detail.formula;
  if (!formula) return null;
  const boundary = Math.max(formula.lastIndexOf(" = "), formula.lastIndexOf(" ≈ "));
  return (boundary >= 0 ? formula.slice(0, boundary) : formula)
    .replace("input × kernel", "输入 × 权重").replace("feature × weight", "特征 × 权重");
}

function stepLabel(value) {
  if (Array.isArray(value)) return value.join(" × ");
  return value != null ? `${value} × ${value}` : null;
}

function windowWinners(detail) {
  const points = detail.winners ?? (detail.winner ? [detail.winner] : []);
  return detail.window ? points.map((point) => ({
    y: (point.y - detail.window.y) / (detail.dilation?.[0] ?? 1),
    x: (point.x - detail.window.x) / (detail.dilation?.[1] ?? 1),
  })) : [];
}

function numericDetails(panel, detail, kind, {kernelPoint, gapPoint, showWindow = true} = {}) {
  const equation = element("div", "rd-equation");
  let reconstructed = termValue(detail, "reconstructed");
  if (kind === "softmax") reconstructed = termValue(detail, "numerator") / termValue(detail, "denominator");
  if (kind === "add") reconstructed = termValue(detail, "main branch") + termValue(detail, "shortcut");
  if (["head_sum", "spatial_add", "channel_sum"].includes(kind)) reconstructed = termValue(detail, "sum");
  if (kind === "multiply") reconstructed = termValue(detail, "input") * termValue(detail, "weight");
  if (kind === "logsoftmax") reconstructed = termValue(detail, "input") - termValue(detail, "log denominator");
  if (kind === "sigmoid") reconstructed = 1 / (1 + Math.exp(-termValue(detail, "input")));
  const operator = Number.isFinite(reconstructed) && number(reconstructed) !== number(detail.value) ? "≈" : "=";
  const output = element("strong", "", `${operator} ${number(detail.value)}`);
  output.title = String(detail.value);
  equation.append(element("span", "", centeredEquation(detail, kind) ?? "输出"), output);
  const content = [equation];
  const descriptor = [];
  if (kind === "normalize" && termValue(detail, "mean") == null) descriptor.push("未提供归一化参数");
  if (detail.window && ["conv", "maxpool", "gap"].includes(kind)) {
    descriptor.push(`窗口 ${detail.window.height} × ${detail.window.width}`,
      `输入起点 ${coordinateLabel(detail.window)}`);
  }
  const stride = stepLabel(detail.stride);
  const padding = stepLabel(detail.padding);
  if (stride) descriptor.push(`步幅 ${stride}`);
  if (padding) descriptor.push(`填充 ${padding}`);
  if (detail.effective_padding) {
    const {top, bottom, left, right} = detail.effective_padding;
    descriptor.push(`本窗口实际填充（上 / 下 / 左 / 右） ${top} / ${bottom} / ${left} / ${right}`);
  }
  if (detail.dilation?.some?.((value) => value !== 1)) descriptor.push(`膨胀 ${stepLabel(detail.dilation)}`);
  if (descriptor.length) content.push(element("p", "rd-window-meta", descriptor.join(" · ")));

  if (detail.patch?.length && ["conv", "maxpool", "gap"].includes(kind)) {
    const grids = element("div", "rd-grids");
    const padding = kind === "conv" && detail.window && detail.input ? (y, x) => {
      const row = detail.window.y + y * (detail.dilation?.[0] ?? 1);
      const column = detail.window.x + x * (detail.dilation?.[1] ?? 1);
      return row < 0 || row >= detail.input.height || column < 0 || column >= detail.input.width;
    } : null;
    if (showWindow) {
      grids.append(numericGrid(kind === "gap" ? "整个输入通道" : "输入窗口", detail.patch,
        {winners: windowWinners(detail), padding, focused: kernelPoint ?? gapPoint, scale: detail.input?.scale}));
    }
    if (kind === "conv" && detail.kernel?.length) {
      const products = detail.products ?? detail.kernel.map((row, y) => row.map((value, x) => value * (detail.patch[y]?.[x] ?? 0)));
      const selected = detail.branches?.find((branch) => branch.channel === detail.source_channel);
      const contribution = selected?.contribution ?? products.flat().reduce((sum, value) => sum + value, 0);
      grids.append(element("span", "rd-symbol", "⊙"), numericGrid("卷积核权重", detail.kernel, {focused: kernelPoint, scale: detail.kernel_scale}),
        element("span", "rd-symbol", "="), numericGrid("逐元素乘积", products, {focused: kernelPoint, symmetric: true}));
      const partial = element("p", "rd-grid-summary",
        `乘积之和 → ${channelLabel(detail, detail.source_channel)} 的贡献 ${number(contribution)}`);
      partial.title = String(contribution);
      if (detail.source_count > 1 || detail.has_bias) {
        const bias = detail.has_bias ? "并加偏置" : "";
        partial.append(element("span", "", ` · 汇总 ${detail.source_count} 个通道${bias} → ${number(detail.value)}`));
      }
      content.push(grids, partial);
    } else {
      if (showWindow) content.push(grids);
      if (detail.winner) {
        const count = detail.tie_count ?? detail.winners?.length ?? 1;
        const selected = coordinateLabel(detail.winner);
        content.push(element("p", "rd-grid-summary", count > 1
          ? `${count} 个输入位置并列最大值，首个位置为 ${selected}`
          : `最大值在输入坐标 ${selected}`));
      }
    }
  }
  if (["softmax", "logsoftmax", "channel_sum"].includes(kind) && detail.patch?.length) {
    const logits = element("div", "rd-grids");
    const labels = {softmax: "各类别的原始分数 · 类别索引 0 起",
      logsoftmax: "同一特征的各头原始值 · 按头排列", channel_sum: "同一位置的全部通道值 · C0 起按行排列"};
    const focused = kind === "channel_sum" ? detail.source_point : detail.window;
    logits.append(numericGrid(labels[kind], detail.patch,
      {symmetric: kind !== "channel_sum", focused}));
    content.push(logits);
  }

  if (detail.terms?.length) {
    const terms = element("dl", "rd-terms");
    for (const term of detail.terms) {
      if ((kind === "conv" || kind === "fc") && term.label === "bias" && detail.has_bias === false) continue;
      const item = element("div", "rd-term");
      const value = element("dd", "", number(term.value));
      value.title = String(term.value);
      item.append(element("dt", "", termLabels[term.label] ?? term.label), value);
      terms.append(item);
    }
    content.push(terms);
  }
  panel.replaceChildren(...content);
}

function makeNumberInput(label, action) {
  const field = element("label", "rd-coordinate");
  const input = element("input", "");
  input.type = "number";
  input.min = "0";
  input.step = "1";
  input.setAttribute("aria-label", label);
  let current = 0;
  let editing = false;
  const set = (value) => {
    current = value;
    if (!editing) input.value = String(value);
  };
  const commit = () => {
    editing = false;
    const value = input.valueAsNumber;
    if (!Number.isInteger(value) || !input.validity.valid) {
      set(current);
      return;
    }
    if (value !== current) action(value);
    else set(current);
  };
  input.addEventListener("input", () => { editing = true; });
  input.addEventListener("change", commit);
  input.addEventListener("blur", commit);
  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter") {
      event.preventDefault();
      commit();
    }
  });
  field.append(element("span", "", label), input);
  return {field, input, set};
}

export function setupDetail(host, fetchDetail, {
  onClose = () => {}, onChannelChange = () => {}, classLabels = [], loadGapContext, onLinearOpen,
} = {}) {
  host.classList.add("rd-detail");
  host.setAttribute("aria-label", "逐步查看本层计算");
  let active;
  let serial = 0;
  let queued;
  let playback;
  let controller;
  let inspectorView;

  const className = (index) => classLabels[index] ? `类别 ${index} ${classLabels[index]}` : `类别 ${index}`;
  const outputName = (node, channel) => {
    if (node.kind === "gap") return `通道 C${channel} 均值`;
    return isClassOutput(node) ? className(channel) : `特征 C${channel}`;
  };
  const sourceName = (node, detail) => {
    const {kind} = node;
    if (node.id === "class_bn") return `输入 Linear · ${className(detail.channel)}`;
    if (kind === "conv" || kind === "channel_sum") return channelLabel(detail, detail.source_channel);
    if (kind === "fc") return `输入特征 ${detail.source_channel}`;
    if (kind === "softmax") return `${className(detail.source_channel)}的分母输入`;
    return `输入通道 C${detail.channel}`;
  };

  const title = element("h2", "rd-title");
  const subtitle = element("p", "rd-subtitle");
  const heading = element("header", "rd-header");
  const titleGroup = element("div", "rd-title-group");
  const closeButton = button("关闭 ×", "rd-button", () => {
    close();
    onClose();
  });
  titleGroup.append(title, subtitle);
  heading.append(titleGroup, closeButton);

  const status = element("p", "rd-status");
  status.setAttribute("role", "status");
  const retry = button("重试", "rd-button", () => load());
  const statusLine = element("div", "rd-status-line");
  statusLine.append(status, retry);
  const body = element("div", "rd-body");
  const tools = element("div", "rd-controls");
  const output = makeNumberInput("输出通道", selectOutput);
  const source = makeNumberInput("输入通道", (value) => selectSource(value));
  source.input.title = "输入 0 开始的通道索引";
  const x = makeNumberInput("列 x", (value) => pick(active.y, value));
  const y = makeNumberInput("行 y", (value) => pick(value, active.x));
  const playButton = button("▶ 播放滑窗", "rd-button rd-play", togglePlayback);
  const controlsHint = element("span", "rd-controls-hint", "点击图中的像素查看计算，或用方向键选点。");
  tools.append(output.field, source.field, y.field, x.field, playButton, controlsHint);
  const scanControls = element("div", "rd-scan-controls");
  const scanGeometry = element("span", "rd-scan-geometry");
  const scanPosition = element("span", "rd-scan-position");
  const scanRate = element("select", "rd-scan-rate");
  scanRate.setAttribute("aria-label", "扫描速度");
  for (const [key, label] of [["1", "逐格播放"], ["16", "每步 16 格"], ["row", "每步 1 行"]]) {
    const option = element("option", "", label);
    option.value = key;
    scanRate.append(option);
  }
  scanRate.value = "row";
  const seek = element("input", "rd-scan-seek");
  seek.type = "range";
  seek.min = "0";
  seek.step = "1";
  seek.setAttribute("aria-label", "跳到扫描位置");
  seek.addEventListener("change", () => {
    const index = seek.valueAsNumber;
    pick(Math.floor(index / active.width), index % active.width);
  });
  const restart = button("从左上重播", "rd-button", restartScan);
  const step = button("下一格", "rd-button", () => {
    stopPlayback();
    if (!active.scan) {
      active.scan = true;
      render();
    }
    advance(1);
  });
  const full = button("显示完整图", "rd-button", toggleScanView);
  scanControls.append(scanGeometry, scanPosition, seek, scanRate, restart, step, full);
  const diagram = element("div", "rd-diagram");
  const ranking = element("div", "rd-ranking");
  const calculation = element("details", "rd-calculation");
  const summary = element("summary", "rd-summary", "逐点计算");
  const numeric = element("div", "rd-numeric");
  calculation.addEventListener("toggle", () => {
    if (calculation.open && active?.detail) renderNumeric();
  });
  calculation.append(summary, numeric);
  body.append(tools, scanControls, diagram, ranking, calculation);
  const inspector = element("dialog", "rd-inspector");
  inspector.setAttribute("aria-label", "像素计算");
  const inspectorHeading = element("header", "rd-inspector-header");
  const inspectorTitle = element("h3", "rd-inspector-title");
  const inspectorLocation = element("p", "rd-inspector-location");
  const inspectorTitleGroup = element("div");
  const inspectorTools = element("div", "rd-inspector-tools");
  const inspectorPlay = button("▶ 播放滑窗", "rd-button rd-play", togglePlayback);
  const inspectorFull = button("显示完整图", "rd-button", toggleScanView);
  const inspectorWindow = button("返回窗口计算", "rd-button", clearKernelPoint);
  const inspectorClose = button("关闭 ×", "rd-button", () => inspector.close());
  inspectorClose.autofocus = true;
  inspectorTitleGroup.append(inspectorTitle, inspectorLocation);
  inspectorTools.append(inspectorWindow, inspectorFull, inspectorPlay, inspectorClose);
  inspectorHeading.append(inspectorTitleGroup, inspectorTools);
  const inspectorMaps = element("div", "rd-inspector-maps");
  const inspectorNumbers = element("div", "rd-numeric rd-inspector-numeric");
  const inspectorRanking = element("div", "rd-ranking");
  const inspectorStatus = element("div", "rd-inspector-status");
  const inspectorMessage = element("p");
  const inspectorRetry = button("重试", "rd-button", () => load());
  inspectorStatus.setAttribute("role", "status");
  inspectorStatus.append(inspectorMessage, inspectorRetry);
  inspector.append(inspectorHeading, inspectorStatus, inspectorMaps, inspectorRanking, inspectorNumbers);
  inspector.addEventListener("close", () => {
    if (inspector.open) return;
    inspectorView = null;
    stopPlayback();
  });
  host.replaceChildren(heading, statusLine, body, inspector);
  syncPlaybackButtons();

  async function show(node, channel = 0, point, {scan = false} = {}) {
    if (!node) return;
    if (inspector.open) inspector.close();
    clearTimeout(queued);
    stopPlayback();
    const height = node.shape?.length === 3 ? node.shape[1] : 1;
    const width = node.shape?.length === 3 ? node.shape[2] : 1;
    const request = active = {
      node, channel, height, width, scan: scan && node.id === "conv1",
      y: clamp(Math.round(point?.y ?? Math.floor(height / 2)), 0, height - 1),
      x: clamp(Math.round(point?.x ?? Math.floor(width / 2)), 0, width - 1),
      sourceChannel: node.kind === "softmax" ? channel : 0,
      detail: null, flow: null, flowKey: "", sampleDirty: false, pending: false,
      selectionHint: "",
    };
    const operation = names[node.kind] ?? "算子";
    const titleName = node.name ?? operation;
    title.textContent = titleName === operation ? titleName : `${titleName} · ${operation}`;
    subtitle.textContent = descriptions[node.kind] ?? node.description ?? "";
    calculation.open = node.kind !== "conv" && node.kind !== "gap";
    diagram.replaceChildren();
    numeric.replaceChildren();
    body.hidden = true;
    host.hidden = false;
    await load();
    if (active === request && request.scan && request.detail) {
      startPlayback();
      playButton.focus({preventScroll: true});
    }
  }

  function close() {
    if (inspector.open) inspector.close();
    clearTimeout(queued);
    stopPlayback();
    serial++;
    controller?.abort();
    active = null;
    host.removeAttribute("aria-busy");
    host.hidden = true;
  }

  function syncPlaybackButtons() {
    for (const control of [playButton, inspectorPlay]) {
      control.textContent = playback ? "Ⅱ 暂停" : "▶ 播放滑窗";
      control.setAttribute("aria-pressed", String(Boolean(playback)));
    }
  }

  function togglePlayback() {
    if (playback) return stopPlayback();
    if (active.y === active.height - 1 && active.x === active.width - 1) return restartScan();
    startPlayback();
    advance(playbackStep());
  }

  function startPlayback() {
    clearKernelPoint();
    if (active.node.id === "conv1") {
      active.scan = true;
      if (active.detail) render();
    }
    playback = setInterval(() => advance(playbackStep()), 200);
    syncPlaybackButtons();
  }

  function restartScan() {
    stopPlayback();
    clearKernelPoint();
    startPlayback();
    pick(0, 0, {playing: true});
  }

  function playbackStep() {
    if (active.node.id !== "conv1") return 1;
    return scanRate.value === "row" ? active.width : Number(scanRate.value);
  }

  function toggleScanView() {
    stopPlayback();
    active.scan = !active.scan;
    render();
  }

  function stopPlayback() {
    if (!playback) return;
    clearInterval(playback);
    playback = null;
    syncPlaybackButtons();
  }

  function selectOutput(channel) {
    if (!active) return;
    const selected = clamp(channel, 0, (active.node.shape?.[0] ?? 1) - 1);
    output.set(selected);
    if (selected === active.channel) return;
    active.channel = selected;
    if (active.node.kind === "conv") active.flow = null;
    if (active.node.kind === "softmax") active.sourceChannel = selected;
    stopPlayback();
    clearTimeout(queued);
    onChannelChange(active.node, selected);
    load();
  }

  function selectSource(channel, open = false) {
    if (!active) return;
    if (open) openInspector("partial");
    else clearKernelPoint();
    pick(active.y, active.x, {sourceChannel: channel});
    if (open && !active.pending && !active.sampleDirty) renderInspector();
  }

  function pick(row, column, {hover = false, playing = false, sourceChannel = active?.sourceChannel} = {}) {
    if (!active) return;
    if (!playing) stopPlayback();
    const toFull = !playing && !hover && active.scan && (row !== active.y || column !== active.x);
    if (toFull) active.scan = false;
    const nextY = clamp(row, 0, active.height - 1);
    const nextX = clamp(column, 0, active.width - 1);
    const nextSource = clamp(sourceChannel, 0, (active.detail?.source_count ?? 1) - 1);
    source.set(nextSource);
    if (nextY === active.y && nextX === active.x && nextSource === active.sourceChannel) {
      if (!hover && active.sampleDirty) {
        clearTimeout(queued);
        load();
      }
      updateCoordinateInputs();
      if (toFull && active.detail) render();
      return;
    }
    active.y = nextY;
    active.x = nextX;
    active.sourceChannel = nextSource;
    active.sampleDirty = true;
    serial++;
    controller?.abort();
    updateCoordinateInputs();
    clearTimeout(queued);
    if (hover) queued = setTimeout(load, 75);
    else load();
  }

  function advance(increment) {
    if (!active || active.pending) return;
    const count = active.height * active.width;
    const index = active.y * active.width + active.x;
    if (index === count - 1) {
      stopPlayback();
      return;
    }
    const next = Math.min(index + increment, count - 1);
    pick(Math.floor(next / active.width), next % active.width, {playing: true});
  }

  function updateCoordinateInputs() {
    y.set(active.y);
    x.set(active.x);
  }

  function mapInteraction(surface, channel, inInspector = false) {
    const labels = {input: "输入图", kernel: "卷积核", partial: "单通道贡献", output: "输出图"};
    const operandIndex = surface.startsWith("operand-") ? Number(surface.slice(8)) : -1;
    const inputSurface = surface === "input" || surface.startsWith("operand-");
    function apply(event, hover, direction) {
      const detail = active?.detail;
      if (!detail) return;
      const {node} = active;
      const {kind, shape} = node;
      const operand = detail.branches?.[operandIndex];
      const inputTile = operand?.input ?? operand?.output ?? detail.input;
      const spatial = {y: active.y, x: active.x};
      let point = spatial;
      let kernelPoint;
      let sourceChannel = channel ?? active.sourceChannel;
      let outputChannel = active.channel;
      const pointer = !direction && (event.detail !== 0 || hover);
      const vectorOutput = surface === "output" && isVector(node);
      const vectorInput = inputSurface && isVector(node) && kind !== "gap";
      const hasSourceIndex = kind === "fc" || kind === "softmax";
      if (vectorInput || vectorOutput) {
        const tile = vectorInput ? inputTile : detail.output;
        if (!tile) return;
        const selectInput = vectorInput && hasSourceIndex;
        const length = selectInput ? detail.source_count : shape[0];
        const current = selectInput ? sourceChannel : outputChannel;
        const index = pointer ? vectorIndex(pointOnMap(event, tile), tile)
          : current + (direction ? direction[0] * tile.width + direction[1] : 0);
        const selected = clamp(index, 0, length - 1);
        if (selectInput) sourceChannel = selected;
        else outputChannel = selected;
      } else if (surface === "input" && kind === "gap") {
        const tap = active.gapPoint ?? {y: 0, x: 0};
        const next = pointer ? pointOnMap(event, detail.input) : direction ? {
          y: clamp(tap.y + direction[0], 0, detail.input.height - 1),
          x: clamp(tap.x + direction[1], 0, detail.input.width - 1),
        } : tap;
        if (hover && tap.y === next.y && tap.x === next.x && active.gapPoint) return;
        active.gapPoint = next;
        if (!inInspector) {
          openInspector(surface);
          if (direction) inspectorView.left[0].frame.focus();
        }
        if (!active.pending) renderInspector();
        return;
      } else if (pointer) {
        if (inputSurface) {
          if (!inputTile) return;
          const inputPoint = pointOnMap(event, inputTile);
          point = outputPointForInput(inputPoint, detail);
          if (!point) {
            if (!hover) {
              stopPlayback();
              const evenOnly = detail.stride?.every((stride) => stride === 2)
                && detail.padding?.every((padding) => padding === 0);
              active.selectionHint = `输入 ${coordinateLabel(inputPoint)} 未被卷积采样。${evenOnly ? "此投影只读取偶数行和偶数列。" : ""}`;
              render();
            }
            return;
          }
        } else if (surface === "kernel") {
          const kernel = detail.branches?.find((branch) => branch.channel === sourceChannel)?.kernel;
          if (kernel?.length) kernelPoint = pointOnMap(event, {height: kernel.length, width: kernel[0].length});
        } else point = pointOnMap(event, {height: active.height, width: active.width});
      } else if (direction) {
        point = {y: spatial.y + direction[0], x: spatial.x + direction[1]};
      }
      const hadHint = Boolean(active.selectionHint);
      if (!hover) {
        active.selectionHint = "";
        if (inInspector && surface !== "kernel") clearKernelPoint();
        else if (!direction && !inInspector) openInspector(surface, kernelPoint);
      }
      if (vectorOutput || (vectorInput && !hasSourceIndex)) selectOutput(outputChannel);
      else pick(point.y, point.x, {hover, sourceChannel});
      if (!active.pending && !active.sampleDirty) {
        if (hadHint && !hover) render();
        else if (!hover) renderInspector();
      }
    }
    return {
      label: `${channel == null ? "" : `通道 ${channel} · `}${labels[surface] ?? `输入分支 ${operandIndex + 1}`}，按方向键选择或确认查看计算`,
      pick(event) { apply(event, false); },
      hover(event) {
        if (!active || event.pointerType === "touch" || playback || surface === "kernel" || active.scan) return;
        if (isVector(active.node) && (surface === "output" || !["fc", "softmax"].includes(active.node.kind))) return;
        if (inInspector && inspectorView?.kernelPoint) return;
        if (inInspector || surface === "output") apply(event, true);
      },
      key(event) {
        if (!active || surface === "kernel") return;
        const step = {ArrowUp: [-1, 0], ArrowDown: [1, 0], ArrowLeft: [0, -1], ArrowRight: [0, 1]}[event.key];
        if (!step) return;
        event.preventDefault();
        apply(event, false, step);
      },
    };
  }

  function openInspector(surface = "output", kernelPoint) {
    if (!active?.detail) return;
    const kind = active.node.kind;
    const partial = kind === "conv" && surface !== "output";
    const operandsShown = showOperands(active.detail, kind);
    const symbol = operandSymbols[kind];
    const left = kind === "input" ? [] : operandsShown
      ? active.detail.branches.map((branch, index) => createMap(branchLabel(branch, index), "", null, null, null,
        mapInteraction(`operand-${index}`, null, true)))
      : [createMap("输入", "", null, null, null, mapInteraction("input", null, true))];
    const operands = element("div", "rd-inspector-operands");
    left.forEach((map, index) => {
      if (index && symbol) operands.append(element("span", "rd-symbol", symbol));
      operands.append(map.figure);
    });
    const right = createMap("输出", "", null, null, null, mapInteraction(partial ? "partial" : "output", null, true));
    const operation = element("div", "rd-inspector-operation");
    const formula = element("strong", "rd-inspector-formula");
    const patch = kind === "maxpool" ? element("div", "rd-inspector-patch") : null;
    const arrow = element("span", "rd-inspector-arrow", "→");
    const value = element("span", "rd-inspector-reading");
    arrow.setAttribute("aria-hidden", "true");
    operation.append(formula);
    if (patch) operation.append(patch);
    operation.append(arrow, value);
    inspector.dataset.kind = kind;
    inspectorMaps.classList.toggle("rd-inspector-single", !left.length);
    inspectorMaps.replaceChildren(...[left.length ? operands : null, operation, right.figure].filter(Boolean));
    inspectorNumbers.replaceChildren();
    inspectorRanking.replaceChildren();
    inspectorRanking.hidden = true;
    inspectorTitle.textContent = `${names[kind] ?? active.node.name ?? "算子"} · ${isVector(active.node) ? "向量计算" : "像素计算"}`;
    inspectorLocation.textContent = "";
    inspectorPlay.hidden = !["conv", "maxpool"].includes(kind) || active.height * active.width === 1;
    inspectorFull.hidden = active.node.id !== "conv1";
    inspectorWindow.hidden = !kernelPoint;
    inspectorView = {left, right, formula, value, arrow, operation, partial, kernelPoint, patch};
    statusInspector("正在读取所选计算…");
    if (!inspector.open) inspector.showModal();
  }

  function clearKernelPoint() {
    if (!inspectorView?.kernelPoint) return;
    const moveFocus = document.activeElement === inspectorWindow;
    inspectorView.kernelPoint = null;
    renderInspector();
    if (moveFocus) inspectorView.right.frame.focus({preventScroll: true});
  }

  function statusInspector(message, canRetry = false) {
    inspectorStatus.hidden = !message;
    inspectorMessage.textContent = message ?? "";
    inspectorRetry.hidden = !canRetry;
  }

  function renderInspector() {
    if (!inspector.open || !active?.detail || !inspectorView) return;
    const {detail, node} = active;
    const {left, right, formula, value, arrow, operation, partial, kernelPoint, patch} = inspectorView;
    const kind = node.kind;
    const branch = detail.branches?.find((item) => item.channel === detail.source_channel);
    const source = sourceName(node, detail);
    const vector = isVector(node);
    const point = vector ? vectorPoint(detail.channel, detail.output) : samplePoint(detail);
    const gapPoint = active.gapPoint;
    const outputLabel = vector ? outputName(node, detail.channel) : `C${detail.channel}`;
    const rightTile = partial ? (detail.partial ?? branch?.output ?? detail.output) : detail.output;
    const result = partial ? (branch?.contribution ?? detail.value) : detail.value;
    const location = coordinateLabel(point);
    const inputLocation = detail.window ? coordinateLabel(detail.window) : location;
    const windowed = ["conv", "maxpool"].includes(kind);
    let selectedTap = detail.winners ?? detail.winner;
    if (kernelPoint && detail.window) {
      selectedTap = {
        y: detail.window.y + kernelPoint.y * (detail.dilation?.[0] ?? 1),
        x: detail.window.x + kernelPoint.x * (detail.dilation?.[1] ?? 1),
      };
    }
    left.forEach((map, index) => {
      const operand = showOperands(detail, kind) ? detail.branches?.[index] : null;
      const tile = operand?.input ?? operand?.output ?? detail.input;
      const inputValue = operand?.contribution ?? detail.patch?.[0]?.[0];
      const caption = operand ? branchLabel(operand, index) : kind === "conv" ? `输入 ${source}` : source;
      let reading = windowed ? `窗口起点 ${inputLocation}`
        : vector ? `C${detail.channel} = ${number(inputValue)}` : `${inputLocation} = ${number(inputValue)}`;
      if (kind === "gap") {
        reading = gapPoint
          ? `输入 ${coordinateLabel(gapPoint)} = ${number(detail.patch?.[gapPoint.y]?.[gapPoint.x])} · 全图参与平均`
          : `全图 ${extent(tile)}`;
        selectedTap = gapPoint;
      } else if (kind === "fc") {
        reading = `${number(inputValue)} · ${vectorExtent(tile, detail.source_count)}`;
      } else if (kind === "softmax") {
        const logit = termValue(detail, "source logit") ?? detail.patch?.[0]?.[detail.source_channel];
        const exponential = termValue(detail, "source exponential") ?? detail.connections?.[detail.source_channel]?.contribution;
        reading = `原始分数 ${number(logit)} · 分母项 ${number(exponential)}`;
      } else if (node.id === "class_bn") {
        reading = `${className(detail.channel)} = ${number(inputValue)}`;
      } else if (kind === "channel_sum" && detail.source_point) {
        reading = `输入 ${source} · ${number(detail.patch?.[detail.source_point.y]?.[detail.source_point.x])}`;
      }
      map.caption.textContent = caption;
      map.update(tile, inputMarker(detail, node, tile, operand), tile, reading, selectedTap);
    });
    const target = partial ? `单通道贡献 ${source}` : `${kind === "input" ? "输入" : "输出"} ${outputLabel}`;
    const targetReading = vector ? vectorExtent(rightTile, node.shape?.[0] ?? 1) : location;
    right.caption.textContent = target;
    right.update(rightTile, point, detail.output, kernelPoint ? `${targetReading} · 乘积之和 ${number(result)}` : targetReading);
    right.revealThrough(active.scan ? point : null, detail.output);
    if (patch && detail.patch?.length) {
      patch.replaceChildren(numericGrid("窗口内像素", detail.patch, {winners: windowWinners(detail), scale: detail.input?.scale}));
    }
    inspectorLocation.textContent = active.selectionHint || `${left.length ? "输出" : "输入"} ${vector ? outputLabel : location}${kind === "conv" ? ` · 输入 ${source}` : ""}`;
    operation.classList.toggle("rd-inspector-tap", Boolean(kernelPoint));
    inspectorWindow.hidden = !kernelPoint;
    arrow.textContent = kernelPoint || (showOperands(detail, kind) && operandSymbols[kind]) ? "=" : "→";
    if (kernelPoint) {
      const inputValue = detail.patch?.[kernelPoint.y]?.[kernelPoint.x];
      const weight = detail.kernel?.[kernelPoint.y]?.[kernelPoint.x];
      const product = detail.products?.[kernelPoint.y]?.[kernelPoint.x] ?? inputValue * weight;
      formula.textContent = `核内 ${coordinateLabel(kernelPoint)} 的单项乘积\n${number(inputValue)} × ${number(weight)}`;
      value.textContent = number(product);
      value.title = String(product);
    } else {
      const sourceValue = detail.patch?.[0]?.[0];
      const kernelSize = `${detail.kernel?.length ?? 0} × ${detail.kernel?.[0]?.length ?? 0}`;
      const statements = {
        conv: partial ? `Σ（${kernelSize} 个乘积）` : `Σ ${detail.source_count} 个通道`,
        maxpool: `max(${detail.patch?.length ?? 0} × ${detail.patch?.[0]?.length ?? 0} 窗口)`,
        relu: `max(0, ${number(sourceValue)})`,
        add: centeredEquation(detail, kind),
        gap: `Σ 全图输入 ÷ ${number(termValue(detail, "sample count"))}`,
        fc: `Σ ${detail.source_count} 项特征 × 权重${detail.has_bias === false ? "" : " + 偏置"}`,
        softmax: `${outputLabel}的分子\n÷ 所有类别指数之和`,
        spatial_add: centeredEquation(detail, kind),
        multiply: centeredEquation(detail, kind),
        head_sum: centeredEquation(detail, kind),
        logsoftmax: centeredEquation(detail, kind),
        channel_sum: `Σ ${detail.source_count} 个同位置输入值`,
      };
      formula.textContent = statements[kind] ?? ops[kind] ?? names[kind] ?? "输出";
      value.textContent = number(result);
      value.title = String(result);
    }
    const previousScroll = inspectorNumbers.querySelector(".rd-grids")?.scrollLeft ?? 0;
    numericDetails(inspectorNumbers, detail, kind, {kernelPoint, gapPoint, showWindow: !patch});
    const grid = inspectorNumbers.querySelector(".rd-grids");
    if (grid) grid.scrollLeft = previousScroll;
    renderRanking(inspectorRanking, detail);
    statusInspector();
  }

  function renderRanking(container, detail) {
    const {kind} = active.node;
    const entries = ["conv", "fc", "channel_sum"].includes(kind) ? detail.connections : null;
    container.hidden = !entries?.length;
    if (container.hidden) {
      container.replaceChildren();
      return;
    }
    const top = [...entries].sort((left, right) =>
      Math.abs(right.contribution) - Math.abs(left.contribution) || left.channel - right.channel).slice(0, 5);
    const focused = container.contains(document.activeElement) ? document.activeElement.dataset.channel : null;
    const label = element("span", "rd-ranking-label", `贡献绝对值前 ${top.length} ${kind === "fc" ? "项特征" : "个通道"}`);
    const controls = top.map(({channel, contribution}) => {
      const item = button(`${kind === "fc" ? `特征 ${channel}` : channelLabel(detail, channel)} ${number(contribution)}`,
        "rd-ranking-item", () => selectSource(channel, container !== inspectorRanking));
      item.dataset.channel = String(channel);
      item.title = String(contribution);
      item.setAttribute("aria-pressed", String(channel === detail.source_channel));
      return item;
    });
    container.replaceChildren(label, ...controls);
    if (focused != null) controls.find((control) => control.dataset.channel === focused)?.focus({preventScroll: true});
  }

  async function load() {
    const request = active;
    if (!request) return;
    const key = ++serial;
    controller?.abort();
    controller = new AbortController();
    const {node, channel, y: row, x: column, sourceChannel} = request;
    const previous = request.detail;
    const cached = node.kind === "conv" && previous?.channel === channel
      && previous.source_channel === sourceChannel && previous.input && previous.output ? previous : null;
    request.sampleDirty = false;
    request.pending = true;
    if (!request.detail) {
      statusLine.hidden = false;
      status.textContent = "正在读取本层的实际计算…";
      retry.hidden = true;
    }
    if (inspector.open) inspector.setAttribute("aria-busy", "true");
    host.setAttribute("aria-busy", "true");
    try {
      const signal = controller.signal;
      const [detail, gapContext] = await Promise.all([
        fetchDetail(node.id, {channel, y: row, x: column,
          source_channel: selectableSources.has(node.kind) ? sourceChannel : undefined,
          maps: cached ? 0 : undefined}, signal),
        node.kind === "gap" && request.gapContext === undefined
          ? loadGapContext?.(node, signal) ?? null : request.gapContext,
      ]);
      if (serial !== key || active !== request) return;
      if (cached && !detail.input) {
        const maps = new Map(cached.branches.map((branch) => [branch.channel, branch]));
        Object.assign(detail, {input: cached.input, output: cached.output, partial: cached.partial, partial_scale: cached.partial_scale});
        detail.branches.forEach((branch) => {
          const previousBranch = maps.get(branch.channel);
          branch.input = previousBranch?.input;
          branch.output = previousBranch?.output;
        });
      }
      request.detail = detail;
      request.gapContext = gapContext;
      render();
      statusLine.hidden = true;
      body.hidden = false;
    } catch (error) {
      if (serial !== key || active !== request) return;
      stopPlayback();
      statusLine.hidden = false;
      status.textContent = error?.message || "暂时无法读取本层计算。";
      retry.hidden = false;
      if (inspector.open) statusInspector(status.textContent, true);
    } finally {
      if (serial === key && active === request) {
        host.removeAttribute("aria-busy");
        inspector.removeAttribute("aria-busy");
        request.pending = false;
      }
    }
  }

  function render() {
    const {node, detail} = active;
    const spatial = active.height * active.width > 1;
    const sliding = ["conv", "maxpool"].includes(node.kind);
    const pickSource = selectableSources.has(node.kind) && node.kind !== "softmax";
    const outputLabel = isClassOutput(node) ? "类别索引" : node.kind === "input" ? "RGB 通道"
      : isVector(node) && node.kind !== "gap" ? "输出特征索引" : "输出通道";
    output.field.firstChild.textContent = outputLabel;
    output.input.max = (node.shape?.[0] ?? 1) - 1;
    output.input.setAttribute("aria-label", `${outputLabel}，范围 0 至 ${output.input.max}`);
    output.set(detail.channel);
    output.field.hidden = Number(output.input.max) === 0;
    source.field.hidden = !pickSource;
    const sourceLabel = node.kind === "fc" ? "输入特征" : "输入通道";
    source.field.firstChild.textContent = sourceLabel;
    source.input.setAttribute("aria-label", `${sourceLabel}，范围 0 至 ${(detail.source_count ?? 1) - 1}`);
    source.input.max = (detail.source_count ?? 1) - 1;
    source.set(detail.source_channel ?? 0);
    y.field.hidden = !spatial;
    y.input.max = active.height - 1;
    x.field.hidden = !spatial;
    x.input.max = active.width - 1;
    playButton.hidden = !sliding || !spatial;
    scanControls.hidden = node.id !== "conv1";
    if (!scanControls.hidden) {
      const {window, stride, padding} = detail;
      scanGeometry.textContent = `窗口 ${window.height} × ${window.width} · 步幅 ${stride.join(" × ")} · 补零（纵 / 横） ${padding.join(" / ")}`;
      const count = active.width * active.height;
      const index = vectorIndex(samplePoint(detail), detail.output);
      scanPosition.textContent = `输入窗口起点 ${coordinateLabel(window)} → 输出 ${coordinateLabel(samplePoint(detail))} · ${index + 1} / ${count}`;
      seek.max = String(count - 1);
      seek.value = String(index);
      seek.setAttribute("aria-valuetext", `输出 ${coordinateLabel(samplePoint(detail))}`);
      step.disabled = index === count - 1;
      for (const control of [full, inspectorFull]) control.textContent = active.scan ? "显示完整图" : "显示扫描进度";
    }
    controlsHint.hidden = !spatial && !isVector(node);
    controlsHint.textContent = active.selectionHint || (isVector(node)
      ? "点击向量格选择索引，也可以用方向键。"
      : "点击图中的像素查看计算，或用方向键选点。");
    controlsHint.setAttribute("role", "status");
    tools.hidden = !spatial && !pickSource && output.field.hidden;
    updateCoordinateInputs();
    const key = node.kind === "conv" ? orderedBranches(detail).map((branch) => branch.channel).join(",") : node.kind;
    if (!active.flow || active.flowKey !== key) {
      const oldFrame = document.activeElement?.classList.contains("rd-map-frame");
      const explain = () => {
        openInspector();
        if (!active.pending && !active.sampleDirty) renderInspector();
      };
      let flow;
      if (node.kind === "gap" && active.gapContext) {
        flow = gapFlow(detail, active.gapContext, selectOutput, explain, onLinearOpen);
      } else if (node.kind === "conv" && detail.branches?.length) {
        flow = convFlow(detail, mapInteraction, selectSource, explain);
      } else {
        flow = pointFlow(detail, node, mapInteraction, explain, outputName, sourceName);
      }
      diagram.replaceChildren(flow.container, ...[flow.caption, flow.hint].filter(Boolean));
      active.flow = flow;
      active.flowKey = key;
      if (oldFrame && host.contains(document.activeElement) === false) {
        diagram.querySelector(".rd-conv-sum .rd-map-frame")?.focus({preventScroll: true});
      }
    }
    active.flow.update(detail, active.scan);
    const location = samplePoint(detail);
    summary.textContent = isVector(node) ? `向量计算 · ${outputName(node, detail.channel)}`
      : `逐点计算 · 输出 ${coordinateLabel(location)}`;
    renderRanking(ranking, detail);
    if (calculation.open) renderNumeric();
    renderInspector();
  }

  function renderNumeric() {
    const scroll = numeric.querySelector(".rd-grids")?.scrollLeft ?? 0;
    numericDetails(numeric, active.detail, active.node.kind);
    const grid = numeric.querySelector(".rd-grids");
    if (grid) grid.scrollLeft = scroll;
  }

  return {show, close};
}
