import test from "node:test";
import assert from "node:assert/strict";

import {drawHeatmap, number, outputPointForInput, vectorIndex, vectorPoint} from "../web/explainer/static/explainer-detail.js";

test("stride-2 projection does not remap an input pixel skipped by the kernel", () => {
  const projection = {window:{height:1, width:1}, padding:[0, 0], stride:[2, 2]};
  for (const [y, x] of [[1, 1], [2, 3], [3, 2]]) {
    assert.equal(outputPointForInput({y, x}, projection), null);
  }
  assert.deepEqual(outputPointForInput({y:6, x:10}, projection), {y:3, x:5});
});

test("classification and feature grids round-trip their one-dimensional indices", () => {
  for (const [tile, index] of [[{width:32, height:16}, 123], [{width:7, height:1}, 3]]) {
    assert.equal(vectorIndex(vectorPoint(index, tile), tile), index);
  }
});

test("small activation values retain significant digits across notation changes", () => {
  for (const value of [0.000149, 0.0000999, -0.0000123456, -2.7271745205]) {
    assert.ok(Math.abs(Number(number(value)) - value) <= Math.abs(value) * 1e-8, number(value));
  }
});

test("raw RGB preview grayscale encodes exact endpoints", () => {
  let rendered;
  const canvas = {getContext: () => ({
    createImageData: (w, h) => ({data:new Uint8ClampedArray(w * h * 4)}),
    putImageData: (image) => { rendered = [...image.data]; },
  })};
  drawHeatmap(canvas, {width:2, height:1, pixels:new Uint8Array([0, 255]), palette:"gray"});
  assert.deepEqual(rendered, [0, 0, 0, 255, 255, 255, 255, 255]);
});
