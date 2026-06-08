/**
 * Render six charts from runs/latest/summary.json to results/figures/*.png.
 *
 * Charts are built as hand-written SVG (no native chart dependency) and
 * rasterised to PNG with sharp. Palette "Sterile Mint" is unique to this repo.
 */

import { mkdirSync, readFileSync } from "node:fs";
import { join } from "node:path";

import sharp from "sharp";

import { KS, type RetrievalResult } from "../types.js";

const COLORS = ["#1B998B", "#2D3047", "#FF9B71", "#E84855", "#3185FC", "#BFD7EA"];
const BG = "#FBFEFC";
const GRID = "#D6E8E0";
const TEXT = "#2D3047";
const W = 760;
const H = 470;
const PAD = 70;

function frame(title: string, body: string): string {
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}" font-family="Helvetica,Arial">
  <rect width="${W}" height="${H}" fill="${BG}"/>
  <text x="${W / 2}" y="34" font-size="20" font-weight="bold" fill="${TEXT}" text-anchor="middle">${title}</text>
  ${body}</svg>`;
}

function axes(maxY: number, labels: string[]): { body: string; xOf: (i: number) => number; yOf: (v: number) => number } {
  const plotW = W - 2 * PAD;
  const plotH = H - 2 * PAD;
  const xOf = (i: number): number => PAD + (plotW * (i + 0.5)) / labels.length;
  const yOf = (v: number): number => H - PAD - (plotH * v) / maxY;
  let body = `<line x1="${PAD}" y1="${H - PAD}" x2="${W - PAD}" y2="${H - PAD}" stroke="${TEXT}"/>
  <line x1="${PAD}" y1="${PAD}" x2="${PAD}" y2="${H - PAD}" stroke="${TEXT}"/>`;
  for (let g = 0; g <= 5; g++) {
    const v = (maxY * g) / 5;
    const y = yOf(v);
    body += `<line x1="${PAD}" y1="${y}" x2="${W - PAD}" y2="${y}" stroke="${GRID}"/>
    <text x="${PAD - 8}" y="${y + 4}" font-size="11" fill="${TEXT}" text-anchor="end">${v.toFixed(2)}</text>`;
  }
  labels.forEach((l, i) => {
    body += `<text x="${xOf(i)}" y="${H - PAD + 18}" font-size="11" fill="${TEXT}" text-anchor="middle">${l}</text>`;
  });
  return { body, xOf, yOf };
}

function barChart(title: string, names: string[], values: number[]): string {
  const maxY = Math.max(...values, 0.01) * 1.15;
  const { body, xOf, yOf } = axes(maxY, names);
  const bw = (W - 2 * PAD) / names.length / 2;
  let bars = body;
  values.forEach((v, i) => {
    const x = xOf(i) - bw / 2;
    bars += `<rect x="${x}" y="${yOf(v)}" width="${bw}" height="${H - PAD - yOf(v)}" fill="${COLORS[i % COLORS.length]}"/>
    <text x="${xOf(i)}" y="${yOf(v) - 6}" font-size="11" fill="${TEXT}" text-anchor="middle">${v.toFixed(3)}</text>`;
  });
  return frame(title, bars);
}

function lineChart(title: string, ks: number[], series: { name: string; values: number[] }[]): string {
  const maxY = 1.05;
  const { body, xOf, yOf } = axes(maxY, ks.map(String));
  let lines = body;
  series.forEach((s, si) => {
    const pts = s.values.map((v, i) => `${xOf(i)},${yOf(v)}`).join(" ");
    lines += `<polyline points="${pts}" fill="none" stroke="${COLORS[si % COLORS.length]}" stroke-width="2.5"/>`;
    s.values.forEach((v, i) => {
      lines += `<circle cx="${xOf(i)}" cy="${yOf(v)}" r="3.5" fill="${COLORS[si % COLORS.length]}"/>`;
    });
    lines += `<text x="${W - PAD - 4}" y="${28 + si * 18}" font-size="12" fill="${COLORS[si % COLORS.length]}" text-anchor="end">${s.name}</text>`;
  });
  return frame(title, lines);
}

function scatterChart(title: string, pts: { name: string; x: number; y: number }[]): string {
  const maxX = Math.max(...pts.map((p) => p.x)) * 1.2;
  const plotW = W - 2 * PAD;
  const plotH = H - 2 * PAD;
  const xOf = (v: number): number => PAD + (plotW * v) / maxX;
  const yOf = (v: number): number => H - PAD - plotH * v;
  let body = `<line x1="${PAD}" y1="${H - PAD}" x2="${W - PAD}" y2="${H - PAD}" stroke="${TEXT}"/>
  <line x1="${PAD}" y1="${PAD}" x2="${PAD}" y2="${H - PAD}" stroke="${TEXT}"/>
  <text x="${W / 2}" y="${H - 20}" font-size="12" fill="${TEXT}" text-anchor="middle">latency (ms/query)</text>`;
  pts.forEach((p, i) => {
    body += `<circle cx="${xOf(p.x)}" cy="${yOf(p.y)}" r="9" fill="${COLORS[i % COLORS.length]}"/>
    <text x="${xOf(p.x)}" y="${yOf(p.y) - 12}" font-size="11" fill="${TEXT}" text-anchor="middle">${p.name}</text>`;
  });
  return frame(title, body);
}

export async function renderAll(summaryPath: string, outDir: string): Promise<void> {
  const summary = JSON.parse(readFileSync(summaryPath, "utf8")) as { results: RetrievalResult[] };
  const results = summary.results;
  const names = results.map((r) => r.retriever);
  mkdirSync(outDir, { recursive: true });

  const svgs = [
    lineChart(
      "Recall@k by retriever",
      [...KS],
      results.map((r) => ({ name: r.retriever, values: KS.map((k) => r.recallAtK[k] ?? 0) })),
    ),
    barChart("Ranking quality (NDCG@10)", names, results.map((r) => r.ndcgAt10)),
    barChart("Mean reciprocal rank", names, results.map((r) => r.mrr)),
    barChart("Hit@1 (exact function found)", names, results.map((r) => r.hitAt1)),
    scatterChart("Quality vs latency", results.map((r) => ({ name: r.retriever, x: r.latencyMsPerQuery, y: r.mrr }))),
    barChart("Context precision@10", names, results.map((r) => r.contextPrecision)),
  ];
  for (let i = 0; i < svgs.length; i++) {
    await sharp(Buffer.from(svgs[i]!)).png().toFile(join(outDir, `chart_${i + 1}.png`));
  }
}

if (import.meta.url === `file://${process.argv[1]}`) {
  await renderAll("runs/latest/summary.json", "results/figures");
  console.log("rendered 6 charts");
}
