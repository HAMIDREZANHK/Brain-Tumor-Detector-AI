import * as ort from 'onnxruntime-web';
import { CLASS_NAMES_FA } from '../i18n/fa';

// Configure WASM paths using absolute origin URL so dynamic import never doubles /assets/assets/
ort.env.wasm.numThreads = 1;
ort.env.wasm.simd = true;
ort.env.wasm.wasmPaths = new URL('./assets/', window.location.href).href;

declare global {
  interface Window {
    electronAPI?: {
      loadModelBytes: () => Promise<Uint8Array>;
      saveReportPng: (dataUrl: string, defaultName: string) => Promise<string | null>;
      platform: string;
    };
  }
}

export interface RawInferenceResult {
  origWidth: number;
  origHeight: number;
  origDataUrl: string;
  origImageData: ImageData;
  probMap: Float32Array; // length = origWidth * origHeight, values in [0, 1]
  clsProbs: [number, number, number, number];
  predClsId: number;
  elapsedMs: number;
}

export interface RenderedVisuals {
  hasTumor: boolean;
  tumorClsId: number;
  tumorClsNameFa: string;
  areaPx: number;
  areaPct: number;
  maxProb: number;
  bbox: [number, number, number, number] | null;
  overlayDataUrl: string;
  heatmapDataUrl: string;
}

function sigmoid(x: number): number {
  const c = Math.max(-40, Math.min(40, x));
  return 1 / (1 + Math.exp(-c));
}

function softmax4(logits: Float32Array | number[]): [number, number, number, number] {
  const m = Math.max(logits[0], logits[1], logits[2], logits[3]);
  const e0 = Math.exp(logits[0] - m);
  const e1 = Math.exp(logits[1] - m);
  const e2 = Math.exp(logits[2] - m);
  const e3 = Math.exp(logits[3] - m);
  const s = e0 + e1 + e2 + e3;
  return [e0 / s, e1 / s, e2 / s, e3 / s];
}

function bilinearResizeFloat(
  src: Float32Array,
  srcW: number,
  srcH: number,
  dstW: number,
  dstH: number
): Float32Array {
  if (srcW === dstW && srcH === dstH) return new Float32Array(src);
  const dst = new Float32Array(dstW * dstH);
  const scaleX = srcW / dstW;
  const scaleY = srcH / dstH;

  for (let y = 0; y < dstH; y++) {
    const fy = (y + 0.5) * scaleY - 0.5;
    const y0 = Math.max(0, Math.min(srcH - 1, Math.floor(fy)));
    const y1 = Math.max(0, Math.min(srcH - 1, y0 + 1));
    const dy = Math.max(0, Math.min(1, fy - y0));

    for (let x = 0; x < dstW; x++) {
      const fx = (x + 0.5) * scaleX - 0.5;
      const x0 = Math.max(0, Math.min(srcW - 1, Math.floor(fx)));
      const x1 = Math.max(0, Math.min(srcW - 1, x0 + 1));
      const dx = Math.max(0, Math.min(1, fx - x0));

      const v00 = src[y0 * srcW + x0];
      const v10 = src[y0 * srcW + x1];
      const v01 = src[y1 * srcW + x0];
      const v11 = src[y1 * srcW + x1];
      const top = v00 * (1 - dx) + v10 * dx;
      const bot = v01 * (1 - dx) + v11 * dx;
      dst[y * dstW + x] = Math.max(0, Math.min(1, top * (1 - dy) + bot * dy));
    }
  }
  return dst;
}

function colormapRGB(v: number): [number, number, number] {
  const c = Math.max(0, Math.min(1, v));
  let r = c < 0.5 ? c * 0.4 : (c - 0.5) * 2.0 * 0.8 + 0.2;
  let g = c < 0.5 ? c * 1.6 : (1.0 - c) * 1.6;
  let b = c < 0.4 ? 0.12 + c * 1.2 : Math.max(0, 0.6 - (c - 0.4) * 1.0);
  const high = Math.max(0, Math.min(1, (c - 0.5) * 2.0));
  r = Math.max(0, Math.min(1, r + high * 0.75));
  g = Math.max(0, Math.min(1, g * (1 - high * 0.45) + high * 0.25));
  b = Math.max(0, Math.min(1, b * (1 - high * 0.85)));
  return [Math.round(r * 255), Math.round(g * 255), Math.round(b * 255)];
}

export class BrainTumorOnnxEngine {
  private session: ort.InferenceSession | null = null;
  private inputName = 'image';

  async load(): Promise<void> {
    if (this.session) return;

    let modelBytes: Uint8Array;
    if (window.electronAPI?.loadModelBytes) {
      modelBytes = await window.electronAPI.loadModelBytes();
    } else {
      const resp = await fetch('./models/resnet34_transunet.onnx');
      if (!resp.ok) {
        throw new Error(`خطا در دانلود مدل ONNX (کد ${resp.status})`);
      }
      modelBytes = new Uint8Array(await resp.arrayBuffer());
    }

    this.session = await ort.InferenceSession.create(modelBytes, {
      executionProviders: ['wasm'],
      graphOptimizationLevel: 'all',
    });
    this.inputName = this.session.inputNames[0] || 'image';
  }

  async predictFromUrl(imageUrl: string, useTta: boolean): Promise<RawInferenceResult> {
    if (!this.session) {
      await this.load();
    }
    const t0 = performance.now();

    const img = await new Promise<HTMLImageElement>((resolve, reject) => {
      const el = new Image();
      el.crossOrigin = 'anonymous';
      el.onload = () => resolve(el);
      el.onerror = () => reject(new Error('امکان بارگذاری تصویر وجود ندارد.'));
      el.src = imageUrl;
    });

    const origW = img.naturalWidth || img.width;
    const origH = img.naturalHeight || img.height;

    const origCanvas = document.createElement('canvas');
    origCanvas.width = origW;
    origCanvas.height = origH;
    const origCtx = origCanvas.getContext('2d')!;
    origCtx.drawImage(img, 0, 0, origW, origH);
    const origImageData = origCtx.getImageData(0, 0, origW, origH);
    const origDataUrl = origCanvas.toDataURL('image/png');

    // Resize to 256x256
    const sz = 256;
    const resCanvas = document.createElement('canvas');
    resCanvas.width = sz;
    resCanvas.height = sz;
    const resCtx = resCanvas.getContext('2d')!;
    resCtx.imageSmoothingEnabled = true;
    resCtx.imageSmoothingQuality = 'high';
    resCtx.drawImage(img, 0, 0, sz, sz);
    const rgba = resCtx.getImageData(0, 0, sz, sz).data;

    // CHW float32 [0, 1]
    const nPix = sz * sz;
    const inputData = new Float32Array(3 * nPix);
    for (let i = 0; i < nPix; i++) {
      inputData[i] = rgba[i * 4] / 255.0;
      inputData[nPix + i] = rgba[i * 4 + 1] / 255.0;
      inputData[2 * nPix + i] = rgba[i * 4 + 2] / 255.0;
    }

    const tensor = new ort.Tensor('float32', inputData, [1, 3, sz, sz]);
    const outputs = await this.session!.run({ [this.inputName]: tensor });
    const maskLogits = outputs['mask_logits'].data as Float32Array;
    const clsLogits = Array.from(outputs['cls_logits'].data as Float32Array);

    const prob256 = new Float32Array(nPix);
    for (let i = 0; i < nPix; i++) {
      prob256[i] = sigmoid(maskLogits[i]);
    }

    if (useTta) {
      const flipData = new Float32Array(3 * nPix);
      for (let c = 0; c < 3; c++) {
        const cOff = c * nPix;
        for (let y = 0; y < sz; y++) {
          const rOff = cOff + y * sz;
          for (let x = 0; x < sz; x++) {
            flipData[rOff + x] = inputData[rOff + (sz - 1 - x)];
          }
        }
      }
      const flipTensor = new ort.Tensor('float32', flipData, [1, 3, sz, sz]);
      const flipOut = await this.session!.run({ [this.inputName]: flipTensor });
      const fMask = flipOut['mask_logits'].data as Float32Array;
      const fCls = flipOut['cls_logits'].data as Float32Array;

      for (let y = 0; y < sz; y++) {
        const row = y * sz;
        for (let x = 0; x < sz; x++) {
          const pFlip = sigmoid(fMask[row + (sz - 1 - x)]);
          prob256[row + x] = 0.5 * (prob256[row + x] + pFlip);
        }
      }
      for (let k = 0; k < 4; k++) {
        clsLogits[k] = 0.5 * (clsLogits[k] + fCls[k]);
      }
    }

    const clsProbs = softmax4(clsLogits);
    let predClsId = 0;
    for (let k = 1; k < 4; k++) {
      if (clsProbs[k] > clsProbs[predClsId]) predClsId = k;
    }

    const probMap = bilinearResizeFloat(prob256, sz, sz, origW, origH);
    const elapsedMs = performance.now() - t0;

    return {
      origWidth: origW,
      origHeight: origH,
      origDataUrl,
      origImageData,
      probMap,
      clsProbs,
      predClsId,
      elapsedMs,
    };
  }
}

export function renderVisuals(
  res: RawInferenceResult,
  threshold: number,
  overlayOpacity: number
): RenderedVisuals {
  const { origWidth: w, origHeight: h, origImageData, probMap, clsProbs, predClsId } = res;
  const total = w * h;
  const mask = new Uint8Array(total);
  let areaPx = 0;
  let maxProb = 0;

  for (let i = 0; i < total; i++) {
    const p = probMap[i];
    if (p > maxProb) maxProb = p;
    if (p >= threshold) {
      mask[i] = 1;
      areaPx++;
    }
  }

  const areaPct = total > 0 ? (areaPx / total) * 100 : 0;
  const minPixels = Math.max(15, Math.round(15 * (total / (256 * 256))));
  const hasTumor = areaPx > minPixels;

  // Build overlay & heatmap ImageData
  const ovCanvas = document.createElement('canvas');
  ovCanvas.width = w;
  ovCanvas.height = h;
  const ovCtx = ovCanvas.getContext('2d')!;
  const ovData = new ImageData(new Uint8ClampedArray(origImageData.data), w, h);

  const hmCanvas = document.createElement('canvas');
  hmCanvas.width = w;
  hmCanvas.height = h;
  const hmCtx = hmCanvas.getContext('2d')!;
  const hmData = hmCtx.createImageData(w, h);

  let minX = w, minY = h, maxX = 0, maxY = 0;

  for (let y = 0; y < h; y++) {
    for (let x = 0; x < w; x++) {
      const idx = y * w + x;
      const p = probMap[idx];
      const [hr, hg, hb] = colormapRGB(p);
      hmData.data[idx * 4] = hr;
      hmData.data[idx * 4 + 1] = hg;
      hmData.data[idx * 4 + 2] = hb;
      hmData.data[idx * 4 + 3] = 255;

      if (hasTumor && mask[idx] === 1) {
        if (x < minX) minX = x;
        if (x > maxX) maxX = x;
        if (y < minY) minY = y;
        if (y > maxY) maxY = y;

        // Check boundary (contour)
        const isEdge =
          x <= 1 || x >= w - 2 || y <= 1 || y >= h - 2 ||
          mask[idx - 1] === 0 || mask[idx + 1] === 0 ||
          mask[idx - w] === 0 || mask[idx + w] === 0;

        if (isEdge) {
          ovData.data[idx * 4] = 0;
          ovData.data[idx * 4 + 1] = 245;
          ovData.data[idx * 4 + 2] = 255;
        } else {
          const a = Math.max(0.15, Math.min(0.85, overlayOpacity));
          ovData.data[idx * 4] = Math.round(ovData.data[idx * 4] * (1 - a) + 255 * a);
          ovData.data[idx * 4 + 1] = Math.round(ovData.data[idx * 4 + 1] * (1 - a) + 56 * a);
          ovData.data[idx * 4 + 2] = Math.round(ovData.data[idx * 4 + 2] * (1 - a) + 72 * a);
        }
      }
    }
  }

  ovCtx.putImageData(ovData, 0, 0);
  hmCtx.putImageData(hmData, 0, 0);

  let bbox: [number, number, number, number] | null = null;
  if (hasTumor && maxX >= minX && maxY >= minY) {
    const pad = Math.max(3, Math.round(Math.min(w, h) * 0.015));
    const x1 = Math.max(0, minX - pad);
    const y1 = Math.max(0, minY - pad);
    const x2 = Math.min(w - 1, maxX + pad);
    const y2 = Math.min(h - 1, maxY + pad);
    bbox = [x1, y1, x2, y2];

    ovCtx.strokeStyle = '#facc15';
    ovCtx.lineWidth = Math.max(2, Math.round(Math.min(w, h) / 180));
    ovCtx.strokeRect(x1, y1, x2 - x1, y2 - y1);
  }

  let tumorClsId = predClsId;
  if (hasTumor && predClsId === 0) {
    let best = 1;
    if (clsProbs[2] > clsProbs[best]) best = 2;
    if (clsProbs[3] > clsProbs[best]) best = 3;
    tumorClsId = best;
  } else if (!hasTumor && clsProbs[0] >= 0.35) {
    tumorClsId = 0;
  }

  return {
    hasTumor,
    tumorClsId,
    tumorClsNameFa: CLASS_NAMES_FA[tumorClsId],
    areaPx,
    areaPct,
    maxProb,
    bbox,
    overlayDataUrl: ovCanvas.toDataURL('image/png'),
    heatmapDataUrl: hmCanvas.toDataURL('image/png'),
  };
}

export async function buildCompositeReportDataUrl(
  origUrl: string,
  overlayUrl: string,
  heatmapUrl: string
): Promise<string> {
  const loadImg = (src: string) =>
    new Promise<HTMLImageElement>((res, rej) => {
      const i = new Image();
      i.onload = () => res(i);
      i.onerror = rej;
      i.src = src;
    });
  const [i1, i2, i3] = await Promise.all([loadImg(origUrl), loadImg(overlayUrl), loadImg(heatmapUrl)]);
  const w = i1.width;
  const h = i1.height;
  const gap = 16;
  const canvas = document.createElement('canvas');
  canvas.width = w * 3 + gap * 4;
  canvas.height = h + gap * 2;
  const ctx = canvas.getContext('2d')!;
  ctx.fillStyle = '#070d19';
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(i1, gap, gap, w, h);
  ctx.drawImage(i2, w + gap * 2, gap, w, h);
  ctx.drawImage(i3, w * 2 + gap * 3, gap, w, h);
  return canvas.toDataURL('image/png');
}
