import React, { useState, useEffect, useRef, useCallback, useMemo } from 'react';
import * as THREE from 'three';
import {
  Upload,
  Sliders,
  Download,
  Maximize2,
  Minimize2,
  RefreshCw,
  Cloud,
  Layers,
  Eye,
  Compass,
  Aperture as ApertureIcon,
  X,
  Check,
  Sparkles,
  Image as ImageIcon,
  ChevronRight,
  ChevronLeft,
  Info
} from 'lucide-react';

/**
 * ============================================================================
 * CLOUDRESTORE — OPTICAL INSTRUMENT & TERRAIN RECONSTRUCTION ENGINE
 * ============================================================================
 * Color Palette Foundation:
 * #7400B8 (Deep Ultraviolet)
 * #6930C3 (Royal Indigo)
 * #5E60CE (Iris Violet)
 * #5390D9 (Cobalt Sky)
 * #4EA8DE (Cerulean)
 * #48BFE3 (Cyan Horizon)
 * #56CFE1 (Aqua Refraction)
 * #64DFDF (Turquoise Glow)
 * #72EFDD (Mint Spectrum)
 * #80FFDB (Luminous Phosphor)
 */

const PALETTE = {
  ultraviolet: '#7400B8',
  indigo: '#6930C3',
  iris: '#5E60CE',
  cobalt: '#5390D9',
  cerulean: '#4EA8DE',
  cyan: '#48BFE3',
  aqua: '#56CFE1',
  turquoise: '#64DFDF',
  mint: '#72EFDD',
  phosphor: '#80FFDB',
};

// ============================================================================
// 1. CLEAN API INTEGRATION LAYER (READY FOR PYTHON / TENSORFLOW / KERAS)
// ============================================================================
class CloudRestoreClient {
  constructor(config = {}) {
    this.endpoint = config.endpoint || '/api/v1/reconstruct';
    this.modelType = config.modelType || 'pix2pix'; // 'unet' | 'autoencoder' | 'pix2pix'
    this.demoMode = config.demoMode !== undefined ? config.demoMode : true;
  }

  /**
   * Prepares a 64x64x4 RGBA Tensor payload (RGB + Cloud Opacity Mask Channel)
   * matching the TensorFlow/Keras input signature, while preserving high-res display buffers.
   */
  async prepareTensorPayload(imageDataUrl, maskDataUrl = null, syntheticCloudLevel = 0) {
    return new Promise((resolve) => {
      const img = new Image();
      img.crossOrigin = 'Anonymous';
      img.onload = () => {
        // High-res buffer for visual instrument inspection (512x512)
        const hiResSize = 512;
        const canvas = document.createElement('canvas');
        canvas.width = hiResSize;
        canvas.height = hiResSize;
        const ctx = canvas.getContext('2d');
        ctx.drawImage(img, 0, 0, hiResSize, hiResSize);
        const hiResData = ctx.getImageData(0, 0, hiResSize, hiResSize);

        // 64x64 Tensor buffer for Keras backend contract
        const tensorSize = 64;
        const tCanvas = document.createElement('canvas');
        tCanvas.width = tensorSize;
        tCanvas.height = tensorSize;
        const tCtx = tCanvas.getContext('2d');
        tCtx.drawImage(img, 0, 0, tensorSize, tensorSize);
        const tensorData = tCtx.getImageData(0, 0, tensorSize, tensorSize);

        // Extract or compute cloud opacity mask channel
        const maskCanvas = document.createElement('canvas');
        maskCanvas.width = hiResSize;
        maskCanvas.height = hiResSize;
        const mCtx = maskCanvas.getContext('2d');

        if (maskDataUrl) {
          const mImg = new Image();
          mImg.crossOrigin = 'Anonymous';
          mImg.onload = () => {
            mCtx.drawImage(mImg, 0, 0, hiResSize, hiResSize);
            const maskPixels = mCtx.getImageData(0, 0, hiResSize, hiResSize);
            resolve({ hiResData, tensorData, maskPixels, width: hiResSize, height: hiResSize });
          };
          mImg.src = maskDataUrl;
        } else {
          // Estimate luminance-based cloud opacity mask + optional synthetic cloud simulator
          const maskPixels = mCtx.createImageData(hiResSize, hiResSize);
          const d = hiResData.data;
          const md = maskPixels.data;
          for (let i = 0; i < d.length; i += 4) {
            const r = d[i], g = d[i + 1], b = d[i + 2];
            const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
            const sat = (Math.max(r, g, b) - Math.min(r, g, b)) / (Math.max(r, g, b) + 1e-5);
            // Clouds have high luminance and low saturation
            const cloudProb = Math.max(0, Math.min(1, (lum - 0.58) * 2.6 * (1.0 - sat * 1.4)));
            const val = Math.round(cloudProb * 255);
            md[i] = val;
            md[i + 1] = val;
            md[i + 2] = val;
            md[i + 3] = 255;
          }
          resolve({ hiResData, tensorData, maskPixels, width: hiResSize, height: hiResSize });
        }
      };
      img.src = imageDataUrl;
    });
  }

  /**
   * Executes reconstruction. In Demo Mode, performs multi-spectral frequency
   * synthesis and structural inpainting simulation. In Live Mode, posts the
   * 64x64x4 tensor to the Python/TensorFlow server.
   */
  async reconstruct({ cleanReferenceUrl, obscuredUrl, maskUrl, modelType, onProgress }) {
    this.modelType = modelType || this.modelType;

    if (!this.demoMode) {
      // Production hook for Python TensorFlow/Keras backend (U-Net / Autoencoder / Pix2Pix)
      const payload = await this.prepareTensorPayload(obscuredUrl, maskUrl);
      const response = await fetch(this.endpoint, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          model: this.modelType,
          input_shape: [64, 64, 4],
          rgba_tensor: Array.from(payload.tensorData.data),
        }),
      });
      if (!response.ok) throw new Error('Backend optical link unavailable');
      return await response.json();
    }

    // Demonstration Mode: Simulated optical spectral reconstruction
    return new Promise((resolve) => {
      let step = 0;
      const interval = setInterval(() => {
        step += 1;
        if (onProgress) onProgress(Math.min(100, step * 10));
        if (step >= 10) {
          clearInterval(interval);
          this._synthesizeDemoReconstruction(cleanReferenceUrl, obscuredUrl, maskUrl).then(resolve);
        }
      }, 210);
    });
  }

  async _synthesizeDemoReconstruction(cleanReferenceUrl, obscuredUrl, maskUrl) {
    // If we have a procedural sample with known underlying terrain, blend + apply spectral tonal signature
    // based on selected architecture (U-Net vs Autoencoder vs Pix2Pix).
    // For user-uploaded imagery without ground truth, perform multi-pass directional diffusion inpainting
    // and atmospheric dehazing so clouds visibly clear to reveal synthesized underlying terrain structure.
    const size = 512;
    const canvas = document.createElement('canvas');
    canvas.width = size;
    canvas.height = size;
    const ctx = canvas.getContext('2d');

    const loadImg = (src) =>
      new Promise((res) => {
        if (!src) return res(null);
        const im = new Image();
        im.crossOrigin = 'Anonymous';
        im.onload = () => res(im);
        im.onerror = () => res(null);
        im.src = src;
      });

    const [obscuredImg, cleanImg, maskImg] = await Promise.all([
      loadImg(obscuredUrl),
      loadImg(cleanReferenceUrl),
      loadImg(maskUrl),
    ]);

    ctx.drawImage(obscuredImg, 0, 0, size, size);
    const obsData = ctx.getImageData(0, 0, size, size);

    // Build cloud opacity map
    const maskMap = new Float32Array(size * size);
    if (maskImg) {
      const mCanvas = document.createElement('canvas');
      mCanvas.width = size;
      mCanvas.height = size;
      const mCtx = mCanvas.getContext('2d');
      mCtx.drawImage(maskImg, 0, 0, size, size);
      const mData = mCtx.getImageData(0, 0, size, size).data;
      for (let i = 0; i < size * size; i++) {
        maskMap[i] = mData[i * 4] / 255;
      }
    } else {
      for (let i = 0; i < size * size; i++) {
        const idx = i * 4;
        const r = obsData.data[idx];
        const g = obsData.data[idx + 1];
        const b = obsData.data[idx + 2];
        const lum = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
        const sat = (Math.max(r, g, b) - Math.min(r, g, b)) / (Math.max(r, g, b) + 1);
        maskMap[i] = Math.max(0, Math.min(1, (lum - 0.54) * 2.5 * (1 - sat * 1.3)));
      }
    }

    const outData = ctx.createImageData(size, size);

    if (cleanImg) {
      // Sample preset with simulated cloud layer: reveal synthesized terrain with model-specific texture characteristics
      const cCanvas = document.createElement('canvas');
      cCanvas.width = size;
      cCanvas.height = size;
      const cCtx = cCanvas.getContext('2d');
      cCtx.drawImage(cleanImg, 0, 0, size, size);
      const cleanPixels = cCtx.getImageData(0, 0, size, size).data;

      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const i = y * size + x;
          const idx = i * 4;
          const m = maskMap[i];

          // Model stylistic nuances (demonstration synthesis only)
          let r = cleanPixels[idx];
          let g = cleanPixels[idx + 1];
          let b = cleanPixels[idx + 2];

          if (this.modelType === 'autoencoder') {
            // Slightly softer latent bottleneck smoothing in reconstructed zones
            const nIdx = Math.min(size * size - 1, i + 2) * 4;
            r = r * (1 - m * 0.25) + cleanPixels[nIdx] * (m * 0.25);
            g = g * (1 - m * 0.25) + cleanPixels[nIdx + 1] * (m * 0.25);
            b = b * (1 - m * 0.25) + cleanPixels[nIdx + 2] * (m * 0.25);
          } else if (this.modelType === 'pix2pix') {
            // Crisp high-frequency micro-contrast synthesis
            const grain = (Math.sin(x * 0.7) * Math.cos(y * 0.7)) * 8 * m;
            r = Math.min(255, Math.max(0, r + grain));
            g = Math.min(255, Math.max(0, g + grain));
            b = Math.min(255, Math.max(0, b + grain));
          }

          outData.data[idx] = r;
          outData.data[idx + 1] = g;
          outData.data[idx + 2] = b;
          outData.data[idx + 3] = 255;
        }
      }
    } else {
      // Custom User Upload: Multi-scale spiral/directional terrain synthesis + dehazing
      // First pass: copy clear pixels and fill clouded pixels from nearest clear radial neighbors + procedural fBm terrain grain
      const clearR = new Float32Array(size * size);
      const clearG = new Float32Array(size * size);
      const clearB = new Float32Array(size * size);

      for (let i = 0; i < size * size; i++) {
        clearR[i] = obsData.data[i * 4];
        clearG[i] = obsData.data[i * 4 + 1];
        clearB[i] = obsData.data[i * 4 + 2];
      }

      // Iterative pyramid diffusion to propagate surrounding terrain colors beneath cloud mask
      const tempR = new Float32Array(clearR);
      const tempG = new Float32Array(clearG);
      const tempB = new Float32Array(clearB);

      const radii = [32, 16, 8, 4, 2, 1];
      for (const rad of radii) {
        for (let y = 0; y < size; y++) {
          for (let x = 0; x < size; x++) {
            const i = y * size + x;
            if (maskMap[i] < 0.18) continue;
            let sumR = 0, sumG = 0, sumB = 0, wSum = 0;
            const dirs = [
              [-rad, 0], [rad, 0], [0, -rad], [0, rad],
              [-rad, -rad], [rad, -rad], [-rad, rad], [rad, rad]
            ];
            for (const [dx, dy] of dirs) {
              const nx = Math.max(0, Math.min(size - 1, x + dx));
              const ny = Math.max(0, Math.min(size - 1, y + dy));
              const ni = ny * size + nx;
              const weight = Math.max(0.05, 1.0 - maskMap[ni]);
              sumR += tempR[ni] * weight;
              sumG += tempG[ni] * weight;
              sumB += tempB[ni] * weight;
              wSum += weight;
            }
            if (wSum > 0) {
              const blend = Math.min(0.92, maskMap[i] * 1.1);
              tempR[i] = tempR[i] * (1 - blend) + (sumR / wSum) * blend;
              tempG[i] = tempG[i] * (1 - blend) + (sumG / wSum) * blend;
              tempB[i] = tempB[i] * (1 - blend) + (sumB / wSum) * blend;
            }
          }
        }
      }

      // Add procedural topographic micro-texture in reconstructed regions
      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const i = y * size + x;
          const idx = i * 4;
          const m = maskMap[i];
          const ridge =
            (Math.sin(x * 0.06 + Math.cos(y * 0.05) * 2.0) * 14 +
              Math.cos(y * 0.09 - Math.sin(x * 0.04) * 2.0) * 10) *
            m;

          // Dehaze partially cloudy pixels
          const dehaze = 1.0 - m * 0.12;
          outData.data[idx] = Math.min(255, Math.max(0, tempR[i] * dehaze + ridge));
          outData.data[idx + 1] = Math.min(255, Math.max(0, tempG[i] * dehaze + ridge * 0.95));
          outData.data[idx + 2] = Math.min(255, Math.max(0, tempB[i] * dehaze + ridge * 0.85));
          outData.data[idx + 3] = 255;
        }
      }
    }

    ctx.putImageData(outData, 0, 0);
    return {
      restoredUrl: canvas.toDataURL('image/png'),
      isSimulatedDemo: true,
      modelUsed: this.modelType,
    };
  }
}

// ============================================================================
// 2. PROCEDURAL SATELLITE TERRAIN & CLOUD GENERATOR (NO EXTERNAL STOCK IMAGES)
// ============================================================================
function hash2D(x, y) {
  const n = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
  return n - Math.floor(n);
}

function valueNoise(x, y) {
  const ix = Math.floor(x);
  const iy = Math.floor(y);
  const fx = x - ix;
  const fy = y - iy;
  const ux = fx * fx * (3.0 - 2.0 * fx);
  const uy = fy * fy * (3.0 - 2.0 * fy);
  const a = hash2D(ix, iy);
  const b = hash2D(ix + 1, iy);
  const c = hash2D(ix, iy + 1);
  const d = hash2D(ix + 1, iy + 1);
  return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
}

function fbm(x, y, octaves = 5) {
  let val = 0;
  let amp = 0.5;
  let freq = 1.0;
  for (let i = 0; i < octaves; i++) {
    val += amp * valueNoise(x * freq, y * freq);
    freq *= 2.03;
    amp *= 0.5;
  }
  return val;
}

function generateProceduralSampleSet() {
  const biomes = [
    {
      id: 'delta-estuary',
      title: 'ORBITAL SECTOR 01 // TIDAL DELTA',
      subtitle: 'Sedimentary river channels & coastal bathymetry',
      seed: 14.2,
      type: 'delta',
    },
    {
      id: 'caldera-ridge',
      title: 'ORBITAL SECTOR 02 // BASALT CALDERA',
      subtitle: 'Volcanic ridge topography & mineral alluvium',
      seed: 42.7,
      type: 'caldera',
    },
    {
      id: 'atoll-reef',
      title: 'ORBITAL SECTOR 03 // PELAGIC ATOLL',
      subtitle: 'Coral shelf refraction & deep trench gradient',
      seed: 88.9,
      type: 'atoll',
    },
    {
      id: 'alpine-fjord',
      title: 'ORBITAL SECTOR 04 // GLACIAL FJORD',
      subtitle: 'Moraine valleys & high-altitude snowpack',
      seed: 109.4,
      type: 'fjord',
    },
  ];

  const size = 384;

  return biomes.map((biome) => {
    const cleanCanvas = document.createElement('canvas');
    cleanCanvas.width = size;
    cleanCanvas.height = size;
    const cCtx = cleanCanvas.getContext('2d');
    const cImg = cCtx.createImageData(size, size);

    const cloudCanvas = document.createElement('canvas');
    cloudCanvas.width = size;
    cloudCanvas.height = size;
    const clCtx = cloudCanvas.getContext('2d');
    const clImg = clCtx.createImageData(size, size);

    const maskCanvas = document.createElement('canvas');
    maskCanvas.width = size;
    maskCanvas.height = size;
    const mCtx = maskCanvas.getContext('2d');
    const mImg = mCtx.createImageData(size, size);

    for (let y = 0; y < size; y++) {
      for (let x = 0; x < size; x++) {
        const nx = (x / size) * 4.5 + biome.seed;
        const ny = (y / size) * 4.5 + biome.seed;
        const i = (y * size + x) * 4;

        const elev = fbm(nx, ny, 5);
        const detail = fbm(nx * 3.5 + 11.2, ny * 3.5 - 4.8, 3);
        const warp = fbm(nx + elev * 1.4, ny - elev * 1.4, 4);

        let r = 20, g = 40, b = 60;

        if (biome.type === 'delta') {
          // Winding river braids + lush emerald/ochre floodplains
          const river = Math.abs(Math.sin(nx * 1.6 + warp * 3.8) + Math.cos(ny * 1.2 - warp * 2.5));
          if (river < 0.24) {
            // Deep cerulean water channel
            r = 22 + detail * 25;
            g = 78 + detail * 55;
            b = 128 + detail * 65;
          } else if (river < 0.36) {
            // Turquoise silt shelf
            r = 56 + detail * 40;
            g = 148 + detail * 45;
            b = 152 + detail * 40;
          } else {
            // Vegetated alluvial terrain
            r = 44 + elev * 75 + detail * 28;
            g = 86 + elev * 88 + detail * 30;
            b = 58 + elev * 42 + detail * 20;
          }
        } else if (biome.type === 'caldera') {
          const dx = x / size - 0.52;
          const dy = y / size - 0.48;
          const dist = Math.sqrt(dx * dx + dy * dy) * 2.4 + (warp - 0.5) * 0.45;
          if (dist < 0.36) {
            // Crater lake
            r = 32 + detail * 25;
            g = 115 + detail * 55;
            b = 158 + detail * 55;
          } else {
            // Terraced basalt & copper ridges
            const ridge = Math.abs(Math.sin(dist * 14.0 + detail * 2.0));
            r = 68 + ridge * 85 + elev * 45;
            g = 52 + ridge * 62 + elev * 38;
            b = 64 + ridge * 54 + elev * 42;
          }
        } else if (biome.type === 'atoll') {
          const dx = x / size - 0.5;
          const dy = y / size - 0.5;
          const ring = Math.abs(Math.sqrt(dx * dx + dy * dy) * 2.5 - 0.62 + (warp - 0.5) * 0.35);
          if (ring < 0.11) {
            // Coral sandbar
            r = 195 + detail * 45;
            g = 188 + detail * 42;
            b = 152 + detail * 35;
          } else if (ring < 0.28) {
            // Lagoon turquoise (#56CFE1 / #64DFDF inspired)
            r = 48 + detail * 35;
            g = 175 + detail * 50;
            b = 195 + detail * 45;
          } else {
            // Deep indigo abyss (#6930C3 / #5390D9 inspired)
            r = 18 + elev * 24;
            g = 38 + elev * 45;
            b = 98 + elev * 65;
          }
        } else {
          // Glacial Fjord
          const fjord = Math.sin(nx * 1.9 + warp * 3.1);
          if (fjord < -0.22) {
            r = 24 + detail * 20;
            g = 62 + detail * 42;
            b = 112 + detail * 55;
          } else {
            const snow = Math.max(0, (elev - 0.52) * 2.4);
            r = 55 + elev * 65 + snow * 135;
            g = 68 + elev * 72 + snow * 132;
            b = 76 + elev * 75 + snow * 138;
          }
        }

        cImg.data[i] = Math.min(255, Math.max(0, r));
        cImg.data[i + 1] = Math.min(255, Math.max(0, g));
        cImg.data[i + 2] = Math.min(255, Math.max(0, b));
        cImg.data[i + 3] = 255;

        // Synthesize realistic cumulus/cirrus cloud bank
        const cNoise1 = fbm(nx * 1.25 + 3.1, ny * 1.25 + 7.4, 5);
        const cNoise2 = fbm(nx * 2.8 - 1.9, ny * 2.8 + 4.2, 4);
        const rawCloud = cNoise1 * 0.72 + cNoise2 * 0.28;
        const cloudAlpha = Math.max(0, Math.min(1, (rawCloud - 0.43) * 2.85));
        const smoothAlpha = cloudAlpha * cloudAlpha * (3 - 2 * cloudAlpha);

        // Cloud self-shadowing
        const shade = 232 + (cNoise2 - 0.5) * 44;
        clImg.data[i] = Math.min(255, Math.max(0, r * (1 - smoothAlpha) + shade * smoothAlpha));
        clImg.data[i + 1] = Math.min(255, Math.max(0, g * (1 - smoothAlpha) + (shade + 3) * smoothAlpha));
        clImg.data[i + 2] = Math.min(255, Math.max(0, b * (1 - smoothAlpha) + (shade + 8) * smoothAlpha));
        clImg.data[i + 3] = 255;

        const mVal = Math.round(smoothAlpha * 255);
        mImg.data[i] = mVal;
        mImg.data[i + 1] = mVal;
        mImg.data[i + 2] = mVal;
        mImg.data[i + 3] = 255;
      }
    }

    cCtx.putImageData(cImg, 0, 0);
    clCtx.putImageData(clImg, 0, 0);
    mCtx.putImageData(mImg, 0, 0);

    return {
      ...biome,
      cleanUrl: cleanCanvas.toDataURL('image/png'),
      obscuredUrl: cloudCanvas.toDataURL('image/png'),
      maskUrl: maskCanvas.toDataURL('image/png'),
    };
  });
}

/**
 * Applies interactive synthetic cloud coverage onto any image (for the optional Cloud Simulator)
 */
function applySyntheticCloudsToImage(baseImageUrl, density = 0.55, seedOffset = 0) {
  return new Promise((resolve) => {
    const img = new Image();
    img.crossOrigin = 'Anonymous';
    img.onload = () => {
      const size = 512;
      const canvas = document.createElement('canvas');
      canvas.width = size;
      canvas.height = size;
      const ctx = canvas.getContext('2d');
      ctx.drawImage(img, 0, 0, size, size);
      const imgData = ctx.getImageData(0, 0, size, size);

      const maskCanvas = document.createElement('canvas');
      maskCanvas.width = size;
      maskCanvas.height = size;
      const mCtx = maskCanvas.getContext('2d');
      const mData = mCtx.createImageData(size, size);

      const threshold = 0.78 - density * 0.52;

      for (let y = 0; y < size; y++) {
        for (let x = 0; x < size; x++) {
          const nx = (x / size) * 4.8 + seedOffset;
          const ny = (y / size) * 4.8 + seedOffset * 0.7;
          const i = (y * size + x) * 4;

          const n1 = fbm(nx, ny, 5);
          const n2 = fbm(nx * 2.6 + 5.2, ny * 2.6 - 3.1, 4);
          const raw = n1 * 0.7 + n2 * 0.3;
          const alpha = density <= 0.01 ? 0 : Math.max(0, Math.min(1, (raw - threshold) * 3.1));
          const smooth = alpha * alpha * (3 - 2 * alpha);

          const shade = 236 + (n2 - 0.5) * 38;
          imgData.data[i] = Math.min(255, imgData.data[i] * (1 - smooth) + shade * smooth);
          imgData.data[i + 1] = Math.min(255, imgData.data[i + 1] * (1 - smooth) + (shade + 3) * smooth);
          imgData.data[i + 2] = Math.min(255, imgData.data[i + 2] * (1 - smooth) + (shade + 9) * smooth);

          const mv = Math.round(smooth * 255);
          mData.data[i] = mv;
          mData.data[i + 1] = mv;
          mData.data[i + 2] = mv;
          mData.data[i + 3] = 255;
        }
      }

      ctx.putImageData(imgData, 0, 0);
      mCtx.putImageData(mData, 0, 0);
      resolve({
        obscuredUrl: canvas.toDataURL('image/png'),
        maskUrl: maskCanvas.toDataURL('image/png'),
      });
    };
    img.src = baseImageUrl;
  });
}

// ============================================================================
// 3. THREE.JS 3D OPTICAL SATELLITE & APERTURE INSTRUMENT SCENE
// ============================================================================
function OpticalSatelliteViewport({
  stage, // 'arrival' | 'acquire' | 'restoring' | 'reveal'
  progress, // 0..100 during restoration
  activeImageUrl,
  restoredImageUrl,
  isDraggingFile,
  reducedMotion,
  onSceneReady,
}) {
  const containerRef = useRef(null);
  const stateRef = useRef({
    stage,
    progress,
    isDraggingFile,
    reducedMotion,
  });

  useEffect(() => {
    stateRef.current = { stage, progress, isDraggingFile, reducedMotion };
  }, [stage, progress, isDraggingFile, reducedMotion]);

  // Texture refs for the 3D optical specimen plate inside the lens core
  const textureLoaderRef = useRef(new THREE.TextureLoader());
  const screenMeshRef = useRef(null);

  useEffect(() => {
    const targetUrl = stage === 'reveal' && restoredImageUrl ? restoredImageUrl : activeImageUrl;
    if (!targetUrl || !screenMeshRef.current) return;
    textureLoaderRef.current.load(targetUrl, (tex) => {
      tex.colorSpace = THREE.SRGBColorSpace;
      tex.minFilter = THREE.LinearFilter;
      tex.magFilter = THREE.LinearFilter;
      if (screenMeshRef.current && screenMeshRef.current.material.uniforms) {
        screenMeshRef.current.material.uniforms.uMap.value = tex;
        screenMeshRef.current.material.uniforms.uHasMap.value = 1.0;
      }
    });
  }, [activeImageUrl, restoredImageUrl, stage]);

  useEffect(() => {
    const container = containerRef.current;
    if (!container) return;

    let renderer;
    try {
      renderer = new THREE.WebGLRenderer({
        antialias: true,
        alpha: true,
        powerPreference: 'high-performance',
      });
    } catch (e) {
      if (onSceneReady) onSceneReady(false);
      return;
    }

    if (onSceneReady) onSceneReady(true);

    renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    renderer.setSize(container.clientWidth, container.clientHeight);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.25;
    container.appendChild(renderer.domElement);

    const scene = new THREE.Scene();
    scene.fog = new THREE.FogExp2('#070514', 0.032);

    const camera = new THREE.PerspectiveCamera(
      42,
      container.clientWidth / container.clientHeight,
      0.1,
      150
    );
    camera.position.set(0, 0.35, 9.2);

    // Procedural studio reflection environment map (no external HDR URLs)
    const pmremGenerator = new THREE.PMREMGenerator(renderer);
    const envScene = new THREE.Scene();
    const envGeo = new THREE.SphereGeometry(20, 32, 32);
    const envMat = new THREE.ShaderMaterial({
      side: THREE.BackSide,
      uniforms: {
        c1: { value: new THREE.Color('#7400B8') },
        c2: { value: new THREE.Color('#5390D9') },
        c3: { value: new THREE.Color('#80FFDB') },
      },
      vertexShader: `
        varying vec3 vPos;
        void main() {
          vPos = position;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        varying vec3 vPos;
        uniform vec3 c1;
        uniform vec3 c2;
        uniform vec3 c3;
        void main() {
          vec3 n = normalize(vPos);
          float h = n.y * 0.5 + 0.5;
          float band = smoothstep(0.45, 0.55, sin(n.x * 4.0 + n.y * 3.0));
          vec3 col = mix(c1, c2, h);
          col = mix(col, c3, band * 0.65);
          gl_FragColor = vec4(col * 1.4, 1.0);
        }
      `,
    });
    envScene.add(new THREE.Mesh(envGeo, envMat));
    const envRT = pmremGenerator.fromScene(envScene);
    scene.environment = envRT.texture;

    // Cinematic Three-Point + Iridescent Rim Lighting
    const ambientLight = new THREE.AmbientLight('#5E60CE', 0.65);
    scene.add(ambientLight);

    const keyLight = new THREE.DirectionalLight('#80FFDB', 2.4);
    keyLight.position.set(6, 7, 8);
    scene.add(keyLight);

    const rimLightViolet = new THREE.PointLight('#7400B8', 18, 25);
    rimLightViolet.position.set(-6, -4, 3);
    scene.add(rimLightViolet);

    const rimLightCyan = new THREE.PointLight('#48BFE3', 16, 25);
    rimLightCyan.position.set(5, 4, -4);
    scene.add(rimLightCyan);

    const coreGlowLight = new THREE.PointLight('#64DFDF', 6, 12);
    coreGlowLight.position.set(0, 0, 2.2);
    scene.add(coreGlowLight);

    // ========================================================================
    // ARCHITECTURAL 3D SATELLITE & APERTURE ASSEMBLY (GEOMETRY DASH: APERTURE INSPIRED)
    // ========================================================================
    const satelliteRoot = new THREE.Group();
    scene.add(satelliteRoot);

    // Shared High-Craft Materials
    const darkTitaniumMat = new THREE.MeshStandardMaterial({
      color: '#111026',
      metalness: 0.92,
      roughness: 0.24,
    });

    const brushedAlloyMat = new THREE.MeshStandardMaterial({
      color: '#282B54',
      metalness: 0.88,
      roughness: 0.18,
    });

    const iridescentPrismMat = new THREE.MeshPhysicalMaterial({
      color: '#5390D9',
      metalness: 0.25,
      roughness: 0.08,
      transmission: 0.72,
      thickness: 1.2,
      ior: 1.68,
      iridescence: 1.0,
      iridescenceIOR: 1.9,
      iridescenceThicknessRange: [180, 620],
      transparent: true,
      opacity: 0.92,
    });

    const phosphorEdgeMat = new THREE.MeshStandardMaterial({
      color: '#72EFDD',
      emissive: '#56CFE1',
      emissiveIntensity: 1.4,
      metalness: 0.5,
      roughness: 0.2,
    });

    const violetTrimMat = new THREE.MeshStandardMaterial({
      color: '#6930C3',
      emissive: '#7400B8',
      emissiveIntensity: 0.9,
      metalness: 0.7,
      roughness: 0.25,
    });

    // 1. Outer Octagonal Gimbal Chassis (Kinetic Architectural Frame)
    const outerGimbal = new THREE.Group();
    satelliteRoot.add(outerGimbal);

    const chassisRingGeo = new THREE.TorusGeometry(2.75, 0.11, 16, 8);
    const chassisRing = new THREE.Mesh(chassisRingGeo, darkTitaniumMat);
    chassisRing.rotation.z = Math.PI / 8;
    outerGimbal.add(chassisRing);

    const innerGuideRing = new THREE.Mesh(
      new THREE.TorusGeometry(2.48, 0.035, 16, 64),
      phosphorEdgeMat
    );
    outerGimbal.add(innerGuideRing);

    // 8 Articulated Mechanical Clamps / Fin Stabilizers around the perimeter
    const clamps = [];
    for (let i = 0; i < 8; i++) {
      const angle = (i / 8) * Math.PI * 2;
      const clampGroup = new THREE.Group();
      clampGroup.rotation.z = angle;

      const block = new THREE.Mesh(new THREE.BoxGeometry(0.36, 0.62, 0.45), brushedAlloyMat);
      block.position.set(2.75, 0, 0);

      const accent = new THREE.Mesh(new THREE.BoxGeometry(0.08, 0.42, 0.5), violetTrimMat);
      accent.position.set(2.56, 0, 0);

      const fin = new THREE.Mesh(new THREE.BoxGeometry(0.75, 0.07, 0.22), darkTitaniumMat);
      fin.position.set(3.15, 0, -0.1);
      fin.rotation.y = 0.25;

      clampGroup.add(block, accent, fin);
      outerGimbal.add(clampGroup);
      clamps.push({ group: clampGroup, block, fin, baseX: 2.75 });
    }

    // 2. Solar / Spectral Collector Wings (Left & Right Mechanical Arrays)
    const leftWingGroup = new THREE.Group();
    leftWingGroup.position.set(-3.4, 0, -0.35);
    satelliteRoot.add(leftWingGroup);

    const rightWingGroup = new THREE.Group();
    rightWingGroup.position.set(3.4, 0, -0.35);
    satelliteRoot.add(rightWingGroup);

    const buildSolarWing = (dir) => {
      const wing = new THREE.Group();
      const strut = new THREE.Mesh(new THREE.CylinderGeometry(0.06, 0.06, 1.3, 12), brushedAlloyMat);
      strut.rotation.z = Math.PI / 2;
      strut.position.x = dir * 0.6;
      wing.add(strut);

      for (let p = 0; p < 3; p++) {
        const panelFrame = new THREE.Mesh(
          new THREE.BoxGeometry(1.15, 1.65, 0.06),
          darkTitaniumMat
        );
        panelFrame.position.set(dir * (1.55 + p * 1.28), 0, 0);

        const cellSurface = new THREE.Mesh(
          new THREE.PlaneGeometry(1.02, 1.52),
          new THREE.MeshStandardMaterial({
            color: p % 2 === 0 ? '#5E60CE' : '#4EA8DE',
            emissive: '#6930C3',
            emissiveIntensity: 0.45,
            metalness: 0.9,
            roughness: 0.15,
            side: THREE.DoubleSide,
          })
        );
        cellSurface.position.set(dir * (1.55 + p * 1.28), 0, 0.036);

        const trim = new THREE.Mesh(
          new THREE.BoxGeometry(1.18, 0.03, 0.08),
          phosphorEdgeMat
        );
        trim.position.set(dir * (1.55 + p * 1.28), 0.82, 0);

        wing.add(panelFrame, cellSurface, trim);
      }
      return wing;
    };

    const leftWing = buildSolarWing(-1);
    const rightWing = buildSolarWing(1);
    leftWingGroup.add(leftWing);
    rightWingGroup.add(rightWing);

    // 3. Counter-Rotating Optical Barrel & Vernier Calibration Rings
    const opticalBarrel = new THREE.Group();
    satelliteRoot.add(opticalBarrel);

    const barrelHousing = new THREE.Mesh(
      new THREE.CylinderGeometry(2.38, 2.52, 1.4, 32, 1, true),
      new THREE.MeshStandardMaterial({
        color: '#15142E',
        metalness: 0.9,
        roughness: 0.25,
        side: THREE.DoubleSide,
      })
    );
    barrelHousing.rotation.x = Math.PI / 2;
    barrelHousing.position.z = -0.25;
    opticalBarrel.add(barrelHousing);

    const vernierRing1 = new THREE.Group();
    opticalBarrel.add(vernierRing1);
    for (let t = 0; t < 36; t++) {
      const ang = (t / 36) * Math.PI * 2;
      const tick = new THREE.Mesh(
        new THREE.BoxGeometry(t % 3 === 0 ? 0.14 : 0.07, 0.025, 0.08),
        t % 3 === 0 ? phosphorEdgeMat : brushedAlloyMat
      );
      tick.position.set(Math.cos(ang) * 2.22, Math.sin(ang) * 2.22, 0.35);
      tick.rotation.z = ang;
      vernierRing1.add(tick);
    }

    const vernierRing2 = new THREE.Group();
    opticalBarrel.add(vernierRing2);
    for (let s = 0; s < 12; s++) {
      const ang = (s / 12) * Math.PI * 2;
      const prismSeg = new THREE.Mesh(
        new THREE.BoxGeometry(0.28, 0.12, 0.18),
        s % 2 === 0 ? violetTrimMat : brushedAlloyMat
      );
      prismSeg.position.set(Math.cos(ang) * 1.98, Math.sin(ang) * 1.98, 0.42);
      prismSeg.rotation.z = ang + Math.PI / 2;
      vernierRing2.add(prismSeg);
    }

    // 4. Articulated 12-Blade Mechanical Iris Aperture (Centerpiece)
    const apertureGroup = new THREE.Group();
    apertureGroup.position.z = 0.28;
    opticalBarrel.add(apertureGroup);

    const bladeCount = 12;
    const blades = [];
    const bladeShape = new THREE.Shape();
    bladeShape.moveTo(0, 0);
    bladeShape.lineTo(1.35, 0.22);
    bladeShape.lineTo(1.15, 0.88);
    bladeShape.lineTo(0.15, 0.65);
    bladeShape.closePath();

    const bladeGeo = new THREE.ExtrudeGeometry(bladeShape, {
      depth: 0.028,
      bevelEnabled: true,
      bevelThickness: 0.008,
      bevelSize: 0.008,
      bevelSegments: 2,
    });

    const bladeMat = new THREE.MeshStandardMaterial({
      color: '#1D1E42',
      metalness: 0.94,
      roughness: 0.16,
    });

    for (let b = 0; b < bladeCount; b++) {
      const pivot = new THREE.Group();
      const angle = (b / bladeCount) * Math.PI * 2;
      pivot.position.set(Math.cos(angle) * 1.72, Math.sin(angle) * 1.72, (b % 3) * 0.012);
      pivot.rotation.z = angle + Math.PI * 0.72;

      const bladeMesh = new THREE.Mesh(bladeGeo, bladeMat);
      const edgeHighlight = new THREE.Mesh(
        new THREE.BoxGeometry(1.12, 0.018, 0.036),
        phosphorEdgeMat
      );
      edgeHighlight.position.set(0.62, 0.76, 0.014);
      edgeHighlight.rotation.z = -0.18;
      bladeMesh.add(edgeHighlight);

      pivot.add(bladeMesh);
      apertureGroup.add(pivot);
      blades.push({ pivot, baseAngle: angle + Math.PI * 0.72 });
    }

    // 5. Multi-Element Refractive Optical Lens & Specimen Sensor Core
    const primaryLens = new THREE.Mesh(
      new THREE.SphereGeometry(1.75, 48, 32, 0, Math.PI * 2, 0, Math.PI * 0.36),
      iridescentPrismMat
    );
    primaryLens.rotation.x = Math.PI / 2;
    primaryLens.position.z = -0.35;
    opticalBarrel.add(primaryLens);

    // Optical Sensor Screen inside the core displaying the active/restored terrain
    const screenMat = new THREE.ShaderMaterial({
      uniforms: {
        uMap: { value: null },
        uHasMap: { value: 0.0 },
        uTime: { value: 0.0 },
        uScanProgress: { value: 0.0 },
        uIsRestoring: { value: 0.0 },
        uColorA: { value: new THREE.Color('#7400B8') },
        uColorB: { value: new THREE.Color('#48BFE3') },
        uColorC: { value: new THREE.Color('#80FFDB') },
      },
      vertexShader: `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        uniform sampler2D uMap;
        uniform float uHasMap;
        uniform float uTime;
        uniform float uScanProgress;
        uniform float uIsRestoring;
        uniform vec3 uColorA;
        uniform vec3 uColorB;
        uniform vec3 uColorC;
        varying vec2 vUv;

        void main() {
          vec2 centered = vUv - 0.5;
          float dist = length(centered);
          if (dist > 0.5) discard;

          vec3 baseCol;
          if (uHasMap > 0.5) {
            baseCol = texture2D(uMap, vUv).rgb;
          } else {
            // Procedural optical sensor idle pattern
            float rings = sin(dist * 34.0 - uTime * 2.2) * 0.5 + 0.5;
            float angle = atan(centered.y, centered.x);
            float rays = sin(angle * 8.0 + uTime) * 0.5 + 0.5;
            baseCol = mix(uColorA, uColorB, rings) * 0.65 + uColorC * rays * 0.25;
          }

          // Spectral scan beam during restoration
          if (uIsRestoring > 0.5) {
            float scanLine = abs(vUv.y - (1.0 - uScanProgress));
            float beam = smoothstep(0.08, 0.0, scanLine);
            float grid = smoothstep(0.92, 1.0, sin(vUv.x * 90.0)) + smoothstep(0.92, 1.0, sin(vUv.y * 90.0));
            baseCol += uColorC * beam * 1.35;
            baseCol += uColorB * grid * 0.28 * beam;
          }

          // Subtle optical vignette
          float vig = smoothstep(0.5, 0.26, dist);
          gl_FragColor = vec4(baseCol * (0.45 + 0.65 * vig), 1.0);
        }
      `,
    });

    const sensorScreen = new THREE.Mesh(new THREE.CircleGeometry(1.65, 64), screenMat);
    sensorScreen.position.z = -0.05;
    opticalBarrel.add(sensorScreen);
    screenMeshRef.current = sensorScreen;

    // 6. Volumetric Optical Light Cone (Projects during Restoration)
    const beamGeo = new THREE.ConeGeometry(2.3, 6.5, 48, 1, true);
    const beamMat = new THREE.ShaderMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.DoubleSide,
      uniforms: {
        uTime: { value: 0 },
        uIntensity: { value: 0.0 },
        uColorStart: { value: new THREE.Color('#80FFDB') },
        uColorEnd: { value: new THREE.Color('#7400B8') },
      },
      vertexShader: `
        varying vec2 vUv;
        void main() {
          vUv = uv;
          gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
        }
      `,
      fragmentShader: `
        uniform float uTime;
        uniform float uIntensity;
        uniform vec3 uColorStart;
        uniform vec3 uColorEnd;
        varying vec2 vUv;
        void main() {
          if (uIntensity <= 0.01) discard;
          float fade = pow(vUv.y, 1.8) * (1.0 - vUv.y * 0.35);
          float streaks = sin(vUv.x * 62.8318 + uTime * 3.0) * 0.25 + 0.75;
          vec3 col = mix(uColorEnd, uColorStart, vUv.y);
          gl_FragColor = vec4(col, fade * streaks * uIntensity * 0.38);
        }
      `,
    });
    const lightCone = new THREE.Mesh(beamGeo, beamMat);
    lightCone.rotation.x = -Math.PI / 2;
    lightCone.position.z = 3.35;
    opticalBarrel.add(lightCone);

    // 7. Ambient Orbital Dust & Geometric Trajectory Rings
    const particleCount = 420;
    const pPositions = new Float32Array(particleCount * 3);
    const pColors = new Float32Array(particleCount * 3);
    const paletteHexes = Object.values(PALETTE);

    for (let i = 0; i < particleCount; i++) {
      const r = 4.2 + Math.random() * 14;
      const theta = Math.random() * Math.PI * 2;
      const phi = (Math.random() - 0.5) * Math.PI;
      pPositions[i * 3] = Math.cos(theta) * Math.cos(phi) * r;
      pPositions[i * 3 + 1] = Math.sin(phi) * r * 0.75;
      pPositions[i * 3 + 2] = Math.sin(theta) * Math.cos(phi) * r - 3.0;

      const c = new THREE.Color(paletteHexes[i % paletteHexes.length]);
      pColors[i * 3] = c.r;
      pColors[i * 3 + 1] = c.g;
      pColors[i * 3 + 2] = c.b;
    }

    const particleGeo = new THREE.BufferGeometry();
    particleGeo.setAttribute('position', new THREE.BufferAttribute(pPositions, 3));
    particleGeo.setAttribute('color', new THREE.BufferAttribute(pColors, 3));

    const particleMat = new THREE.PointsMaterial({
      size: 0.065,
      vertexColors: true,
      transparent: true,
      opacity: 0.78,
      blending: THREE.AdditiveBlending,
    });
    const orbitalParticles = new THREE.Points(particleGeo, particleMat);
    scene.add(orbitalParticles);

    // Distant orbital trajectory arcs
    const orbitArc1 = new THREE.Mesh(
      new THREE.TorusGeometry(6.8, 0.012, 8, 120),
      new THREE.MeshBasicMaterial({ color: '#5E60CE', transparent: true, opacity: 0.35 })
    );
    orbitArc1.rotation.set(1.15, 0.25, 0);
    scene.add(orbitArc1);

    const orbitArc2 = new THREE.Mesh(
      new THREE.TorusGeometry(8.4, 0.012, 8, 120),
      new THREE.MeshBasicMaterial({ color: '#48BFE3', transparent: true, opacity: 0.25 })
    );
    orbitArc2.rotation.set(-0.95, -0.3, 0.2);
    scene.add(orbitArc2);

    // ========================================================================
    // MOUSE / TOUCH PARALLAX & CAMERA CHOREOGRAPHY
    // ========================================================================
    const pointer = { x: 0, y: 0, targetX: 0, targetY: 0 };

    const handlePointerMove = (e) => {
      const clientX = e.touches ? e.touches[0].clientX : e.clientX;
      const clientY = e.touches ? e.touches[0].clientY : e.clientY;
      pointer.targetX = (clientX / window.innerWidth) * 2 - 1;
      pointer.targetY = -(clientY / window.innerHeight) * 2 + 1;
    };

    window.addEventListener('mousemove', handlePointerMove, { passive: true });
    window.addEventListener('touchmove', handlePointerMove, { passive: true });

    const handleResize = () => {
      if (!container) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };
    window.addEventListener('resize', handleResize);

    // Smooth animation state variables
    let currentApertureOpen = 0.38; // 0 = closed, 1 = wide open
    let currentCamZ = 9.2;
    let currentSatY = 0.15;
    let currentBeamIntensity = 0.0;
    let animFrameId;
    const clock = new THREE.Clock();

    const animate = () => {
      animFrameId = requestAnimationFrame(animate);
      const elapsed = clock.getElapsedTime();
      const { stage: curStage, progress: curProg, isDraggingFile: dragging, reducedMotion: rm } =
        stateRef.current;

      const motionScale = rm ? 0.15 : 1.0;

      // Smooth pointer interpolation
      pointer.x += (pointer.targetX - pointer.x) * 0.06;
      pointer.y += (pointer.targetY - pointer.y) * 0.06;

      // Determine target mechanical states by User Journey Stage
      let targetAperture = 0.42;
      let targetCamZ = 9.0;
      let targetSatY = 0.25;
      let targetBeam = 0.0;

      if (dragging) {
        targetAperture = 0.96; // Iris opens wide to receive imagery
        targetCamZ = 7.8;
        targetSatY = 0.0;
        targetBeam = 0.55;
      } else if (curStage === 'arrival') {
        targetAperture = 0.48 + Math.sin(elapsed * 0.8) * 0.08 * motionScale;
        targetCamZ = 9.2;
        targetSatY = 0.32;
        targetBeam = 0.0;
      } else if (curStage === 'acquire') {
        targetAperture = 0.78;
        targetCamZ = 8.3;
        targetSatY = 0.15;
        targetBeam = 0.12;
      } else if (curStage === 'restoring') {
        // Rhythmic mechanical iris modulation during spectral reconstruction
        targetAperture = 0.52 + Math.sin(elapsed * 5.0) * 0.18 * motionScale;
        targetCamZ = 7.35;
        targetSatY = 0.0;
        targetBeam = 0.95;
      } else if (curStage === 'reveal') {
        targetAperture = 0.94;
        targetCamZ = 9.8;
        targetSatY = 0.55;
        targetBeam = 0.0;
      }

      currentApertureOpen += (targetAperture - currentApertureOpen) * 0.07;
      currentCamZ += (targetCamZ - currentCamZ) * 0.05;
      currentSatY += (targetSatY - currentSatY) * 0.05;
      currentBeamIntensity += (targetBeam - currentBeamIntensity) * 0.08;

      // Apply aperture blade rotation
      blades.forEach((b) => {
        // Rotate inward to close, outward to open
        const swing = (1.0 - currentApertureOpen) * 0.62;
        b.pivot.rotation.z = b.baseAngle - swing;
      });

      // Clamps expand slightly when aperture opens
      clamps.forEach((c, idx) => {
        const radialOffset = currentApertureOpen * 0.18 + (curStage === 'restoring' ? Math.sin(elapsed * 6 + idx) * 0.04 : 0);
        c.block.position.x = c.baseX + radialOffset;
        c.fin.rotation.y = 0.25 + currentApertureOpen * 0.25;
      });

      // Wing articulation
      const wingBreath = Math.sin(elapsed * 0.7) * 0.06 * motionScale;
      leftWing.rotation.y = 0.18 + wingBreath + (curStage === 'restoring' ? 0.15 : 0);
      rightWing.rotation.y = -0.18 - wingBreath - (curStage === 'restoring' ? 0.15 : 0);

      // Counter-rotating vernier calibration rings
      const spinMult = curStage === 'restoring' ? 3.2 : 0.45;
      vernierRing1.rotation.z += 0.004 * spinMult * motionScale;
      vernierRing2.rotation.z -= 0.006 * spinMult * motionScale;
      outerGimbal.rotation.z = Math.sin(elapsed * 0.35) * 0.08 * motionScale;

      // Satellite orbital float + mouse orientation
      satelliteRoot.position.y = currentSatY + Math.sin(elapsed * 1.1) * 0.12 * motionScale;
      satelliteRoot.rotation.y = pointer.x * 0.38 * motionScale + Math.sin(elapsed * 0.4) * 0.06;
      satelliteRoot.rotation.x = -pointer.y * 0.28 * motionScale + Math.cos(elapsed * 0.5) * 0.04;

      // Camera subtle parallax
      camera.position.z = currentCamZ;
      camera.position.x += (pointer.x * 0.65 * motionScale - camera.position.x) * 0.05;
      camera.position.y += (pointer.y * 0.45 * motionScale + 0.2 - camera.position.y) * 0.05;
      camera.lookAt(0, currentSatY * 0.5, 0);

      // Update shader uniforms
      screenMat.uniforms.uTime.value = elapsed;
      screenMat.uniforms.uScanProgress.value = curProg / 100;
      screenMat.uniforms.uIsRestoring.value = curStage === 'restoring' ? 1.0 : 0.0;

      beamMat.uniforms.uTime.value = elapsed;
      beamMat.uniforms.uIntensity.value = currentBeamIntensity;

      orbitalParticles.rotation.y = elapsed * 0.035 * motionScale;
      orbitArc1.rotation.z = elapsed * 0.05 * motionScale;
      orbitArc2.rotation.z = -elapsed * 0.04 * motionScale;

      renderer.render(scene, camera);
    };

    animate();

    return () => {
      cancelAnimationFrame(animFrameId);
      window.removeEventListener('mousemove', handlePointerMove);
      window.removeEventListener('touchmove', handlePointerMove);
      window.removeEventListener('resize', handleResize);
      if (renderer && renderer.domElement && container.contains(renderer.domElement)) {
        container.removeChild(renderer.domElement);
      }
      renderer.dispose();
      envRT.dispose();
    };
  }, []);

  return (
    <div
      ref={containerRef}
      className="fixed inset-0 w-full h-full pointer-events-none z-0"
      aria-hidden="true"
    />
  );
}

// ============================================================================
// 4. BEFORE / AFTER INTERACTIVE OPTICAL COMPARISON LOUPE & SLIDER
// ============================================================================
function OpticalComparisonStage({
  originalUrl,
  restoredUrl,
  maskUrl,
  viewMode, // 'split' | 'original' | 'restored' | 'mask'
  isFullscreen,
  onToggleFullscreen,
}) {
  const [sliderPos, setSliderPos] = useState(50);
  const [isDragging, setIsDragging] = useState(false);
  const frameRef = useRef(null);

  const updateSliderFromEvent = useCallback((clientX) => {
    if (!frameRef.current) return;
    const rect = frameRef.current.getBoundingClientRect();
    const relX = Math.max(0, Math.min(rect.width, clientX - rect.left));
    setSliderPos((relX / rect.width) * 100);
  }, []);

  useEffect(() => {
    if (!isDragging) return;
    const onMove = (e) => {
      const clientX = e.touches ? e.touches[0].clientX : e.clientX;
      updateSliderFromEvent(clientX);
    };
    const onUp = () => setIsDragging(false);

    window.addEventListener('mousemove', onMove);
    window.addEventListener('touchmove', onMove, { passive: true });
    window.addEventListener('mouseup', onUp);
    window.addEventListener('touchend', onUp);
    return () => {
      window.removeEventListener('mousemove', onMove);
      window.removeEventListener('touchmove', onMove);
      window.removeEventListener('mouseup', onUp);
      window.removeEventListener('touchend', onUp);
    };
  }, [isDragging, updateSliderFromEvent]);

  return (
    <div
      ref={frameRef}
      onMouseDown={(e) => {
        if (viewMode === 'split') {
          setIsDragging(true);
          updateSliderFromEvent(e.clientX);
        }
      }}
      onTouchStart={(e) => {
        if (viewMode === 'split' && e.touches[0]) {
          setIsDragging(true);
          updateSliderFromEvent(e.touches[0].clientX);
        }
      }}
      className={`relative select-none overflow-hidden rounded-2xl border border-[#56CFE1]/30 shadow-[0_0_80px_rgba(116,0,184,0.45)] bg-[#080618] transition-all duration-500 ${
        isFullscreen
          ? 'w-[92vw] h-[76vh] max-w-5xl'
          : 'w-full aspect-square max-w-[540px] max-h-[56vh]'
      } ${viewMode === 'split' ? 'cursor-ew-resize' : 'cursor-default'}`}
    >
      {/* Base Layer: Restored Terrain (or Mask / Original depending on mode) */}
      {viewMode === 'mask' && maskUrl ? (
        <img
          src={maskUrl}
          alt="Cloud Opacity Channel Mask"
          className="w-full h-full object-cover"
          draggable={false}
        />
      ) : viewMode === 'original' ? (
        <img
          src={originalUrl}
          alt="Cloud-Obscured Satellite Capture"
          className="w-full h-full object-cover"
          draggable={false}
        />
      ) : (
        <img
          src={restoredUrl}
          alt="Reconstructed Satellite Terrain"
          className="w-full h-full object-cover"
          draggable={false}
        />
      )}

      {/* Split Comparison Overlay: Cloud-Obscured Original clipped to left of slider */}
      {viewMode === 'split' && (
        <>
          <div
            className="absolute inset-0 overflow-hidden"
            style={{ clipPath: `inset(0 ${100 - sliderPos}% 0 0)` }}
          >
            <img
              src={originalUrl}
              alt="Cloud-Obscured Original"
              className="w-full h-full object-cover"
              draggable={false}
            />
          </div>

          {/* Optical Laser Divider & Tactile Handle */}
          <div
            className="absolute top-0 bottom-0 w-[2px] bg-gradient-to-b from-[#7400B8] via-[#80FFDB] to-[#48BFE3] shadow-[0_0_16px_#80FFDB]"
            style={{ left: `${sliderPos}%` }}
          >
            <div className="absolute top-1/2 -translate-x-1/2 -translate-y-1/2 w-10 h-10 rounded-full bg-[#0D0A26]/90 border-2 border-[#80FFDB] flex items-center justify-center shadow-[0_0_24px_rgba(128,255,219,0.75)] backdrop-blur-md">
              <ChevronLeft className="w-3.5 h-3.5 text-[#80FFDB] -mr-0.5" />
              <ChevronRight className="w-3.5 h-3.5 text-[#80FFDB] -ml-0.5" />
            </div>
          </div>

          {/* Corner Optical Axis Labels */}
          <div className="absolute top-3 left-3 px-2.5 py-1 rounded bg-[#09071C]/75 border border-[#5E60CE]/40 text-[10px] tracking-[0.2em] uppercase text-[#64DFDF] pointer-events-none">
            Obscured Input
          </div>
          <div className="absolute top-3 right-3 px-2.5 py-1 rounded bg-[#09071C]/75 border border-[#80FFDB]/40 text-[10px] tracking-[0.2em] uppercase text-[#80FFDB] pointer-events-none">
            Synthesized Output
          </div>
        </>
      )}

      {/* Fullscreen Toggle Button */}
      <button
        type="button"
        onClick={(e) => {
          e.stopPropagation();
          onToggleFullscreen();
        }}
        title={isFullscreen ? 'Exit Fullscreen' : 'Expand Optical Viewport'}
        className="absolute bottom-3 right-3 p-2.5 rounded-xl bg-[#09071C]/80 hover:bg-[#6930C3]/60 border border-[#56CFE1]/40 text-[#80FFDB] transition-colors z-10"
      >
        {isFullscreen ? <Minimize2 className="w-4 h-4" /> : <Maximize2 className="w-4 h-4" />}
      </button>
    </div>
  );
}

// ============================================================================
// 5. MAIN CLOUDRESTORE APPLICATION
// ============================================================================
export default function App() {
  // User Journey Stages: 'arrival' -> 'acquire' -> 'restoring' -> 'reveal'
  const [stage, setStage] = useState('arrival');
  const [webglSupported, setWebglSupported] = useState(true);
  const [reducedMotion, setReducedMotion] = useState(false);

  // Sample procedural orbital captures
  const [samples, setSamples] = useState([]);
  const [selectedSampleId, setSelectedSampleId] = useState(null);

  // Imagery state
  const [baseCleanUrl, setBaseCleanUrl] = useState(null); // Only populated for procedural samples
  const [obscuredUrl, setObscuredUrl] = useState(null);
  const [customMaskUrl, setCustomMaskUrl] = useState(null);
  const [restoredUrl, setRestoredUrl] = useState(null);
  const [imageLabel, setImageLabel] = useState('');

  // Cloud Simulator state
  const [simulatorOpen, setSimulatorOpen] = useState(false);
  const [cloudDensity, setCloudDensity] = useState(0);
  const [unmodifiedUploadUrl, setUnmodifiedUploadUrl] = useState(null);

  // Model selector for Keras backend integration layer
  const [selectedModel, setSelectedModel] = useState('pix2pix');

  // Restoration sequence progress
  const [progress, setProgress] = useState(0);
  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const [statusNotice, setStatusNotice] = useState('');

  // Reveal view controls
  const [viewMode, setViewMode] = useState('split'); // 'split' | 'original' | 'restored' | 'mask'
  const [isFullscreen, setIsFullscreen] = useState(false);

  const fileInputRef = useRef(null);
  const maskInputRef = useRef(null);
  const clientRef = useRef(new CloudRestoreClient({ demoMode: true }));

  // Detect reduced motion preference & initialize procedural orbital sample set
  useEffect(() => {
    const mq = window.matchMedia('(prefers-reduced-motion: reduce)');
    setReducedMotion(mq.matches);
    const listener = (e) => setReducedMotion(e.matches);
    mq.addEventListener('change', listener);

    const generated = generateProceduralSampleSet();
    setSamples(generated);
    if (generated[0]) {
      setSelectedSampleId(generated[0].id);
      setBaseCleanUrl(generated[0].cleanUrl);
      setObscuredUrl(generated[0].obscuredUrl);
      setCustomMaskUrl(generated[0].maskUrl);
      setImageLabel(generated[0].title);
    }

    return () => mq.removeEventListener('change', listener);
  }, []);

  // Select a procedural sample
  const handleSelectSample = useCallback((sample) => {
    setSelectedSampleId(sample.id);
    setBaseCleanUrl(sample.cleanUrl);
    setObscuredUrl(sample.obscuredUrl);
    setUnmodifiedUploadUrl(sample.cleanUrl);
    setCustomMaskUrl(sample.maskUrl);
    setImageLabel(sample.title);
    setCloudDensity(0.55);
    setRestoredUrl(null);
    setStatusNotice('');
  }, []);

  // Handle user PNG/JPG satellite imagery upload
  const processUploadedFile = useCallback((file) => {
    if (!file) return;
    if (!['image/png', 'image/jpeg', 'image/jpg'].includes(file.type)) {
      setStatusNotice('Please feed a PNG or JPG optical capture into the aperture.');
      return;
    }
    const reader = new FileReader();
    reader.onload = (ev) => {
      const dataUrl = ev.target.result;
      setSelectedSampleId(null);
      setBaseCleanUrl(null);
      setUnmodifiedUploadUrl(dataUrl);
      setObscuredUrl(dataUrl);
      setCustomMaskUrl(null);
      setCloudDensity(0);
      setRestoredUrl(null);
      setImageLabel(file.name.toUpperCase());
      setStatusNotice('');
      setStage('acquire');
    };
    reader.readAsDataURL(file);
  }, []);

  // Handle optional cloud opacity mask upload
  const handleMaskUpload = useCallback((file) => {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = (ev) => {
      setCustomMaskUrl(ev.target.result);
      setStatusNotice('Custom cloud-opacity channel linked.');
    };
    reader.readAsDataURL(file);
  }, []);

  // Interactive Cloud Simulator adjustment
  const handleCloudDensityChange = useCallback(
    async (newDensity) => {
      setCloudDensity(newDensity);
      const source = baseCleanUrl || unmodifiedUploadUrl;
      if (!source) return;
      if (newDensity <= 0.01) {
        setObscuredUrl(source);
        setCustomMaskUrl(null);
        return;
      }
      const { obscuredUrl: simObscured, maskUrl: simMask } = await applySyntheticCloudsToImage(
        source,
        newDensity,
        selectedSampleId ? 14.2 : 7.5
      );
      setObscuredUrl(simObscured);
      setCustomMaskUrl(simMask);
    },
    [baseCleanUrl, unmodifiedUploadUrl, selectedSampleId]
  );

  // Trigger the mechanical restoration sequence
  const handleInitiateRestoration = async () => {
    if (!obscuredUrl) return;
    setStage('restoring');
    setProgress(0);
    setViewMode('split');

    try {
      const result = await clientRef.current.reconstruct({
        cleanReferenceUrl: baseCleanUrl,
        obscuredUrl,
        maskUrl: customMaskUrl,
        modelType: selectedModel,
        onProgress: (p) => setProgress(p),
      });
      setRestoredUrl(result.restoredUrl);
      setTimeout(() => {
        setStage('reveal');
      }, 350);
    } catch (err) {
      setStatusNotice('Optical link interrupted. Please retry sequence.');
      setStage('acquire');
    }
  };

  // Download reconstructed image
  const handleDownload = () => {
    if (!restoredUrl) return;
    const link = document.createElement('a');
    link.href = restoredUrl;
    link.download = `CloudRestore_${selectedModel}_${Date.now()}.png`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
  };

  // Global drag-and-drop handlers feeding directly into the 3D aperture
  const handleDragOver = (e) => {
    e.preventDefault();
    if (!isDraggingFile) setIsDraggingFile(true);
  };

  const handleDragLeave = (e) => {
    e.preventDefault();
    if (e.currentTarget.contains(e.relatedTarget)) return;
    setIsDraggingFile(false);
  };

  const handleDrop = (e) => {
    e.preventDefault();
    setIsDraggingFile(false);
    const file = e.dataTransfer?.files?.[0];
    if (file) processUploadedFile(file);
  };

  return (
    <div
      onDragOver={handleDragOver}
      onDragLeave={handleDragLeave}
      onDrop={handleDrop}
      className="relative min-h-screen w-full overflow-x-hidden bg-[#060412] text-[#F0F7FF] selection:bg-[#7400B8] selection:text-[#80FFDB] font-sans"
    >
      {/* Atmospheric Radial Chroma Mesh */}
      <div
        className="fixed inset-0 pointer-events-none z-0 opacity-80"
        style={{
          background:
            'radial-gradient(circle at 50% 42%, rgba(94, 96, 206, 0.22) 0%, rgba(116, 0, 184, 0.14) 36%, rgba(6, 4, 18, 0.96) 78%)',
        }}
      />

      {/* Interactive 3D Satellite & Optical Aperture Instrument */}
      {webglSupported ? (
        <OpticalSatelliteViewport
          stage={stage}
          progress={progress}
          activeImageUrl={obscuredUrl}
          restoredImageUrl={restoredUrl}
          isDraggingFile={isDraggingFile}
          reducedMotion={reducedMotion}
          onSceneReady={setWebglSupported}
        />
      ) : (
        /* Graceful SVG Optical Fallback when WebGL is disabled */
        <div className="fixed inset-0 flex items-center justify-center pointer-events-none opacity-35">
          <svg viewBox="0 0 400 400" className="w-[420px] h-[420px] animate-spin" style={{ animationDuration: '48s' }}>
            <circle cx="200" cy="200" r="170" fill="none" stroke="#5E60CE" strokeWidth="1.5" strokeDasharray="12 8" />
            <circle cx="200" cy="200" r="125" fill="none" stroke="#48BFE3" strokeWidth="2" />
            <polygon points="200,45 335,122 335,278 200,355 65,278 65,122" fill="none" stroke="#80FFDB" strokeWidth="1" />
          </svg>
        </div>
      )}

      {/* Drag-and-Drop Aperture Engagement Veil */}
      {isDraggingFile && (
        <div className="fixed inset-0 z-50 flex items-center justify-center bg-[#060412]/70 backdrop-blur-sm border-2 border-dashed border-[#80FFDB] m-4 rounded-3xl pointer-events-none">
          <div className="text-center space-y-3">
            <ApertureIcon className="w-14 h-14 text-[#80FFDB] mx-auto animate-spin" style={{ animationDuration: '4s' }} />
            <p className="text-xl font-light tracking-[0.28em] uppercase text-[#80FFDB]">
              Release Capture Into Optical Core
            </p>
            <p className="text-xs tracking-[0.2em] uppercase text-[#64DFDF]">
              PNG / JPG Spectral Input
            </p>
          </div>
        </div>
      )}

      {/* ====================================================================
          TOP INSTRUMENT HEADER (MINIMAL ARCHITECTURAL CHROME)
         ==================================================================== */}
      <header className="relative z-20 flex items-center justify-between px-6 sm:px-10 pt-6 pb-2">
        <button
          type="button"
          onClick={() => setStage('arrival')}
          className="group flex items-center gap-3.5 text-left focus:outline-none"
        >
          <div className="relative w-9 h-9 flex items-center justify-center">
            <span className="absolute inset-0 rotate-45 border border-[#56CFE1]/70 group-hover:rotate-90 transition-transform duration-500" />
            <span className="w-2.5 h-2.5 bg-[#80FFDB] shadow-[0_0_12px_#80FFDB]" />
          </div>
          <div>
            <span className="block text-base sm:text-lg font-semibold tracking-[0.28em] uppercase bg-gradient-to-r from-[#80FFDB] via-[#56CFE1] to-[#5E60CE] bg-clip-text text-transparent">
              CloudRestore
            </span>
            <span className="block text-[10px] tracking-[0.26em] uppercase text-[#4EA8DE]/80">
              Orbital Optical Instrument
            </span>
          </div>
        </button>

        {/* Right Controls: Stage Breadcrumb & Demonstration Mode Disclosure */}
        <div className="flex items-center gap-3 sm:gap-5">
          <div
            className="hidden md:flex items-center gap-2 px-3 py-1.5 rounded-lg bg-[#0D0A24]/80 border border-[#5E60CE]/35 text-[10px] tracking-[0.2em] uppercase text-[#72EFDD]"
            title="Prototype demonstration mode: visual reconstructions are synthesized simulations rather than verified ground-truth inference."
          >
            <span className="w-1.5 h-1.5 rounded-full bg-[#80FFDB] animate-pulse" />
            <span>Demo Synthesis Mode</span>
          </div>

          {stage !== 'arrival' && (
            <button
              type="button"
              onClick={() => setStage('acquire')}
              className="px-3.5 py-2 rounded-lg bg-[#0F0C29]/80 hover:bg-[#6930C3]/40 border border-[#48BFE3]/40 text-xs tracking-[0.2em] uppercase text-[#80FFDB] transition-all"
            >
              Aperture Feed
            </button>
          )}
        </div>
      </header>

      {/* ====================================================================
          MAIN SPATIAL VIEWPORT — ADAPTIVE TO USER JOURNEY STAGE
         ==================================================================== */}
      <main className="relative z-10 flex flex-col justify-between min-h-[calc(100vh-84px)] px-6 sm:px-10 pb-8">
        {/* ------------------------------------------------------------------
            STAGE 1: ARRIVAL — CINEMATIC INSTRUMENT OPENING
           ------------------------------------------------------------------ */}
        {stage === 'arrival' && (
          <div className="flex-1 flex flex-col justify-between py-6 sm:py-10">
            {/* Upper Architectural Typography */}
            <div className="max-w-xl space-y-4 mt-2 sm:mt-6">
              <div className="inline-flex items-center gap-2.5 text-[11px] tracking-[0.32em] uppercase text-[#64DFDF]">
                <span className="w-6 h-[1px] bg-[#64DFDF]" />
                <span>Sub-Orbital Spectral Reconstruction</span>
              </div>
              <h1 className="text-4xl sm:text-6xl font-light tracking-[-0.02em] leading-[1.05] text-white">
                Penetrate the{' '}
                <span className="font-normal bg-gradient-to-r from-[#80FFDB] via-[#48BFE3] to-[#7400B8] bg-clip-text text-transparent">
                  Atmospheric Veil.
                </span>
              </h1>
              <p className="text-sm sm:text-base text-[#B8D4F2]/80 max-w-md leading-relaxed font-light">
                Feed cloud-obscured orbital imagery directly into the optical aperture to synthesize underlying planetary terrain.
              </p>
            </div>

            {/* Bottom Action Dock */}
            <div className="flex flex-col sm:flex-row items-start sm:items-end justify-between gap-6 mt-auto pt-12">
              <div className="flex flex-wrap items-center gap-4">
                <button
                  type="button"
                  onClick={() => setStage('acquire')}
                  className="group relative px-7 py-4 rounded-xl bg-gradient-to-r from-[#7400B8] via-[#5E60CE] to-[#48BFE3] text-white font-medium text-xs tracking-[0.26em] uppercase shadow-[0_0_35px_rgba(86,207,225,0.35)] hover:shadow-[0_0_50px_rgba(128,255,219,0.55)] transition-all duration-300 flex items-center gap-3"
                >
                  <ApertureIcon className="w-4 h-4 text-[#80FFDB] group-hover:rotate-90 transition-transform duration-500" />
                  <span>Engage Optical Aperture</span>
                </button>

                <button
                  type="button"
                  onClick={() => fileInputRef.current?.click()}
                  className="px-6 py-4 rounded-xl bg-[#0B0920]/80 hover:bg-[#16123B] border border-[#56CFE1]/40 text-xs tracking-[0.24em] uppercase text-[#80FFDB] transition-all flex items-center gap-2.5 backdrop-blur-md"
                >
                  <Upload className="w-4 h-4" />
                  <span>Feed Capture</span>
                </button>
              </div>

              <div className="text-[11px] tracking-[0.2em] uppercase text-[#5390D9]/80 max-w-xs sm:text-right">
                Move cursor to orient gimbal // Drag & drop PNG or JPG anywhere
              </div>
            </div>
          </div>
        )}

        {/* ------------------------------------------------------------------
            STAGE 2: IMAGE ACQUISITION — FEEDING THE SATELLITE LENS
           ------------------------------------------------------------------ */}
        {stage === 'acquire' && (
          <div className="flex-1 flex flex-col lg:flex-row items-center lg:items-stretch justify-between gap-8 py-4">
            {/* Left Column: Optical Input & Cloud Simulator */}
            <div className="w-full lg:w-[360px] flex flex-col justify-between gap-5 bg-[#09071C]/75 backdrop-blur-xl border border-[#5E60CE]/35 rounded-2xl p-5 sm:p-6 shadow-[0_20px_60px_rgba(0,0,0,0.65)]">
              <div className="space-y-5">
                <div className="flex items-center justify-between border-b border-[#5E60CE]/25 pb-3">
                  <span className="text-[11px] tracking-[0.26em] uppercase text-[#80FFDB]">
                    01 // Optical Input
                  </span>
                  <span className="text-[10px] tracking-[0.18em] uppercase text-[#5390D9]">
                    64×64 Tensor Ready
                  </span>
                </div>

                {/* Dropzone / File Picker */}
                <div
                  onClick={() => fileInputRef.current?.click()}
                  className="group cursor-pointer rounded-xl border border-dashed border-[#48BFE3]/50 hover:border-[#80FFDB] bg-[#0E0B29]/70 hover:bg-[#16123D]/80 p-5 text-center transition-all"
                >
                  <Upload className="w-6 h-6 text-[#56CFE1] group-hover:text-[#80FFDB] mx-auto mb-2 group-hover:-translate-y-0.5 transition-transform" />
                  <p className="text-xs tracking-[0.2em] uppercase text-white">
                    Load Satellite Imagery
                  </p>
                  <p className="text-[11px] text-[#4EA8DE]/80 mt-1">
                    Drop PNG / JPG or browse device
                  </p>
                </div>

                {/* Optional Cloud-Opacity Mask Channel Upload */}
                <div className="flex items-center justify-between gap-2 pt-1">
                  <button
                    type="button"
                    onClick={() => maskInputRef.current?.click()}
                    className="flex-1 py-2.5 px-3 rounded-lg bg-[#0E0B29]/90 hover:bg-[#6930C3]/30 border border-[#5E60CE]/40 text-[11px] tracking-[0.16em] uppercase text-[#72EFDD] flex items-center justify-center gap-2 transition-colors"
                  >
                    <Layers className="w-3.5 h-3.5" />
                    <span>{customMaskUrl ? 'Mask Channel Active' : '+ Cloud Mask (Optional)'}</span>
                  </button>
                  {customMaskUrl && !selectedSampleId && (
                    <button
                      type="button"
                      onClick={() => setCustomMaskUrl(null)}
                      title="Clear custom mask"
                      className="p-2.5 rounded-lg bg-[#0E0B29] border border-[#5E60CE]/40 text-[#64DFDF] hover:text-white"
                    >
                      <X className="w-3.5 h-3.5" />
                    </button>
                  )}
                </div>

                {/* Optional Interactive Cloud Simulator */}
                <div className="pt-2 border-t border-[#5E60CE]/25">
                  <button
                    type="button"
                    onClick={() => setSimulatorOpen(!simulatorOpen)}
                    className="w-full flex items-center justify-between text-[11px] tracking-[0.2em] uppercase text-[#64DFDF] hover:text-[#80FFDB] py-1"
                  >
                    <span className="flex items-center gap-2">
                      <Cloud className="w-3.5 h-3.5" />
                      <span>Cloud Cover Simulator</span>
                    </span>
                    <span>{simulatorOpen ? '−' : '+'}</span>
                  </button>

                  {simulatorOpen && (
                    <div className="mt-3 space-y-2.5 bg-[#0D0A26] p-3.5 rounded-xl border border-[#4EA8DE]/25">
                      <div className="flex justify-between text-[10px] tracking-[0.18em] uppercase text-[#72EFDD]">
                        <span>Atmospheric Opacity</span>
                        <span>{Math.round(cloudDensity * 100)}%</span>
                      </div>
                      <input
                        type="range"
                        min="0"
                        max="0.95"
                        step="0.05"
                        value={cloudDensity}
                        onChange={(e) => handleCloudDensityChange(parseFloat(e.target.value))}
                        className="w-full accent-[#80FFDB] cursor-pointer"
                      />
                    </div>
                  )}
                </div>

                {/* Keras Model Pipeline Selector */}
                <div className="pt-2 border-t border-[#5E60CE]/25 space-y-2">
                  <span className="block text-[10px] tracking-[0.22em] uppercase text-[#5390D9]">
                    Reconstruction Pipeline
                  </span>
                  <div className="grid grid-cols-3 gap-1.5">
                    {[
                      { id: 'unet', label: 'U-Net' },
                      { id: 'autoencoder', label: 'AutoEnc' },
                      { id: 'pix2pix', label: 'Pix2Pix' },
                    ].map((m) => (
                      <button
                        key={m.id}
                        type="button"
                        onClick={() => setSelectedModel(m.id)}
                        className={`py-2 rounded-lg text-[11px] tracking-[0.14em] uppercase border transition-all ${
                          selectedModel === m.id
                            ? 'bg-[#6930C3]/55 border-[#80FFDB] text-[#80FFDB] shadow-[0_0_15px_rgba(128,255,219,0.25)]'
                            : 'bg-[#0D0A26]/80 border-[#5E60CE]/30 text-[#B8D4F2]/70 hover:text-white'
                        }`}
                      >
                        {m.label}
                      </button>
                    ))}
                  </div>
                </div>
              </div>

              {statusNotice && (
                <p className="text-[11px] text-[#80FFDB] tracking-wide">{statusNotice}</p>
              )}

              {/* Primary Trigger Button */}
              <button
                type="button"
                onClick={handleInitiateRestoration}
                disabled={!obscuredUrl}
                className="w-full py-4 rounded-xl bg-gradient-to-r from-[#7400B8] via-[#5390D9] to-[#64DFDF] hover:brightness-110 disabled:opacity-40 text-white font-semibold text-xs tracking-[0.26em] uppercase shadow-[0_0_30px_rgba(100,223,223,0.35)] transition-all flex items-center justify-center gap-3"
              >
                <ApertureIcon className="w-4 h-4 text-[#80FFDB]" />
                <span>Reconstruct Terrain</span>
              </button>
            </div>

            {/* Center Spacer: Keeps the 3D Satellite Optical Core Unobstructed */}
            <div className="hidden lg:flex flex-col items-center justify-end pb-4 pointer-events-none">
              <div className="px-4 py-2 rounded-full bg-[#09071C]/70 border border-[#56CFE1]/30 backdrop-blur-md text-[10px] tracking-[0.26em] uppercase text-[#80FFDB]">
                Loaded in Aperture // {imageLabel || 'Awaiting Target'}
              </div>
            </div>

            {/* Right Column: Integrated Orbital Sample Gallery */}
            <div className="w-full lg:w-[340px] flex flex-col justify-between bg-[#09071C]/75 backdrop-blur-xl border border-[#5E60CE]/35 rounded-2xl p-5 sm:p-6 shadow-[0_20px_60px_rgba(0,0,0,0.65)]">
              <div className="space-y-4">
                <div className="flex items-center justify-between border-b border-[#5E60CE]/25 pb-3">
                  <span className="text-[11px] tracking-[0.26em] uppercase text-[#80FFDB]">
                    02 // Orbital Captures
                  </span>
                  <Compass className="w-3.5 h-3.5 text-[#56CFE1]" />
                </div>

                <div className="grid grid-cols-2 lg:grid-cols-1 gap-3 max-h-[48vh] overflow-y-auto pr-1">
                  {samples.map((sample) => {
                    const active = selectedSampleId === sample.id;
                    return (
                      <button
                        key={sample.id}
                        type="button"
                        onClick={() => handleSelectSample(sample)}
                        className={`group flex items-center gap-3.5 p-2.5 rounded-xl border text-left transition-all ${
                          active
                            ? 'bg-[#6930C3]/35 border-[#80FFDB] shadow-[0_0_20px_rgba(128,255,219,0.2)]'
                            : 'bg-[#0D0A26]/70 border-[#5E60CE]/25 hover:border-[#48BFE3]/60'
                        }`}
                      >
                        <img
                          src={sample.obscuredUrl}
                          alt={sample.title}
                          className="w-14 h-14 rounded-lg object-cover border border-[#56CFE1]/30 shrink-0"
                        />
                        <div className="min-w-0">
                          <p className="text-[11px] font-medium tracking-[0.14em] uppercase text-white truncate">
                            {sample.title.split('//')[1] || sample.title}
                          </p>
                          <p className="text-[11px] text-[#72EFDD]/75 line-clamp-2 mt-0.5 leading-snug">
                            {sample.subtitle}
                          </p>
                        </div>
                      </button>
                    );
                  })}
                </div>
              </div>

              <p className="text-[10px] tracking-[0.16em] uppercase text-[#4EA8DE]/75 pt-4 border-t border-[#5E60CE]/20">
                Demonstration synthesis mode active. Reconstructed output illustrates estimated surface structure.
              </p>
            </div>
          </div>
        )}

        {/* ------------------------------------------------------------------
            STAGE 3: RESTORATION — CINEMATIC OPTICAL SCAN SEQUENCE
           ------------------------------------------------------------------ */}
        {stage === 'restoring' && (
          <div className="flex-1 flex flex-col items-center justify-end pb-10 pointer-events-none">
            <div className="w-full max-w-md bg-[#09071C]/80 backdrop-blur-xl border border-[#80FFDB]/40 rounded-2xl p-6 text-center space-y-4 shadow-[0_0_60px_rgba(116,0,184,0.5)]">
              <div className="flex items-center justify-between text-[11px] tracking-[0.26em] uppercase text-[#80FFDB]">
                <span>Optical Synthesis</span>
                <span>{progress}%</span>
              </div>

              {/* Spectral Progress Bar */}
              <div className="w-full h-1.5 bg-[#151238] rounded-full overflow-hidden">
                <div
                  className="h-full bg-gradient-to-r from-[#7400B8] via-[#48BFE3] to-[#80FFDB] transition-all duration-200"
                  style={{ width: `${progress}%` }}
                />
              </div>

              <p className="text-xs tracking-[0.2em] uppercase text-[#64DFDF]">
                {progress < 35
                  ? 'Aligning Iris Blades & Cloud Channel...'
                  : progress < 75
                  ? `Projecting ${selectedModel.toUpperCase()} Spectral Pass...`
                  : 'Resolving Surface Continuity...'}
              </p>
            </div>
          </div>
        )}

        {/* ------------------------------------------------------------------
            STAGE 4: REVEAL — INTERACTIVE COMPARISON & EXPORT
           ------------------------------------------------------------------ */}
        {stage === 'reveal' && restoredUrl && (
          <div className="flex-1 flex flex-col items-center justify-center gap-5 py-2">
            {/* Interactive Comparison Viewport */}
            <OpticalComparisonStage
              originalUrl={obscuredUrl}
              restoredUrl={restoredUrl}
              maskUrl={customMaskUrl}
              viewMode={viewMode}
              isFullscreen={isFullscreen}
              onToggleFullscreen={() => setIsFullscreen(!isFullscreen)}
            />

            {/* Tactile Instrument Control Bar */}
            <div className="flex flex-wrap items-center justify-center gap-2.5 sm:gap-3 bg-[#09071C]/85 backdrop-blur-xl border border-[#5E60CE]/40 px-4 py-3 rounded-2xl shadow-[0_15px_50px_rgba(0,0,0,0.75)]">
              {/* View Mode Switcher */}
              <div className="flex items-center bg-[#0F0C29] p-1 rounded-xl border border-[#5E60CE]/30">
                {[
                  { id: 'split', label: 'Split Slider' },
                  { id: 'original', label: 'Obscured' },
                  { id: 'restored', label: 'Restored' },
                  ...(customMaskUrl ? [{ id: 'mask', label: 'Cloud Mask' }] : []),
                ].map((tab) => (
                  <button
                    key={tab.id}
                    type="button"
                    onClick={() => setViewMode(tab.id)}
                    className={`px-3 py-1.5 rounded-lg text-[11px] tracking-[0.16em] uppercase transition-all ${
                      viewMode === tab.id
                        ? 'bg-gradient-to-r from-[#6930C3] to-[#4EA8DE] text-white shadow-sm'
                        : 'text-[#72EFDD]/75 hover:text-white'
                    }`}
                  >
                    {tab.label}
                  </button>
                ))}
              </div>

              {/* Download Reconstructed Image */}
              <button
                type="button"
                onClick={handleDownload}
                className="px-4 py-2.5 rounded-xl bg-gradient-to-r from-[#5390D9] to-[#64DFDF] text-[#050410] font-semibold text-[11px] tracking-[0.2em] uppercase hover:brightness-110 transition-all flex items-center gap-2"
              >
                <Download className="w-3.5 h-3.5" />
                <span>Export PNG</span>
              </button>

              {/* Restore Another Image */}
              <button
                type="button"
                onClick={() => {
                  setIsFullscreen(false);
                  setStage('acquire');
                }}
                className="px-4 py-2.5 rounded-xl bg-[#120E30] hover:bg-[#6930C3]/40 border border-[#56CFE1]/40 text-[#80FFDB] text-[11px] tracking-[0.2em] uppercase transition-all flex items-center gap-2"
              >
                <RefreshCw className="w-3.5 h-3.5" />
                <span>New Capture</span>
              </button>
            </div>

            {/* Clear Demonstration Synthesis Notice */}
            <p className="text-[10px] tracking-[0.18em] uppercase text-[#56CFE1]/75 text-center max-w-lg">
              Demonstration Mode // Reconstructed imagery represents simulated visual synthesis, not verified ground-truth telemetry.
            </p>
          </div>
        )}
      </main>

      {/* Hidden Accessible File Inputs */}
      <input
        ref={fileInputRef}
        type="file"
        accept="image/png,image/jpeg,image/jpg"
        onChange={(e) => {
          if (e.target.files?.[0]) processUploadedFile(e.target.files[0]);
          e.target.value = '';
        }}
        className="hidden"
        aria-label="Upload satellite image"
      />
      <input
        ref={maskInputRef}
        type="file"
        accept="image/png,image/jpeg,image/jpg"
        onChange={(e) => {
          if (e.target.files?.[0]) handleMaskUpload(e.target.files[0]);
          e.target.value = '';
        }}
        className="hidden"
        aria-label="Upload cloud opacity mask"
      />
    </div>
  );
}