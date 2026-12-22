import { createRng } from './dataset.ts';
import type { ModelKey } from './types.ts';

export interface ClassifierModel {
  key: ModelKey;
  predictProba(X: number[][]): number[];
  predictOne(x: number[]): number;
  getFeatureImportances(featureCount: number): number[];
}

function sigmoid(z: number): number {
  if (z >= 0) {
    const e = Math.exp(-Math.min(z, 30));
    return 1 / (1 + e);
  }
  const e = Math.exp(Math.max(z, -30));
  return e / (1 + e);
}

/* -------------------------------------------------------------------------- */
/* 1. Logistic Regression (L2-regularized, Adam optimizer, optional weighting) */
/* -------------------------------------------------------------------------- */

export interface LogisticParams {
  C: number;
  classWeight: 'balanced' | 'none';
}

export function trainLogisticRegression(
  X: number[][],
  y: number[],
  params: LogisticParams
): ClassifierModel {
  const n = X.length;
  const d = X[0]?.length ?? 0;
  const weights = new Float64Array(d);
  let bias = 0;

  const posCount = y.reduce((s, v) => s + v, 0);
  const negCount = n - posCount;
  const posWeight =
    params.classWeight === 'balanced' && posCount > 0 ? n / (2 * posCount) : 1;
  const negWeight =
    params.classWeight === 'balanced' && negCount > 0 ? n / (2 * negCount) : 1;
  const sampleWeightSum = posCount * posWeight + negCount * negWeight || n;

  // L2 regularization strength lambda = 1 / C
  const lambda = 1 / Math.max(0.01, params.C);

  // Adam optimizer state for rapid, deterministic convergence
  const mW = new Float64Array(d);
  const vW = new Float64Array(d);
  let mB = 0;
  let vB = 0;
  const lr = 0.08;
  const beta1 = 0.9;
  const beta2 = 0.999;
  const eps = 1e-8;
  const epochs = 180;

  for (let epoch = 1; epoch <= epochs; epoch++) {
    const gradW = new Float64Array(d);
    let gradB = 0;

    for (let i = 0; i < n; i++) {
      const xi = X[i];
      let z = bias;
      for (let j = 0; j < d; j++) {
        z += weights[j] * xi[j];
      }
      const p = sigmoid(z);
      const sw = y[i] === 1 ? posWeight : negWeight;
      const err = (p - y[i]) * sw;
      gradB += err;
      for (let j = 0; j < d; j++) {
        gradW[j] += err * xi[j];
      }
    }

    const b1Pow = 1 - beta1 ** epoch;
    const b2Pow = 1 - beta2 ** epoch;

    const gb = gradB / sampleWeightSum;
    mB = beta1 * mB + (1 - beta1) * gb;
    vB = beta2 * vB + (1 - beta2) * gb * gb;
    bias -= (lr * (mB / b1Pow)) / (Math.sqrt(vB / b2Pow) + eps);

    for (let j = 0; j < d; j++) {
      const gj = gradW[j] / sampleWeightSum + (lambda * weights[j]) / Math.max(1, n);
      mW[j] = beta1 * mW[j] + (1 - beta1) * gj;
      vW[j] = beta2 * vW[j] + (1 - beta2) * gj * gj;
      weights[j] -= (lr * (mW[j] / b1Pow)) / (Math.sqrt(vW[j] / b2Pow) + eps);
    }
  }

  const predictOne = (x: number[]): number => {
    let z = bias;
    for (let j = 0; j < d; j++) {
      z += weights[j] * x[j];
    }
    return sigmoid(z);
  };

  return {
    key: 'logistic_regression',
    predictOne,
    predictProba: (rows) => rows.map(predictOne),
    getFeatureImportances: (count) => {
      const out = new Array<number>(count).fill(0);
      for (let j = 0; j < Math.min(d, count); j++) {
        out[j] = Math.abs(weights[j]);
      }
      return out;
    },
  };
}

/* -------------------------------------------------------------------------- */
/* Shared Fast Decision Tree Builder (Gini for RF, MSE residual for GBM)      */
/* -------------------------------------------------------------------------- */

interface TreeNode {
  leaf: boolean;
  value: number;
  feature?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

function evalTree(node: TreeNode, x: number[]): number {
  let curr = node;
  while (!curr.leaf) {
    if (x[curr.feature!] <= curr.threshold!) {
      curr = curr.left!;
    } else {
      curr = curr.right!;
    }
  }
  return curr.value;
}

function uniqueThresholds(values: number[], maxBins = 10): number[] {
  if (values.length <= 1) return [];
  const sorted = [...values].sort((a, b) => a - b);
  const first = sorted[0];
  const last = sorted[sorted.length - 1];
  if (first === last) return [];

  // Fast binary detection (one-hot columns)
  if (sorted.length > 2 && first === 0 && last === 1) {
    return [0.5];
  }

  const thresholds: number[] = [];
  const steps = Math.min(maxBins, sorted.length - 1);
  for (let i = 1; i <= steps; i++) {
    const idx = Math.floor((i * sorted.length) / (steps + 1));
    const t = (sorted[idx - 1] + sorted[idx]) * 0.5;
    if (thresholds.length === 0 || t > thresholds[thresholds.length - 1] + 1e-9) {
      thresholds.push(t);
    }
  }
  return thresholds;
}

function sampleFeatureIndices(
  d: number,
  maxFeatures: number,
  rng: () => number
): number[] {
  const pool = new Array<number>(d);
  for (let i = 0; i < d; i++) pool[i] = i;
  const k = Math.max(1, Math.min(d, maxFeatures));
  for (let i = 0; i < k; i++) {
    const j = i + Math.floor(rng() * (d - i));
    const tmp = pool[i];
    pool[i] = pool[j];
    pool[j] = tmp;
  }
  return pool.slice(0, k);
}

function buildGiniTree(
  X: number[][],
  y: number[],
  indices: number[],
  depth: number,
  maxDepth: number,
  minSamplesLeaf: number,
  maxFeatures: number,
  rng: () => number,
  importances: Float64Array
): TreeNode {
  const n = indices.length;
  let pos = 0;
  for (let i = 0; i < n; i++) pos += y[indices[i]];
  const prob = n > 0 ? pos / n : 0;

  if (depth >= maxDepth || n < minSamplesLeaf * 2 || pos === 0 || pos === n) {
    return { leaf: true, value: prob };
  }

  const d = X[0].length;
  const parentGini = 1 - prob * prob - (1 - prob) * (1 - prob);
  const featSubset = sampleFeatureIndices(d, maxFeatures, rng);

  let bestGain = 1e-6;
  let bestFeature = -1;
  let bestThreshold = 0;

  for (const f of featSubset) {
    const vals = new Array<number>(n);
    for (let i = 0; i < n; i++) vals[i] = X[indices[i]][f];
    const thresholds = uniqueThresholds(vals, 8);
    for (const thr of thresholds) {
      let leftN = 0;
      let leftPos = 0;
      for (let i = 0; i < n; i++) {
        const idx = indices[i];
        if (X[idx][f] <= thr) {
          leftN++;
          leftPos += y[idx];
        }
      }
      const rightN = n - leftN;
      if (leftN < minSamplesLeaf || rightN < minSamplesLeaf) continue;
      const rightPos = pos - leftPos;

      const lp = leftPos / leftN;
      const rp = rightPos / rightN;
      const leftGini = 1 - lp * lp - (1 - lp) * (1 - lp);
      const rightGini = 1 - rp * rp - (1 - rp) * (1 - rp);
      const weighted = (leftN / n) * leftGini + (rightN / n) * rightGini;
      const gain = parentGini - weighted;
      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = f;
        bestThreshold = thr;
      }
    }
  }

  if (bestFeature === -1) {
    return { leaf: true, value: prob };
  }

  importances[bestFeature] += bestGain * n;

  const leftIdx: number[] = [];
  const rightIdx: number[] = [];
  for (let i = 0; i < n; i++) {
    const idx = indices[i];
    if (X[idx][bestFeature] <= bestThreshold) leftIdx.push(idx);
    else rightIdx.push(idx);
  }

  return {
    leaf: false,
    value: prob,
    feature: bestFeature,
    threshold: bestThreshold,
    left: buildGiniTree(
      X,
      y,
      leftIdx,
      depth + 1,
      maxDepth,
      minSamplesLeaf,
      maxFeatures,
      rng,
      importances
    ),
    right: buildGiniTree(
      X,
      y,
      rightIdx,
      depth + 1,
      maxDepth,
      minSamplesLeaf,
      maxFeatures,
      rng,
      importances
    ),
  };
}

/* -------------------------------------------------------------------------- */
/* 2. Random Forest Classifier (Bagged Gini Trees)                            */
/* -------------------------------------------------------------------------- */

export interface RandomForestParams {
  nEstimators: number;
  maxDepth: number;
}

export function trainRandomForest(
  X: number[][],
  y: number[],
  params: RandomForestParams,
  seed = 42
): ClassifierModel {
  const rng = createRng(seed);
  const n = X.length;
  const d = X[0]?.length ?? 0;
  const maxFeatures = Math.max(2, Math.round(Math.sqrt(d) * 1.35));
  const minSamplesLeaf = Math.max(5, Math.round(n * 0.012));
  const importances = new Float64Array(d);
  const trees: TreeNode[] = [];

  for (let t = 0; t < params.nEstimators; t++) {
    const boot = new Array<number>(n);
    for (let i = 0; i < n; i++) {
      boot[i] = Math.floor(rng() * n);
    }
    trees.push(
      buildGiniTree(X, y, boot, 0, params.maxDepth, minSamplesLeaf, maxFeatures, rng, importances)
    );
  }

  const predictOne = (x: number[]): number => {
    let sum = 0;
    for (let t = 0; t < trees.length; t++) sum += evalTree(trees[t], x);
    return sum / Math.max(1, trees.length);
  };

  return {
    key: 'random_forest',
    predictOne,
    predictProba: (rows) => rows.map(predictOne),
    getFeatureImportances: (count) => {
      const out = new Array<number>(count).fill(0);
      const total = importances.reduce((s, v) => s + v, 0) || 1;
      for (let j = 0; j < Math.min(d, count); j++) out[j] = importances[j] / total;
      return out;
    },
  };
}

/* -------------------------------------------------------------------------- */
/* 3. Gradient Boosted Trees (Log-loss negative gradient boosting)            */
/* -------------------------------------------------------------------------- */

function buildRegressionTree(
  X: number[][],
  residuals: number[],
  hessians: number[],
  indices: number[],
  depth: number,
  maxDepth: number,
  minSamplesLeaf: number,
  maxFeatures: number,
  rng: () => number,
  importances: Float64Array
): TreeNode {
  const n = indices.length;
  let sumR = 0;
  let sumH = 0;
  for (let i = 0; i < n; i++) {
    const idx = indices[i];
    sumR += residuals[idx];
    sumH += hessians[idx];
  }
  // Newton-Raphson leaf weight with L2 lambda=1.0
  const leafWeight = sumR / (sumH + 1.0);

  if (depth >= maxDepth || n < minSamplesLeaf * 2) {
    return { leaf: true, value: Math.max(-2.5, Math.min(2.5, leafWeight)) };
  }

  const d = X[0].length;
  const parentScore = (sumR * sumR) / (sumH + 1.0);
  const featSubset = sampleFeatureIndices(d, maxFeatures, rng);

  let bestGain = 1e-5;
  let bestFeature = -1;
  let bestThreshold = 0;

  for (const f of featSubset) {
    const vals = new Array<number>(n);
    for (let i = 0; i < n; i++) vals[i] = X[indices[i]][f];
    const thresholds = uniqueThresholds(vals, 8);
    for (const thr of thresholds) {
      let lR = 0;
      let lH = 0;
      let lN = 0;
      for (let i = 0; i < n; i++) {
        const idx = indices[i];
        if (X[idx][f] <= thr) {
          lN++;
          lR += residuals[idx];
          lH += hessians[idx];
        }
      }
      const rN = n - lN;
      if (lN < minSamplesLeaf || rN < minSamplesLeaf) continue;
      const rR = sumR - lR;
      const rH = sumH - lH;
      const gain =
        (lR * lR) / (lH + 1.0) + (rR * rR) / (rH + 1.0) - parentScore;
      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = f;
        bestThreshold = thr;
      }
    }
  }

  if (bestFeature === -1) {
    return { leaf: true, value: Math.max(-2.5, Math.min(2.5, leafWeight)) };
  }

  importances[bestFeature] += bestGain;

  const leftIdx: number[] = [];
  const rightIdx: number[] = [];
  for (let i = 0; i < n; i++) {
    const idx = indices[i];
    if (X[idx][bestFeature] <= bestThreshold) leftIdx.push(idx);
    else rightIdx.push(idx);
  }

  return {
    leaf: false,
    value: leafWeight,
    feature: bestFeature,
    threshold: bestThreshold,
    left: buildRegressionTree(
      X,
      residuals,
      hessians,
      leftIdx,
      depth + 1,
      maxDepth,
      minSamplesLeaf,
      maxFeatures,
      rng,
      importances
    ),
    right: buildRegressionTree(
      X,
      residuals,
      hessians,
      rightIdx,
      depth + 1,
      maxDepth,
      minSamplesLeaf,
      maxFeatures,
      rng,
      importances
    ),
  };
}

export interface GradientBoostingParams {
  nEstimators: number;
  learningRate: number;
  maxDepth: number;
}

export function trainGradientBoosting(
  X: number[][],
  y: number[],
  params: GradientBoostingParams,
  seed = 108
): ClassifierModel {
  const rng = createRng(seed);
  const n = X.length;
  const d = X[0]?.length ?? 0;
  const posRate = Math.max(
    1e-4,
    Math.min(1 - 1e-4, y.reduce((s, v) => s + v, 0) / Math.max(1, n))
  );
  const initLogit = Math.log(posRate / (1 - posRate));
  const rawPred = new Float64Array(n).fill(initLogit);
  const residuals = new Array<number>(n);
  const hessians = new Array<number>(n);
  const importances = new Float64Array(d);
  const trees: TreeNode[] = [];
  const maxFeatures = Math.max(4, Math.round(d * 0.45));
  const minSamplesLeaf = Math.max(8, Math.round(n * 0.02));
  const subSize = Math.max(20, Math.round(n * 0.8));

  for (let m = 0; m < params.nEstimators; m++) {
    for (let i = 0; i < n; i++) {
      const p = sigmoid(rawPred[i]);
      residuals[i] = y[i] - p;
      hessians[i] = Math.max(0.05, p * (1 - p));
    }

    // Stochastic subsample without replacement for better generalization
    const pool = new Array<number>(n);
    for (let i = 0; i < n; i++) pool[i] = i;
    for (let i = 0; i < subSize; i++) {
      const j = i + Math.floor(rng() * (n - i));
      const tmp = pool[i];
      pool[i] = pool[j];
      pool[j] = tmp;
    }
    const subIdx = pool.slice(0, subSize);

    const tree = buildRegressionTree(
      X,
      residuals,
      hessians,
      subIdx,
      0,
      params.maxDepth,
      minSamplesLeaf,
      maxFeatures,
      rng,
      importances
    );
    trees.push(tree);

    for (let i = 0; i < n; i++) {
      rawPred[i] += params.learningRate * evalTree(tree, X[i]);
    }
  }

  const predictOne = (x: number[]): number => {
    let score = initLogit;
    for (let m = 0; m < trees.length; m++) {
      score += params.learningRate * evalTree(trees[m], x);
    }
    return sigmoid(score);
  };

  return {
    key: 'gradient_boosting',
    predictOne,
    predictProba: (rows) => rows.map(predictOne),
    getFeatureImportances: (count) => {
      const out = new Array<number>(count).fill(0);
      const total = importances.reduce((s, v) => s + v, 0) || 1;
      for (let j = 0; j < Math.min(d, count); j++) out[j] = importances[j] / total;
      return out;
    },
  };
}

/* -------------------------------------------------------------------------- */
/* 4. Gaussian Naive Bayes (Probabilistic baseline with variance smoothing)   */
/* -------------------------------------------------------------------------- */

export interface GaussianNbParams {
  varSmoothing: number;
}

export function trainGaussianNaiveBayes(
  X: number[][],
  y: number[],
  params: GaussianNbParams
): ClassifierModel {
  const n = X.length;
  const d = X[0]?.length ?? 0;

  const mean0 = new Float64Array(d);
  const mean1 = new Float64Array(d);
  const var0 = new Float64Array(d);
  const var1 = new Float64Array(d);

  let n0 = 0;
  let n1 = 0;
  for (let i = 0; i < n; i++) {
    if (y[i] === 1) {
      n1++;
      for (let j = 0; j < d; j++) mean1[j] += X[i][j];
    } else {
      n0++;
      for (let j = 0; j < d; j++) mean0[j] += X[i][j];
    }
  }
  for (let j = 0; j < d; j++) {
    mean0[j] /= Math.max(1, n0);
    mean1[j] /= Math.max(1, n1);
  }

  for (let i = 0; i < n; i++) {
    const targetVar = y[i] === 1 ? var1 : var0;
    const targetMean = y[i] === 1 ? mean1 : mean0;
    for (let j = 0; j < d; j++) {
      const diff = X[i][j] - targetMean[j];
      targetVar[j] += diff * diff;
    }
  }
  for (let j = 0; j < d; j++) {
    var0[j] = var0[j] / Math.max(1, n0) + params.varSmoothing;
    var1[j] = var1[j] / Math.max(1, n1) + params.varSmoothing;
  }

  const logPrior0 = Math.log(Math.max(1e-6, n0 / Math.max(1, n)));
  const logPrior1 = Math.log(Math.max(1e-6, n1 / Math.max(1, n)));

  // Use damped log-likelihood ratio for realistic probability calibration
  const predictOne = (x: number[]): number => {
    let ll0 = logPrior0;
    let ll1 = logPrior1;
    for (let j = 0; j < d; j++) {
      const d0 = x[j] - mean0[j];
      const d1 = x[j] - mean1[j];
      ll0 -= 0.5 * (Math.log(var0[j]) + (d0 * d0) / var0[j]);
      ll1 -= 0.5 * (Math.log(var1[j]) + (d1 * d1) / var1[j]);
    }
    const diff = ll1 - ll0;
    return sigmoid(diff);
  };

  return {
    key: 'gaussian_nb',
    predictOne,
    predictProba: (rows) => rows.map(predictOne),
    getFeatureImportances: (count) => {
      const out = new Array<number>(count).fill(0);
      for (let j = 0; j < Math.min(d, count); j++) {
        // Fisher discriminant ratio
        out[j] = Math.abs(mean1[j] - mean0[j]) / Math.sqrt(0.5 * (var0[j] + var1[j]) + 1e-6);
      }
      return out;
    },
  };
}
