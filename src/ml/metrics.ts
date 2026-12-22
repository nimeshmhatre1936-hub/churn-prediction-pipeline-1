import type {
  BusinessAssumptions,
  CalibrationBin,
  ConfusionMatrix,
  CurvePoint,
} from './types.ts';

function round(v: number, digits = 4): number {
  const f = 10 ** digits;
  return Math.round(v * f) / f;
}

export function computeLogLoss(yTrue: number[], yProb: number[]): number {
  const eps = 1e-7;
  let total = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const p = Math.max(eps, Math.min(1 - eps, yProb[i]));
    total -= yTrue[i] * Math.log(p) + (1 - yTrue[i]) * Math.log(1 - p);
  }
  return round(total / Math.max(1, yTrue.length), 4);
}

export function computeBrierScore(yTrue: number[], yProb: number[]): number {
  let total = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const diff = yProb[i] - yTrue[i];
    total += diff * diff;
  }
  return round(total / Math.max(1, yTrue.length), 4);
}

export function computeRocCurveAndAuc(
  yTrue: number[],
  yProb: number[],
  maxPoints = 65
): { curve: CurvePoint[]; auc: number } {
  const pairs = yTrue.map((label, i) => ({ label, prob: yProb[i] }));
  pairs.sort((a, b) => b.prob - a.prob);

  const P = pairs.reduce((s, p) => s + (p.label === 1 ? 1 : 0), 0);
  const N = pairs.length - P;
  if (P === 0 || N === 0) {
    return {
      curve: [
        { x: 0, y: 0, threshold: 1 },
        { x: 1, y: 1, threshold: 0 },
      ],
      auc: 0.5,
    };
  }

  let tp = 0;
  let fp = 0;
  let prevTp = 0;
  let prevFp = 0;
  let auc = 0;
  const fullCurve: CurvePoint[] = [{ x: 0, y: 0, threshold: 1 }];

  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i].label === 1) tp++;
    else fp++;
    const isLastOrChange = i === pairs.length - 1 || pairs[i + 1].prob !== pairs[i].prob;
    if (isLastOrChange) {
      const fpr = fp / N;
      const tpr = tp / P;
      auc += ((fp - prevFp) / N) * ((tp + prevTp) / (2 * P));
      fullCurve.push({ x: round(fpr, 4), y: round(tpr, 4), threshold: round(pairs[i].prob, 3) });
      prevTp = tp;
      prevFp = fp;
    }
  }

  // Downsample curve cleanly while keeping endpoints
  const curve = downsampleCurve(fullCurve, maxPoints);
  return { curve, auc: round(Math.max(0, Math.min(1, auc)), 4) };
}

export function computePrCurveAndAuc(
  yTrue: number[],
  yProb: number[],
  maxPoints = 65
): { curve: CurvePoint[]; auc: number } {
  const pairs = yTrue.map((label, i) => ({ label, prob: yProb[i] }));
  pairs.sort((a, b) => b.prob - a.prob);

  const P = pairs.reduce((s, p) => s + (p.label === 1 ? 1 : 0), 0);
  if (P === 0) {
    return {
      curve: [
        { x: 0, y: 1, threshold: 1 },
        { x: 1, y: 0, threshold: 0 },
      ],
      auc: 0,
    };
  }

  let tp = 0;
  let fp = 0;
  let prevRecall = 0;
  let ap = 0;
  const fullCurve: CurvePoint[] = [{ x: 0, y: 1, threshold: 1 }];

  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i].label === 1) tp++;
    else fp++;
    const recall = tp / P;
    const precision = tp / (tp + fp);
    const isLastOrChange = i === pairs.length - 1 || pairs[i + 1].prob !== pairs[i].prob;
    if (isLastOrChange) {
      ap += (recall - prevRecall) * precision;
      prevRecall = recall;
      fullCurve.push({
        x: round(recall, 4),
        y: round(precision, 4),
        threshold: round(pairs[i].prob, 3),
      });
    }
  }

  const curve = downsampleCurve(fullCurve, maxPoints);
  return { curve, auc: round(Math.max(0, Math.min(1, ap)), 4) };
}

function downsampleCurve(points: CurvePoint[], maxPoints: number): CurvePoint[] {
  if (points.length <= maxPoints) return points;
  const out: CurvePoint[] = [points[0]];
  const step = (points.length - 1) / (maxPoints - 1);
  for (let i = 1; i < maxPoints - 1; i++) {
    out.push(points[Math.round(i * step)]);
  }
  out.push(points[points.length - 1]);
  return out;
}

export function computeCalibrationCurve(
  yTrue: number[],
  yProb: number[],
  bins = 8
): CalibrationBin[] {
  const result: CalibrationBin[] = [];
  for (let b = 0; b < bins; b++) {
    const lo = b / bins;
    const hi = (b + 1) / bins;
    let count = 0;
    let sumP = 0;
    let sumY = 0;
    for (let i = 0; i < yTrue.length; i++) {
      const p = yProb[i];
      if (p >= lo && (b === bins - 1 ? p <= hi : p < hi)) {
        count++;
        sumP += p;
        sumY += yTrue[i];
      }
    }
    if (count > 0) {
      result.push({
        binCenter: round((lo + hi) / 2, 2),
        meanPredicted: round(sumP / count, 3),
        observedRate: round(sumY / count, 3),
        count,
      });
    }
  }
  return result;
}

export function computeConfusionAtThreshold(
  yTrue: number[],
  yProb: number[],
  threshold: number,
  business: BusinessAssumptions
): ConfusionMatrix {
  let tp = 0;
  let fp = 0;
  let tn = 0;
  let fn = 0;
  for (let i = 0; i < yTrue.length; i++) {
    const pred = yProb[i] >= threshold ? 1 : 0;
    const actual = yTrue[i];
    if (pred === 1 && actual === 1) tp++;
    else if (pred === 1 && actual === 0) fp++;
    else if (pred === 0 && actual === 0) tn++;
    else fn++;
  }

  const total = Math.max(1, tp + fp + tn + fn);
  const accuracy = (tp + tn) / total;
  const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
  const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
  const f1 = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
  const specificity = tn + fp > 0 ? tn / (tn + fp) : 0;
  const fpr = 1 - specificity;

  // Business impact on the evaluated cohort:
  // Baseline ("do nothing"): every actual churner loses full annual LTV.
  // With model: every flagged customer (TP + FP) receives retention offer cost;
  // TP * saveRate are saved and recover annual LTV.
  const actualChurners = tp + fn;
  const baselineProfit = -actualChurners * business.annualCustomerLtv;
  const customersTargeted = tp + fp;
  const customersSaved = tp * business.saveRate;
  const netProfit =
    -actualChurners * business.annualCustomerLtv +
    customersSaved * business.annualCustomerLtv -
    customersTargeted * business.retentionOfferCost;
  const profitLift = netProfit - baselineProfit;

  return {
    tp,
    fp,
    tn,
    fn,
    threshold: round(threshold, 2),
    accuracy: round(accuracy, 4),
    precision: round(precision, 4),
    recall: round(recall, 4),
    f1: round(f1, 4),
    specificity: round(specificity, 4),
    fpr: round(fpr, 4),
    netProfit: Math.round(netProfit),
    baselineProfit: Math.round(baselineProfit),
    profitLift: Math.round(profitLift),
    customersTargeted,
    customersSaved: Math.round(customersSaved * 10) / 10,
  };
}

export function computeThresholdSweep(
  yTrue: number[],
  yProb: number[],
  business: BusinessAssumptions
): { sweep: ConfusionMatrix[]; optimal: ConfusionMatrix } {
  const sweep: ConfusionMatrix[] = [];
  for (let t = 10; t <= 90; t += 5) {
    sweep.push(computeConfusionAtThreshold(yTrue, yProb, t / 100, business));
  }
  let optimal = sweep[0];
  for (const m of sweep) {
    if (m.profitLift > optimal.profitLift) {
      optimal = m;
    } else if (m.profitLift === optimal.profitLift && m.f1 > optimal.f1) {
      optimal = m;
    }
  }
  return { sweep, optimal };
}
