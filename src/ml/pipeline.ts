import { createRng, generateTelcoChurnDataset } from './dataset.ts';
import {
  computeBrierScore,
  computeCalibrationCurve,
  computeConfusionAtThreshold,
  computeLogLoss,
  computePrCurveAndAuc,
  computeRocCurveAndAuc,
  computeThresholdSweep,
} from './metrics.ts';
import {
  trainGaussianNaiveBayes,
  trainGradientBoosting,
  trainLogisticRegression,
  trainRandomForest,
} from './models.ts';
import type { ClassifierModel } from './models.ts';
import {
  cleanRecord,
  computeEngineeredFeatureStats,
  fitPreprocessor,
  formatFeatureLabel,
  transformCleanedRecord,
  transformDataset,
} from './preprocess.ts';
import type {
  CleanedCustomerRecord,
  FeatureImportanceItem,
  HyperparamTrial,
  ModelKey,
  PipelineConfig,
  PipelineSummary,
  PredictRequestInput,
  PredictResponse,
  PreprocessorState,
  RawCustomerRecord,
  RiskDriver,
  TrainedModelReport,
} from './types.ts';

export const DEFAULT_PIPELINE_CONFIG: PipelineConfig = {
  testSize: 0.25,
  cvFolds: 4,
  seed: 202604,
  selectionMetric: 'net_profit',
  business: {
    retentionOfferCost: 45,
    saveRate: 0.38,
    annualCustomerLtv: 780,
  },
};

function stratifiedTrainTestSplit<T>(
  rows: T[],
  getLabel: (row: T) => number,
  testSize: number,
  seed: number
): { train: T[]; test: T[] } {
  const rng = createRng(seed);
  const pos: T[] = [];
  const neg: T[] = [];
  for (const r of rows) {
    if (getLabel(r) === 1) pos.push(r);
    else neg.push(r);
  }
  const shuffle = (arr: T[]) => {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
  };
  shuffle(pos);
  shuffle(neg);

  const posTest = Math.max(1, Math.round(pos.length * testSize));
  const negTest = Math.max(1, Math.round(neg.length * testSize));
  const test = [...pos.slice(0, posTest), ...neg.slice(0, negTest)];
  const train = [...pos.slice(posTest), ...neg.slice(negTest)];
  shuffle(train);
  shuffle(test);
  return { train, test };
}

function buildStratifiedFolds(
  y: number[],
  k: number,
  seed: number
): Array<{ trainIdx: number[]; valIdx: number[] }> {
  const rng = createRng(seed);
  const pos: number[] = [];
  const neg: number[] = [];
  y.forEach((lbl, idx) => (lbl === 1 ? pos.push(idx) : neg.push(idx)));
  const shuffle = (arr: number[]) => {
    for (let i = arr.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      const tmp = arr[i];
      arr[i] = arr[j];
      arr[j] = tmp;
    }
  };
  shuffle(pos);
  shuffle(neg);

  const buckets: number[][] = Array.from({ length: k }, () => []);
  pos.forEach((idx, i) => buckets[i % k].push(idx));
  neg.forEach((idx, i) => buckets[i % k].push(idx));

  const folds: Array<{ trainIdx: number[]; valIdx: number[] }> = [];
  for (let f = 0; f < k; f++) {
    const valIdx = buckets[f];
    const trainIdx: number[] = [];
    for (let o = 0; o < k; o++) {
      if (o !== f) trainIdx.push(...buckets[o]);
    }
    folds.push({ trainIdx, valIdx });
  }
  return folds;
}

function mean(vals: number[]): number {
  return vals.reduce((s, v) => s + v, 0) / Math.max(1, vals.length);
}

function std(vals: number[]): number {
  const m = mean(vals);
  const v = vals.reduce((s, x) => s + (x - m) ** 2, 0) / Math.max(1, vals.length);
  return Math.sqrt(v);
}

function buildTopImportances(
  model: ClassifierModel,
  featureNames: string[],
  engineeredSet: Set<string>,
  topN = 14
): FeatureImportanceItem[] {
  const raw = model.getFeatureImportances(featureNames.length);
  const maxVal = Math.max(1e-9, ...raw);
  const items: FeatureImportanceItem[] = featureNames.map((name, idx) => ({
    feature: name,
    label: formatFeatureLabel(name),
    importance: Number(raw[idx].toFixed(4)),
    normalized: Number(((raw[idx] / maxVal) * 100).toFixed(1)),
    isEngineered: engineeredSet.has(name),
  }));
  items.sort((a, b) => b.importance - a.importance);
  return items.slice(0, topN);
}

const ENGINEERED_FEATURE_NAMES = new Set<string>([
  'avg_monthly_spend',
  'spend_velocity_ratio',
  'service_engagement_count',
  'high_value_at_risk',
  'tenure_group=0-12m',
  'tenure_group=13-24m',
  'tenure_group=25-48m',
  'tenure_group=49m+',
]);

export class ChurnPipelineEngine {
  rawDataset: RawCustomerRecord[] = [];
  cleanedDataset: CleanedCustomerRecord[] = [];
  sourceName = 'Telco Subscription Churn (1,200 rows)';
  preprocessor!: PreprocessorState;
  models = new Map<ModelKey, ClassifierModel>();
  summary!: PipelineSummary;

  constructor(initialRows?: RawCustomerRecord[], sourceName?: string) {
    const rows = initialRows ?? generateTelcoChurnDataset(1200, DEFAULT_PIPELINE_CONFIG.seed);
    this.train(rows, DEFAULT_PIPELINE_CONFIG, sourceName ?? this.sourceName);
  }

  train(
    rawRows: RawCustomerRecord[],
    config: PipelineConfig,
    sourceName?: string
  ): PipelineSummary {
    const t0 = Date.now();
    this.rawDataset = rawRows;
    if (sourceName) this.sourceName = sourceName;

    // Duplicate ID check
    const seenIds = new Set<string>();
    let duplicateIds = 0;
    const dedupedRows: RawCustomerRecord[] = [];
    for (const r of rawRows) {
      if (seenIds.has(r.customerID)) {
        duplicateIds++;
      } else {
        seenIds.add(r.customerID);
        dedupedRows.push(r);
      }
    }

    const totalMissingCells = dedupedRows.reduce((sum, r) => {
      let miss = 0;
      if (r.tenure === null) miss++;
      if (r.MonthlyCharges === null) miss++;
      if (r.TotalCharges === null) miss++;
      if (r.TechSupport === null) miss++;
      return sum + miss;
    }, 0);
    const rowsWithMissing = dedupedRows.filter(
      (r) =>
        r.tenure === null ||
        r.MonthlyCharges === null ||
        r.TotalCharges === null ||
        r.TechSupport === null
    ).length;

    // Stratified train/test split (before fitting preprocessor -> zero leakage!)
    const { train: trainRaw, test: testRaw } = stratifiedTrainTestSplit(
      dedupedRows,
      (r) => (r.Churn === 'Yes' ? 1 : 0),
      config.testSize,
      config.seed
    );

    const preprocessor = fitPreprocessor(trainRaw, dedupedRows);
    this.preprocessor = preprocessor;

    const trainData = transformDataset(trainRaw, preprocessor);
    const testData = transformDataset(testRaw, preprocessor);
    const fullData = transformDataset(dedupedRows, preprocessor);
    this.cleanedDataset = fullData.cleaned;

    const folds = buildStratifiedFolds(trainData.y, config.cvFolds, config.seed + 7);

    const evaluateGrid = <P extends Record<string, string | number>>(
      grid: P[],
      fitFn: (Xtr: number[][], ytr: number[], p: P) => ClassifierModel,
      labelFn: (p: P) => string
    ): { bestParams: P; bestLabel: string; trials: HyperparamTrial[] } => {
      const trials: HyperparamTrial[] = [];
      let bestIdx = 0;
      let bestScore = -1;

      for (let g = 0; g < grid.length; g++) {
        const params = grid[g];
        const foldAucs: number[] = [];
        const foldPrAucs: number[] = [];
        const foldF1s: number[] = [];

        for (const fold of folds) {
          const Xtr = fold.trainIdx.map((i) => trainData.X[i]);
          const ytr = fold.trainIdx.map((i) => trainData.y[i]);
          const Xva = fold.valIdx.map((i) => trainData.X[i]);
          const yva = fold.valIdx.map((i) => trainData.y[i]);
          const m = fitFn(Xtr, ytr, params);
          const probs = m.predictProba(Xva);
          const roc = computeRocCurveAndAuc(yva, probs, 32);
          const pr = computePrCurveAndAuc(yva, probs, 32);
          const cm = computeConfusionAtThreshold(yva, probs, 0.5, config.business);
          foldAucs.push(roc.auc);
          foldPrAucs.push(pr.auc);
          foldF1s.push(cm.f1);
        }

        const cvMeanAuc = Number(mean(foldAucs).toFixed(4));
        const cvStdAuc = Number(std(foldAucs).toFixed(4));
        const cvMeanPrAuc = Number(mean(foldPrAucs).toFixed(4));
        const cvMeanF1 = Number(mean(foldF1s).toFixed(4));

        if (cvMeanAuc > bestScore) {
          bestScore = cvMeanAuc;
          bestIdx = g;
        }

        trials.push({
          params,
          paramLabel: labelFn(params),
          cvMeanAuc,
          cvStdAuc,
          cvMeanPrAuc,
          cvMeanF1,
          foldScores: foldAucs.map((v) => Number(v.toFixed(4))),
          isBest: false,
        });
      }

      trials[bestIdx].isBest = true;
      return {
        bestParams: grid[bestIdx],
        bestLabel: trials[bestIdx].paramLabel,
        trials,
      };
    };

    const specs: Array<{
      key: ModelKey;
      name: string;
      family: string;
      description: string;
      run: () => {
        model: ClassifierModel;
        bestParams: Record<string, string | number>;
        bestLabel: string;
        trials: HyperparamTrial[];
        trainingMs: number;
      };
    }> = [
      {
        key: 'logistic_regression',
        name: 'Logistic Regression',
        family: 'Linear (L2)',
        description:
          'Interpretable L2-regularized linear classifier trained with Adam optimization and optional balanced class weighting.',
        run: () => {
          const mt0 = Date.now();
          const grid = [
            { C: 0.25, classWeight: 'none' as const },
            { C: 1.0, classWeight: 'none' as const },
            { C: 4.0, classWeight: 'none' as const },
            { C: 1.0, classWeight: 'balanced' as const },
          ];
          const tuned = evaluateGrid(
            grid,
            (Xtr, ytr, p) => trainLogisticRegression(Xtr, ytr, p),
            (p) => `C=${p.C}, weight=${p.classWeight}`
          );
          const model = trainLogisticRegression(
            trainData.X,
            trainData.y,
            tuned.bestParams
          );
          return {
            model,
            bestParams: tuned.bestParams,
            bestLabel: tuned.bestLabel,
            trials: tuned.trials,
            trainingMs: Date.now() - mt0,
          };
        },
      },
      {
        key: 'random_forest',
        name: 'Random Forest',
        family: 'Bagged Trees',
        description:
          'Ensemble of bootstrapped Gini-impurity decision trees with random feature subsampling to capture non-linear churn interactions.',
        run: () => {
          const mt0 = Date.now();
          const grid = [
            { nEstimators: 16, maxDepth: 4 },
            { nEstimators: 16, maxDepth: 6 },
            { nEstimators: 28, maxDepth: 5 },
          ];
          const tuned = evaluateGrid(
            grid,
            (Xtr, ytr, p) => trainRandomForest(Xtr, ytr, p, config.seed),
            (p) => `trees=${p.nEstimators}, depth=${p.maxDepth}`
          );
          const model = trainRandomForest(
            trainData.X,
            trainData.y,
            tuned.bestParams,
            config.seed
          );
          return {
            model,
            bestParams: tuned.bestParams,
            bestLabel: tuned.bestLabel,
            trials: tuned.trials,
            trainingMs: Date.now() - mt0,
          };
        },
      },
      {
        key: 'gradient_boosting',
        name: 'Gradient Boosting',
        family: 'Boosted Trees',
        description:
          'Sequential log-loss gradient boosted trees using Newton-Raphson leaf weights and stochastic row subsampling.',
        run: () => {
          const mt0 = Date.now();
          const grid = [
            { nEstimators: 20, learningRate: 0.12, maxDepth: 2 },
            { nEstimators: 28, learningRate: 0.15, maxDepth: 2 },
            { nEstimators: 24, learningRate: 0.1, maxDepth: 3 },
          ];
          const tuned = evaluateGrid(
            grid,
            (Xtr, ytr, p) => trainGradientBoosting(Xtr, ytr, p, config.seed + 13),
            (p) => `trees=${p.nEstimators}, lr=${p.learningRate}, depth=${p.maxDepth}`
          );
          const model = trainGradientBoosting(
            trainData.X,
            trainData.y,
            tuned.bestParams,
            config.seed + 13
          );
          return {
            model,
            bestParams: tuned.bestParams,
            bestLabel: tuned.bestLabel,
            trials: tuned.trials,
            trainingMs: Date.now() - mt0,
          };
        },
      },
      {
        key: 'gaussian_nb',
        name: 'Gaussian Naive Bayes',
        family: 'Probabilistic',
        description:
          'Fast generative baseline modeling class-conditional Gaussian feature distributions with variance smoothing.',
        run: () => {
          const mt0 = Date.now();
          const grid = [
            { varSmoothing: 0.05 },
            { varSmoothing: 0.2 },
            { varSmoothing: 0.5 },
          ];
          const tuned = evaluateGrid(
            grid,
            (Xtr, ytr, p) => trainGaussianNaiveBayes(Xtr, ytr, p),
            (p) => `var_smoothing=${p.varSmoothing}`
          );
          const model = trainGaussianNaiveBayes(
            trainData.X,
            trainData.y,
            tuned.bestParams
          );
          return {
            model,
            bestParams: tuned.bestParams,
            bestLabel: tuned.bestLabel,
            trials: tuned.trials,
            trainingMs: Date.now() - mt0,
          };
        },
      },
    ];

    this.models.clear();
    const reports: TrainedModelReport[] = [];

    for (const spec of specs) {
      const { model, bestParams, bestLabel, trials, trainingMs } = spec.run();
      this.models.set(spec.key, model);

      const testProbabilities = model.predictProba(testData.X);
      const roc = computeRocCurveAndAuc(testData.y, testProbabilities);
      const pr = computePrCurveAndAuc(testData.y, testProbabilities);
      const calibration = computeCalibrationCurve(testData.y, testProbabilities);
      const logLoss = computeLogLoss(testData.y, testProbabilities);
      const brierScore = computeBrierScore(testData.y, testProbabilities);
      const defaultMetrics = computeConfusionAtThreshold(
        testData.y,
        testProbabilities,
        0.5,
        config.business
      );
      const { sweep, optimal } = computeThresholdSweep(
        testData.y,
        testProbabilities,
        config.business
      );
      const bestTrial = trials.find((t) => t.isBest) ?? trials[0];

      reports.push({
        key: spec.key,
        name: spec.name,
        family: spec.family,
        description: spec.description,
        bestParams,
        bestParamsLabel: bestLabel,
        cvFolds: config.cvFolds,
        cvMeanAuc: bestTrial.cvMeanAuc,
        cvStdAuc: bestTrial.cvStdAuc,
        testAucRoc: roc.auc,
        testPrAuc: pr.auc,
        logLoss,
        brierScore,
        optimalThreshold: optimal.threshold,
        defaultMetrics,
        optimalMetrics: optimal,
        thresholdSweep: sweep,
        rocCurve: roc.curve,
        prCurve: pr.curve,
        calibration,
        featureImportance: buildTopImportances(
          model,
          preprocessor.featureNames,
          ENGINEERED_FEATURE_NAMES
        ),
        tuningTrials: trials,
        trainingMs,
        testProbabilities: testProbabilities.map((p) => Number(p.toFixed(4))),
        testLabels: testData.y,
        isSelected: false,
      });
    }

    // Select champion model based on configured business/ML objective
    let winner = reports[0];
    for (const r of reports) {
      if (config.selectionMetric === 'net_profit') {
        if (
          r.optimalMetrics.profitLift > winner.optimalMetrics.profitLift ||
          (r.optimalMetrics.profitLift === winner.optimalMetrics.profitLift &&
            r.testAucRoc > winner.testAucRoc)
        ) {
          winner = r;
        }
      } else if (config.selectionMetric === 'pr_auc') {
        if (r.testPrAuc > winner.testPrAuc) winner = r;
      } else {
        if (r.testAucRoc > winner.testAucRoc) winner = r;
      }
    }
    winner.isSelected = true;

    const metricExplain =
      config.selectionMetric === 'net_profit'
        ? `highest expected retention profit lift ($${winner.optimalMetrics.profitLift.toLocaleString()} on holdout split at threshold ${winner.optimalThreshold.toFixed(2)}) with ${winner.testAucRoc.toFixed(3)} AUC-ROC and ${winner.testPrAuc.toFixed(3)} PR-AUC`
        : config.selectionMetric === 'pr_auc'
          ? `highest holdout Precision-Recall AUC (${winner.testPrAuc.toFixed(3)}) across imbalanced churn labels`
          : `highest holdout AUC-ROC (${winner.testAucRoc.toFixed(3)}) and strong calibration (Brier ${winner.brierScore.toFixed(3)})`;

    const churnCount = fullData.cleaned.reduce((s, r) => s + r.Churn, 0);
    const totalRows = fullData.cleaned.length;

    const summary: PipelineSummary = {
      runId: `run-${Date.now().toString(36)}`,
      trainedAt: new Date().toISOString(),
      durationMs: Date.now() - t0,
      config,
      selectedModelKey: winner.key,
      selectedModelName: winner.name,
      selectionReason: `${winner.name} selected via ${config.selectionMetric.replace('_', ' ')} criterion: ${metricExplain}.`,
      dataset: {
        sourceName: this.sourceName,
        totalRows,
        trainRows: trainRaw.length,
        testRows: testRaw.length,
        churnCount,
        retainedCount: totalRows - churnCount,
        churnRate: Number(((churnCount / Math.max(1, totalRows)) * 100).toFixed(1)),
        rawFeatureCount: 19,
        engineeredFeatureCount: 5,
        encodedFeatureCount: preprocessor.featureNames.length,
        totalMissingCells,
        rowsWithMissing,
        duplicateIds,
        imputationStats: preprocessor.imputationStats,
        scalerStats: preprocessor.scalerStats,
        engineeredStats: computeEngineeredFeatureStats(fullData.cleaned),
      },
      models: reports,
      featureNames: preprocessor.featureNames,
      oneHotCategories: preprocessor.categoricalValues,
    };

    this.summary = summary;
    return summary;
  }

  predictCustomer(
    input: PredictRequestInput,
    requestedModelKey?: ModelKey
  ): PredictResponse {
    const t0 = performance.now();
    const modelKey =
      requestedModelKey && this.models.has(requestedModelKey)
        ? requestedModelKey
        : this.summary.selectedModelKey;
    const model = this.models.get(modelKey)!;
    const modelReport = this.summary.models.find((m) => m.key === modelKey)!;

    const rawRecord: RawCustomerRecord = {
      customerID: input.customerID?.trim() || `API-${Math.floor(1000 + Math.random() * 9000)}`,
      gender: input.gender ?? 'Female',
      SeniorCitizen: input.SeniorCitizen === 1 ? 1 : 0,
      Partner: input.Partner ?? 'No',
      Dependents: input.Dependents ?? 'No',
      tenure: Number.isFinite(input.tenure) ? input.tenure : 1,
      PhoneService: input.PhoneService ?? 'Yes',
      MultipleLines:
        input.MultipleLines ?? (input.PhoneService === 'No' ? 'No phone service' : 'No'),
      InternetService: input.InternetService,
      OnlineSecurity:
        input.OnlineSecurity ??
        (input.InternetService === 'No' ? 'No internet service' : 'No'),
      OnlineBackup:
        input.OnlineBackup ??
        (input.InternetService === 'No' ? 'No internet service' : 'No'),
      DeviceProtection:
        input.DeviceProtection ??
        (input.InternetService === 'No' ? 'No internet service' : 'No'),
      TechSupport:
        input.TechSupport ??
        (input.InternetService === 'No' ? 'No internet service' : 'No'),
      StreamingTV:
        input.StreamingTV ??
        (input.InternetService === 'No' ? 'No internet service' : 'No'),
      StreamingMovies:
        input.StreamingMovies ??
        (input.InternetService === 'No' ? 'No internet service' : 'No'),
      Contract: input.Contract,
      PaperlessBilling: input.PaperlessBilling ?? 'Yes',
      PaymentMethod: input.PaymentMethod,
      MonthlyCharges: Number.isFinite(input.MonthlyCharges) ? input.MonthlyCharges : 65,
      TotalCharges:
        input.TotalCharges === undefined || input.TotalCharges === null
          ? null
          : Number(input.TotalCharges),
    };

    const cleaned = cleanRecord(
      rawRecord,
      this.preprocessor.numericMedians,
      this.preprocessor.categoricalModes,
      this.preprocessor.medianMonthlyCharges
    );
    const vec = transformCleanedRecord(cleaned, this.preprocessor);
    const prob = Number(Math.max(0.001, Math.min(0.999, model.predictOne(vec))).toFixed(4));

    const threshold =
      typeof input.threshold === 'number' && input.threshold >= 0.05 && input.threshold <= 0.95
        ? Number(input.threshold.toFixed(2))
        : modelReport.optimalThreshold;

    const prediction: 0 | 1 = prob >= threshold ? 1 : 0;

    let risk_tier: PredictResponse['risk_tier'] = 'Low';
    if (prob >= 0.72) risk_tier = 'Critical';
    else if (prob >= 0.5) risk_tier = 'High';
    else if (prob >= 0.28) risk_tier = 'Moderate';

    const recommended_action =
      risk_tier === 'Critical'
        ? 'Assign proactive retention call within 24h with 12-month contract discount & complimentary Tech Support.'
        : risk_tier === 'High'
          ? 'Trigger targeted 15% loyalty credit offer and nudge switch from Month-to-month to annual billing.'
          : risk_tier === 'Moderate'
            ? 'Send automated check-in highlighting bundled security add-ons and auto-pay billing incentive.'
            : 'Maintain standard lifecycle engagement; eligible for annual plan upsell campaign.';

    // Local counterfactual risk-driver attribution using the live trained model
    const top_risk_drivers = this.computeLocalDrivers(rawRecord, cleaned, prob, model);

    const expected_annual_ltv = Math.round(cleaned.MonthlyCharges * 12);
    const expected_value_if_retained = Math.round(
      expected_annual_ltv * this.summary.config.business.saveRate -
        this.summary.config.business.retentionOfferCost
    );

    const latency_ms = Number((performance.now() - t0).toFixed(2));

    return {
      customerID: cleaned.customerID,
      churn_probability: prob,
      prediction,
      prediction_label: prediction === 1 ? 'Churn' : 'Retain',
      risk_tier,
      threshold_used: threshold,
      model_name: modelReport.name,
      model_key: modelKey,
      recommended_action,
      expected_annual_ltv,
      expected_value_if_retained,
      engineered_features: {
        tenure_group: cleaned.tenure_group,
        avg_monthly_spend: cleaned.avg_monthly_spend,
        spend_velocity_ratio: cleaned.spend_velocity_ratio,
        service_engagement_count: cleaned.service_engagement_count,
        high_value_at_risk: cleaned.high_value_at_risk,
      },
      top_risk_drivers,
      latency_ms,
      scored_at: new Date().toISOString(),
    };
  }

  private computeLocalDrivers(
    raw: RawCustomerRecord,
    cleaned: CleanedCustomerRecord,
    baseProb: number,
    model: ClassifierModel
  ): RiskDriver[] {
    const scenarios: Array<{
      feature: string;
      displayValue: string;
      alt: Partial<RawCustomerRecord>;
    }> = [
      {
        feature: 'Contract',
        displayValue: cleaned.Contract,
        alt: { Contract: cleaned.Contract === 'Month-to-month' ? 'Two year' : 'Month-to-month' },
      },
      {
        feature: 'tenure',
        displayValue: `${cleaned.tenure} mo (${cleaned.tenure_group})`,
        alt: { tenure: cleaned.tenure < 24 ? 48 : 3 },
      },
      {
        feature: 'InternetService',
        displayValue: cleaned.InternetService,
        alt: { InternetService: cleaned.InternetService === 'Fiber optic' ? 'DSL' : 'Fiber optic' },
      },
      {
        feature: 'TechSupport',
        displayValue: cleaned.TechSupport,
        alt: { TechSupport: cleaned.TechSupport === 'Yes' ? 'No' : 'Yes' },
      },
      {
        feature: 'OnlineSecurity',
        displayValue: cleaned.OnlineSecurity,
        alt: { OnlineSecurity: cleaned.OnlineSecurity === 'Yes' ? 'No' : 'Yes' },
      },
      {
        feature: 'PaymentMethod',
        displayValue: cleaned.PaymentMethod,
        alt: {
          PaymentMethod:
            cleaned.PaymentMethod === 'Electronic check'
              ? 'Credit card (automatic)'
              : 'Electronic check',
        },
      },
      {
        feature: 'MonthlyCharges',
        displayValue: `$${cleaned.MonthlyCharges.toFixed(2)}/mo`,
        alt: { MonthlyCharges: cleaned.MonthlyCharges > 70 ? 45 : 95 },
      },
    ];

    const drivers: RiskDriver[] = [];
    for (const s of scenarios) {
      const altClean = cleanRecord(
        { ...raw, ...s.alt },
        this.preprocessor.numericMedians,
        this.preprocessor.categoricalModes,
        this.preprocessor.medianMonthlyCharges
      );
      const altProb = model.predictOne(transformCleanedRecord(altClean, this.preprocessor));
      const delta = Number(((baseProb - altProb) * 100).toFixed(1));
      if (Math.abs(delta) >= 0.4) {
        drivers.push({
          feature: s.feature,
          displayValue: s.displayValue,
          impact: Math.abs(delta),
          direction: delta > 0 ? 'increases_risk' : 'reduces_risk',
        });
      }
    }

    drivers.sort((a, b) => b.impact - a.impact);
    return drivers.slice(0, 5);
  }
}
