import 'dotenv/config';
import express from 'express';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import JSZip from 'jszip';
import {
  RAW_CSV_COLUMNS,
  generateTelcoChurnDataset,
  parseChurnCsv,
  recordsToCsv,
} from './src/ml/dataset.ts';
import { ChurnPipelineEngine, DEFAULT_PIPELINE_CONFIG } from './src/ml/pipeline.ts';
import { getPythonFastApiBundle } from './src/ml/pythonBundle.ts';
import type { ModelKey, PipelineConfig, PredictRequestInput } from './src/ml/types.ts';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const app = express();

app.use(express.json({ limit: '6mb' }));

// Initialize and train the real supervised ML pipeline once on boot
console.log('[ChurnLens] Training initial supervised churn pipeline...');
const engine = new ChurnPipelineEngine(
  generateTelcoChurnDataset(1200, DEFAULT_PIPELINE_CONFIG.seed),
  'Telco Subscription Churn (1,200 rows)'
);
console.log(
  `[ChurnLens] Ready in ${engine.summary.durationMs}ms | Champion: ${engine.summary.selectedModelName} (AUC=${engine.summary.models.find((m) => m.isSelected)?.testAucRoc})`
);

function buildOpenApiSpec(baseUrl: string) {
  return {
    openapi: '3.1.0',
    info: {
      title: 'ChurnLens — Customer Churn Prediction API',
      version: '1.0.0',
      description:
        'Supervised machine learning REST API exposing real-time churn probability scoring, batch scoring, pipeline retraining, and model evaluation metadata.',
    },
    servers: [{ url: baseUrl }],
    paths: {
      '/api/health': {
        get: {
          summary: 'Service health & active model metadata',
          responses: {
            '200': {
              description: 'API service healthy and model loaded.',
            },
          },
        },
      },
      '/api/pipeline/summary': {
        get: {
          summary: 'Full EDA, preprocessing, CV tuning, ROC/PR curves, and business impact summary',
          responses: { '200': { description: 'Complete pipeline evaluation report.' } },
        },
      },
      '/api/predict': {
        post: {
          summary: 'Score a single customer and return churn probability and binary prediction',
          requestBody: {
            required: true,
            content: {
              'application/json': {
                schema: {
                  type: 'object',
                  required: ['tenure', 'InternetService', 'Contract', 'PaymentMethod', 'MonthlyCharges'],
                  properties: {
                    customerID: { type: 'string', example: 'CUST-4821' },
                    gender: { type: 'string', enum: ['Male', 'Female'] },
                    SeniorCitizen: { type: 'integer', enum: [0, 1] },
                    Partner: { type: 'string', enum: ['Yes', 'No'] },
                    Dependents: { type: 'string', enum: ['Yes', 'No'] },
                    tenure: { type: 'number', minimum: 0, maximum: 120, example: 3 },
                    InternetService: { type: 'string', enum: ['Fiber optic', 'DSL', 'No'] },
                    OnlineSecurity: { type: 'string', enum: ['Yes', 'No', 'No internet service'] },
                    TechSupport: { type: 'string', enum: ['Yes', 'No', 'No internet service'] },
                    Contract: { type: 'string', enum: ['Month-to-month', 'One year', 'Two year'] },
                    PaperlessBilling: { type: 'string', enum: ['Yes', 'No'] },
                    PaymentMethod: {
                      type: 'string',
                      enum: [
                        'Electronic check',
                        'Mailed check',
                        'Bank transfer (automatic)',
                        'Credit card (automatic)',
                      ],
                    },
                    MonthlyCharges: { type: 'number', minimum: 10, maximum: 250, example: 94.5 },
                    TotalCharges: { type: 'number', nullable: true, example: 249.0 },
                    threshold: { type: 'number', minimum: 0.05, maximum: 0.95 },
                  },
                },
              },
            },
          },
          responses: {
            '200': {
              description: 'Churn probability, binary prediction, risk drivers, and recommended action.',
            },
            '400': { description: 'Validation error in customer payload.' },
          },
        },
      },
      '/api/predict/batch': {
        post: {
          summary: 'Score an array of customer records in a single call',
          requestBody: {
            required: true,
            content: {
              'application/json': {
                schema: {
                  type: 'object',
                  required: ['customers'],
                  properties: {
                    customers: { type: 'array', items: { type: 'object' } },
                  },
                },
              },
            },
          },
          responses: { '200': { description: 'Array of prediction responses.' } },
        },
      },
      '/api/pipeline/retrain': {
        post: {
          summary: 'Re-run preprocessing, stratified K-fold CV tuning, and model selection',
          requestBody: {
            required: false,
            content: {
              'application/json': {
                schema: {
                  type: 'object',
                  properties: {
                    testSize: { type: 'number', minimum: 0.15, maximum: 0.4 },
                    cvFolds: { type: 'integer', minimum: 3, maximum: 6 },
                    selectionMetric: { type: 'string', enum: ['net_profit', 'auc_roc', 'pr_auc'] },
                    retentionOfferCost: { type: 'number' },
                    saveRate: { type: 'number' },
                    annualCustomerLtv: { type: 'number' },
                  },
                },
              },
            },
          },
          responses: { '200': { description: 'Updated pipeline evaluation summary.' } },
        },
      },
      '/api/dataset/export': {
        get: {
          summary: 'Download raw or cleaned/engineered dataset as CSV',
          parameters: [
            { name: 'stage', in: 'query', schema: { type: 'string', enum: ['raw', 'processed'] } },
          ],
          responses: { '200': { description: 'CSV file download.' } },
        },
      },
    },
  };
}

const VALID_CONTRACTS = new Set(['Month-to-month', 'One year', 'Two year']);
const VALID_INTERNET = new Set(['Fiber optic', 'DSL', 'No']);
const VALID_PAYMENTS = new Set([
  'Electronic check',
  'Mailed check',
  'Bank transfer (automatic)',
  'Credit card (automatic)',
]);

function validatePredictPayload(body: unknown): {
  data?: PredictRequestInput;
  error?: string;
} {
  if (!body || typeof body !== 'object') {
    return { error: 'Request body must be a JSON object.' };
  }
  const b = body as Record<string, unknown>;
  const tenure = Number(b.tenure);
  const monthly = Number(b.MonthlyCharges);
  if (!Number.isFinite(tenure) || tenure < 0 || tenure > 120) {
    return { error: '`tenure` must be a number between 0 and 120.' };
  }
  if (!Number.isFinite(monthly) || monthly < 10 || monthly > 250) {
    return { error: '`MonthlyCharges` must be a number between 10 and 250.' };
  }
  if (!VALID_CONTRACTS.has(String(b.Contract))) {
    return { error: '`Contract` must be one of: Month-to-month, One year, Two year.' };
  }
  if (!VALID_INTERNET.has(String(b.InternetService))) {
    return { error: '`InternetService` must be one of: Fiber optic, DSL, No.' };
  }
  if (!VALID_PAYMENTS.has(String(b.PaymentMethod))) {
    return {
      error:
        '`PaymentMethod` must be one of: Electronic check, Mailed check, Bank transfer (automatic), Credit card (automatic).',
    };
  }
  const totalRaw = b.TotalCharges;
  let totalCharges: number | null = null;
  if (totalRaw !== undefined && totalRaw !== null && totalRaw !== '') {
    const parsed = Number(totalRaw);
    if (!Number.isFinite(parsed) || parsed < 0) {
      return { error: '`TotalCharges` must be a non-negative number or null.' };
    }
    totalCharges = parsed;
  }

  let threshold: number | undefined;
  if (b.threshold !== undefined && b.threshold !== null) {
    const t = Number(b.threshold);
    if (!Number.isFinite(t) || t < 0.05 || t > 0.95) {
      return { error: '`threshold` must be between 0.05 and 0.95.' };
    }
    threshold = t;
  }

  return {
    data: {
      customerID: typeof b.customerID === 'string' ? b.customerID : undefined,
      gender: b.gender === 'Male' ? 'Male' : 'Female',
      SeniorCitizen: Number(b.SeniorCitizen) === 1 ? 1 : 0,
      Partner: b.Partner === 'Yes' ? 'Yes' : 'No',
      Dependents: b.Dependents === 'Yes' ? 'Yes' : 'No',
      tenure,
      PhoneService: b.PhoneService === 'No' ? 'No' : 'Yes',
      MultipleLines:
        b.MultipleLines === 'Yes' || b.MultipleLines === 'No phone service'
          ? b.MultipleLines
          : 'No',
      InternetService: b.InternetService as PredictRequestInput['InternetService'],
      OnlineSecurity:
        b.OnlineSecurity === 'Yes' || b.OnlineSecurity === 'No internet service'
          ? b.OnlineSecurity
          : undefined,
      OnlineBackup:
        b.OnlineBackup === 'Yes' || b.OnlineBackup === 'No internet service'
          ? b.OnlineBackup
          : undefined,
      DeviceProtection:
        b.DeviceProtection === 'Yes' || b.DeviceProtection === 'No internet service'
          ? b.DeviceProtection
          : undefined,
      TechSupport:
        b.TechSupport === 'Yes' || b.TechSupport === 'No internet service'
          ? b.TechSupport
          : undefined,
      StreamingTV:
        b.StreamingTV === 'Yes' || b.StreamingTV === 'No internet service'
          ? b.StreamingTV
          : undefined,
      StreamingMovies:
        b.StreamingMovies === 'Yes' || b.StreamingMovies === 'No internet service'
          ? b.StreamingMovies
          : undefined,
      Contract: b.Contract as PredictRequestInput['Contract'],
      PaperlessBilling: b.PaperlessBilling === 'No' ? 'No' : 'Yes',
      PaymentMethod: b.PaymentMethod as PredictRequestInput['PaymentMethod'],
      MonthlyCharges: monthly,
      TotalCharges: totalCharges,
      threshold,
    },
  };
}

/* -------------------------------------------------------------------------- */
/* REST API Endpoints                                                         */
/* -------------------------------------------------------------------------- */

app.get('/api/health', (_req, res) => {
  const champ = engine.summary.models.find((m) => m.isSelected)!;
  res.json({
    status: 'ok',
    service: 'ChurnLens Prediction API',
    run_id: engine.summary.runId,
    selected_model: champ.name,
    selected_model_key: champ.key,
    test_auc_roc: champ.testAucRoc,
    test_pr_auc: champ.testPrAuc,
    optimal_threshold: champ.optimalThreshold,
    trained_at: engine.summary.trainedAt,
    uptime_seconds: Math.round(process.uptime()),
  });
});

app.get('/api/pipeline/summary', (_req, res) => {
  res.json(engine.summary);
});

app.post('/api/pipeline/retrain', (req, res) => {
  try {
    const body = (req.body ?? {}) as Record<string, unknown>;
    const cur = engine.summary.config;
    const testSizeRaw = body.testSize !== undefined ? Number(body.testSize) : cur.testSize;
    const cvFoldsRaw = body.cvFolds !== undefined ? Number(body.cvFolds) : cur.cvFolds;
    const offerCost =
      body.retentionOfferCost !== undefined
        ? Number(body.retentionOfferCost)
        : cur.business.retentionOfferCost;
    const saveRate =
      body.saveRate !== undefined ? Number(body.saveRate) : cur.business.saveRate;
    const ltv =
      body.annualCustomerLtv !== undefined
        ? Number(body.annualCustomerLtv)
        : cur.business.annualCustomerLtv;

    const selectionMetric =
      body.selectionMetric === 'auc_roc' ||
      body.selectionMetric === 'pr_auc' ||
      body.selectionMetric === 'net_profit'
        ? body.selectionMetric
        : cur.selectionMetric;

    const nextConfig: PipelineConfig = {
      testSize: Math.max(0.15, Math.min(0.4, Number.isFinite(testSizeRaw) ? testSizeRaw : 0.25)),
      cvFolds: Math.max(3, Math.min(6, Math.round(Number.isFinite(cvFoldsRaw) ? cvFoldsRaw : 4))),
      seed: Number.isFinite(Number(body.seed)) ? Number(body.seed) : cur.seed,
      selectionMetric,
      business: {
        retentionOfferCost: Math.max(5, Math.min(500, Number.isFinite(offerCost) ? offerCost : 45)),
        saveRate: Math.max(0.05, Math.min(0.95, Number.isFinite(saveRate) ? saveRate : 0.38)),
        annualCustomerLtv: Math.max(100, Math.min(5000, Number.isFinite(ltv) ? ltv : 780)),
      },
    };

    const summary = engine.train(engine.rawDataset, nextConfig);
    res.json(summary);
  } catch (err) {
    res.status(500).json({
      error: err instanceof Error ? err.message : 'Failed to retrain pipeline.',
    });
  }
});

app.post('/api/predict', (req, res) => {
  const { data, error } = validatePredictPayload(req.body);
  if (error || !data) {
    res.status(400).json({ error });
    return;
  }
  const modelKeyRaw = req.query.model;
  const validModels = new Set<ModelKey>([
    'logistic_regression',
    'random_forest',
    'gradient_boosting',
    'gaussian_nb',
  ]);
  const modelKey =
    typeof modelKeyRaw === 'string' && validModels.has(modelKeyRaw as ModelKey)
      ? (modelKeyRaw as ModelKey)
      : undefined;

  const result = engine.predictCustomer(data, modelKey);
  res.json(result);
});

app.post('/api/predict/batch', (req, res) => {
  const customers = req.body?.customers;
  if (!Array.isArray(customers) || customers.length === 0) {
    res.status(400).json({ error: '`customers` must be a non-empty JSON array.' });
    return;
  }
  if (customers.length > 250) {
    res.status(400).json({ error: 'Maximum batch size is 250 customers per request.' });
    return;
  }
  const predictions = [];
  for (let i = 0; i < customers.length; i++) {
    const { data, error } = validatePredictPayload(customers[i]);
    if (error || !data) {
      res.status(400).json({ error: `Row ${i + 1}: ${error}` });
      return;
    }
    predictions.push(engine.predictCustomer(data));
  }
  res.json({
    count: predictions.length,
    predicted_churners: predictions.filter((p) => p.prediction === 1).length,
    model_name: engine.summary.selectedModelName,
    predictions,
  });
});

app.get('/api/dataset/sample', (req, res) => {
  const stage = req.query.stage === 'raw' ? 'raw' : 'processed';
  const search = String(req.query.q ?? '').trim().toLowerCase();
  const churnFilter = String(req.query.churn ?? 'all');
  const onlyImputed = req.query.imputed === 'true';
  const limit = Math.max(1, Math.min(100, Number(req.query.limit) || 25));
  const offset = Math.max(0, Number(req.query.offset) || 0);

  if (stage === 'raw') {
    let rows = engine.rawDataset;
    if (search) {
      rows = rows.filter(
        (r) =>
          r.customerID.toLowerCase().includes(search) ||
          r.Contract.toLowerCase().includes(search) ||
          r.InternetService.toLowerCase().includes(search) ||
          r.PaymentMethod.toLowerCase().includes(search)
      );
    }
    if (churnFilter === 'yes') rows = rows.filter((r) => r.Churn === 'Yes');
    if (churnFilter === 'no') rows = rows.filter((r) => r.Churn === 'No');
    if (onlyImputed) {
      rows = rows.filter(
        (r) =>
          r.tenure === null ||
          r.MonthlyCharges === null ||
          r.TotalCharges === null ||
          r.TechSupport === null
      );
    }
    res.json({
      stage: 'raw',
      total: rows.length,
      offset,
      limit,
      rows: rows.slice(offset, offset + limit),
    });
    return;
  }

  let rows = engine.cleanedDataset;
  if (search) {
    rows = rows.filter(
      (r) =>
        r.customerID.toLowerCase().includes(search) ||
        r.Contract.toLowerCase().includes(search) ||
        r.InternetService.toLowerCase().includes(search) ||
        r.PaymentMethod.toLowerCase().includes(search) ||
        r.tenure_group.toLowerCase().includes(search)
    );
  }
  if (churnFilter === 'yes') rows = rows.filter((r) => r.Churn === 1);
  if (churnFilter === 'no') rows = rows.filter((r) => r.Churn === 0);
  if (onlyImputed) rows = rows.filter((r) => r.wasImputed);

  res.json({
    stage: 'processed',
    total: rows.length,
    offset,
    limit,
    rows: rows.slice(offset, offset + limit),
  });
});

app.get('/api/dataset/export', (req, res) => {
  const stage = req.query.stage === 'processed' ? 'processed' : 'raw';
  if (stage === 'raw') {
    const csv = recordsToCsv(
      engine.rawDataset as unknown as Array<Record<string, unknown>>,
      [...RAW_CSV_COLUMNS]
    );
    res.setHeader('Content-Type', 'text/csv; charset=utf-8');
    res.setHeader('Content-Disposition', 'attachment; filename="telco_churn_raw.csv"');
    res.send(csv);
    return;
  }

  const csv = recordsToCsv(
    engine.cleanedDataset.map(({ wasImputed: _w, imputedFields: _f, ...rest }) => rest) as unknown as Array<
      Record<string, unknown>
    >
  );
  res.setHeader('Content-Type', 'text/csv; charset=utf-8');
  res.setHeader('Content-Disposition', 'attachment; filename="telco_churn_processed.csv"');
  res.send(csv);
});

app.post('/api/dataset/upload', (req, res) => {
  try {
    const csvText = String(req.body?.csv ?? '');
    const sourceName = String(req.body?.filename ?? 'Uploaded Churn Dataset').slice(0, 80);
    if (!csvText.trim()) {
      res.status(400).json({ error: 'CSV content is empty.' });
      return;
    }
    const parsed = parseChurnCsv(csvText);
    if (parsed.length < 60) {
      res.status(400).json({
        error: 'Upload at least 60 rows with a Churn column (Yes/No) for reliable CV training.',
      });
      return;
    }
    const summary = engine.train(parsed, engine.summary.config, `${sourceName} (${parsed.length} rows)`);
    res.json(summary);
  } catch (err) {
    res.status(400).json({
      error: err instanceof Error ? err.message : 'Unable to parse uploaded CSV.',
    });
  }
});

app.get('/api/openapi.json', (req, res) => {
  const host = req.get('host') || `localhost:${PORT}`;
  const proto = req.headers['x-forwarded-proto'] || req.protocol || 'http';
  res.json(buildOpenApiSpec(`${proto}://${host}`));
});

app.get('/api/python-bundle', (_req, res) => {
  res.json({ files: getPythonFastApiBundle() });
});

app.get('/api/python-bundle/download.zip', async (_req, res) => {
  const zip = new JSZip();
  const folder = zip.folder('churn_prediction_fastapi');
  for (const file of getPythonFastApiBundle()) {
    folder?.file(file.path, file.content);
  }
  // Include the exact training dataset CSV inside data/ so the user can run train_pipeline.py immediately!
  const csv = recordsToCsv(
    engine.rawDataset as unknown as Array<Record<string, unknown>>,
    [...RAW_CSV_COLUMNS]
  );
  folder?.file('data/telco_churn_raw.csv', csv);

  const buffer = await zip.generateAsync({ type: 'nodebuffer' });
  res.setHeader('Content-Type', 'application/zip');
  res.setHeader(
    'Content-Disposition',
    'attachment; filename="churn_prediction_fastapi.zip"'
  );
  res.send(buffer);
});

/* -------------------------------------------------------------------------- */
/* Vite Dev Middleware / Production Static Hosting                            */
/* -------------------------------------------------------------------------- */

const distDir = path.resolve(__dirname, 'dist');
const isProd = process.env.NODE_ENV === 'production' && fs.existsSync(distDir);

if (isProd) {
  app.use(express.static(distDir));
  app.get('*', (_req, res) => {
    res.sendFile(path.join(distDir, 'index.html'));
  });
} else {
  const { createServer: createViteServer } = await import('vite');
  const vite = await createViteServer({
    server: { middlewareMode: true },
    appType: 'spa',
  });
  app.use(vite.middlewares);
}

app.listen(PORT, '0.0.0.0', () => {
  console.log(`[ChurnLens] Server listening on http://localhost:${PORT}`);
});
