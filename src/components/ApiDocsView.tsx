import { useState } from 'react';
import { ExternalLink, Play } from 'lucide-react';

interface EndpointDoc {
  id: string;
  method: 'GET' | 'POST';
  path: string;
  summary: string;
  description: string;
  sampleBody?: Record<string, unknown>;
}

const ENDPOINTS: EndpointDoc[] = [
  {
    id: 'health',
    method: 'GET',
    path: '/api/health',
    summary: 'Health check & deployed model info',
    description: 'Returns service health, active champion model name, holdout AUC-ROC, PR-AUC, optimal decision threshold, and training timestamp.',
  },
  {
    id: 'predict',
    method: 'POST',
    path: '/api/predict',
    summary: 'Predict single customer churn',
    description: 'Accepts raw customer attributes, applies train-fitted imputation, engineered features, one-hot encoding, and StandardScaler, then returns churn_probability, binary prediction (0/1), risk_tier, recommended_action, and local risk drivers.',
    sampleBody: {
      customerID: 'CUST-4821',
      tenure: 4,
      InternetService: 'Fiber optic',
      Contract: 'Month-to-month',
      PaymentMethod: 'Electronic check',
      OnlineSecurity: 'No',
      TechSupport: 'No',
      MonthlyCharges: 91.5,
      TotalCharges: 342.0,
    },
  },
  {
    id: 'batch',
    method: 'POST',
    path: '/api/predict/batch',
    summary: 'Score batch of customers',
    description: 'Accepts up to 250 customer objects under the `customers` key and returns individual churn predictions plus aggregate churn count.',
    sampleBody: {
      customers: [
        {
          customerID: 'BATCH-01',
          tenure: 2,
          InternetService: 'Fiber optic',
          Contract: 'Month-to-month',
          PaymentMethod: 'Electronic check',
          MonthlyCharges: 95.0,
        },
        {
          customerID: 'BATCH-02',
          tenure: 52,
          InternetService: 'DSL',
          Contract: 'Two year',
          PaymentMethod: 'Credit card (automatic)',
          OnlineSecurity: 'Yes',
          TechSupport: 'Yes',
          MonthlyCharges: 58.5,
          TotalCharges: 3042.0,
        },
      ],
    },
  },
  {
    id: 'summary',
    method: 'GET',
    path: '/api/pipeline/summary',
    summary: 'Full pipeline evaluation report',
    description: 'Returns dataset statistics, missing-value imputation report, StandardScaler parameters, engineered feature distributions, CV grid search trials, ROC/PR curves, and business-impact model leaderboard.',
  },
  {
    id: 'openapi',
    method: 'GET',
    path: '/api/openapi.json',
    summary: 'OpenAPI 3.1 schema document',
    description: 'Machine-readable OpenAPI 3.1 JSON specification describing all REST endpoints and payload validation rules.',
  },
];

export function ApiDocsView() {
  const [responses, setResponses] = useState<
    Record<string, { status: number; ms: number; body: string }>
  >({});
  const [runningId, setRunningId] = useState<string | null>(null);

  const invoke = async (ep: EndpointDoc) => {
    setRunningId(ep.id);
    const t0 = performance.now();
    try {
      const res = await fetch(ep.path, {
        method: ep.method,
        headers: ep.sampleBody ? { 'Content-Type': 'application/json' } : undefined,
        body: ep.sampleBody ? JSON.stringify(ep.sampleBody) : undefined,
      });
      const json = await res.json();
      setResponses((prev) => ({
        ...prev,
        [ep.id]: {
          status: res.status,
          ms: Math.round(performance.now() - t0),
          body: JSON.stringify(json, null, 2).slice(0, 2600),
        },
      }));
    } catch (err) {
      setResponses((prev) => ({
        ...prev,
        [ep.id]: {
          status: 0,
          ms: Math.round(performance.now() - t0),
          body: err instanceof Error ? err.message : 'Request failed.',
        },
      }));
    } finally {
      setRunningId(null);
    }
  };

  return (
    <div className="space-y-8">
      <div className="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-4 pb-6 border-b border-slate-200">
        <div>
          <p className="text-xs font-medium text-slate-500">
            OpenAPI 3.1 · REST JSON · Input schema validation
          </p>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 mt-1">
            REST API Documentation
          </h1>
          <p className="text-sm text-slate-600 mt-1 max-w-2xl">
            Every endpoint below is live on this server. Click Try Endpoint to send a real HTTP request and inspect the JSON response.
          </p>
        </div>

        <a
          href="/api/openapi.json"
          target="_blank"
          rel="noreferrer"
          className="inline-flex items-center gap-2 px-4 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 whitespace-nowrap shrink-0"
        >
          View openapi.json
          <ExternalLink className="w-3.5 h-3.5" />
        </a>
      </div>

      <div className="space-y-4">
        {ENDPOINTS.map((ep) => {
          const resp = responses[ep.id];
          return (
            <div
              key={ep.id}
              className="bg-white border border-slate-200 rounded-md overflow-hidden"
            >
              <div className="px-6 py-4 flex flex-col sm:flex-row sm:items-center sm:justify-between gap-3">
                <div className="flex flex-wrap items-center gap-3 min-w-0">
                  <span
                    className={`font-mono text-xs font-semibold w-12 shrink-0 ${
                      ep.method === 'POST' ? 'text-blue-700' : 'text-emerald-700'
                    }`}
                  >
                    {ep.method}
                  </span>
                  <span className="font-mono text-sm font-medium text-slate-900">
                    {ep.path}
                  </span>
                  <span className="text-xs text-slate-500">{ep.summary}</span>
                </div>
                <button
                  type="button"
                  disabled={runningId === ep.id}
                  onClick={() => void invoke(ep)}
                  className="inline-flex items-center gap-1.5 px-3.5 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 disabled:opacity-60 whitespace-nowrap shrink-0 cursor-pointer"
                >
                  <Play className="w-3.5 h-3.5" />
                  {runningId === ep.id ? 'Sending...' : 'Try Endpoint'}
                </button>
              </div>

              <div className="px-6 pb-4 text-xs text-slate-600 leading-relaxed border-b border-slate-100">
                {ep.description}
              </div>

              {ep.sampleBody && (
                <div className="px-6 py-3 bg-slate-50/70 border-b border-slate-200">
                  <div className="text-[11px] font-medium text-slate-500 mb-1.5">
                    Sample Request Body
                  </div>
                  <pre className="text-xs font-mono text-slate-700 overflow-x-auto">
                    {JSON.stringify(ep.sampleBody, null, 2)}
                  </pre>
                </div>
              )}

              {resp && (
                <div className="px-6 py-4 bg-slate-900 text-slate-100">
                  <div className="flex items-center justify-between text-xs mb-2 font-mono">
                    <span
                      className={
                        resp.status >= 200 && resp.status < 300
                          ? 'text-emerald-400'
                          : 'text-red-400'
                      }
                    >
                      HTTP {resp.status}
                    </span>
                    <span className="text-slate-400 tabular-nums">{resp.ms} ms</span>
                  </div>
                  <pre className="text-xs font-mono overflow-x-auto max-h-[260px] text-slate-200">
                    {resp.body}
                  </pre>
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}
