import { useEffect, useState } from 'react';
import { Check, Copy, Play } from 'lucide-react';
import type {
  ModelKey,
  PipelineSummary,
  PredictRequestInput,
  PredictResponse,
} from '../ml/types.ts';

const PRESETS: Array<{ label: string; payload: PredictRequestInput }> = [
  {
    label: 'High-Risk New Fiber Customer',
    payload: {
      customerID: 'CUST-9104',
      gender: 'Female',
      SeniorCitizen: 0,
      Partner: 'No',
      Dependents: 'No',
      tenure: 3,
      PhoneService: 'Yes',
      MultipleLines: 'No',
      InternetService: 'Fiber optic',
      OnlineSecurity: 'No',
      OnlineBackup: 'No',
      DeviceProtection: 'No',
      TechSupport: 'No',
      StreamingTV: 'Yes',
      StreamingMovies: 'Yes',
      Contract: 'Month-to-month',
      PaperlessBilling: 'Yes',
      PaymentMethod: 'Electronic check',
      MonthlyCharges: 95.4,
      TotalCharges: 248.0,
    },
  },
  {
    label: 'Loyal Two-Year Subscriber',
    payload: {
      customerID: 'CUST-2218',
      gender: 'Male',
      SeniorCitizen: 0,
      Partner: 'Yes',
      Dependents: 'Yes',
      tenure: 58,
      PhoneService: 'Yes',
      MultipleLines: 'Yes',
      InternetService: 'DSL',
      OnlineSecurity: 'Yes',
      OnlineBackup: 'Yes',
      DeviceProtection: 'Yes',
      TechSupport: 'Yes',
      StreamingTV: 'No',
      StreamingMovies: 'No',
      Contract: 'Two year',
      PaperlessBilling: 'No',
      PaymentMethod: 'Credit card (automatic)',
      MonthlyCharges: 64.2,
      TotalCharges: 3720.0,
    },
  },
  {
    label: 'Price-Increase Alert (14 mo)',
    payload: {
      customerID: 'CUST-5582',
      gender: 'Male',
      SeniorCitizen: 1,
      Partner: 'No',
      Dependents: 'No',
      tenure: 14,
      PhoneService: 'Yes',
      MultipleLines: 'Yes',
      InternetService: 'Fiber optic',
      OnlineSecurity: 'No',
      OnlineBackup: 'No',
      DeviceProtection: 'No',
      TechSupport: 'No',
      StreamingTV: 'Yes',
      StreamingMovies: 'No',
      Contract: 'Month-to-month',
      PaperlessBilling: 'Yes',
      PaymentMethod: 'Electronic check',
      MonthlyCharges: 89.5,
      TotalCharges: 1030.0,
    },
  },
];

interface PredictApiViewProps {
  summary: PipelineSummary;
}

export function PredictApiView({ summary }: PredictApiViewProps) {
  const [form, setForm] = useState<PredictRequestInput>(PRESETS[0].payload);
  const [modelOverride, setModelOverride] = useState<ModelKey>(summary.selectedModelKey);
  const [useCustomThreshold, setUseCustomThreshold] = useState(false);
  const [customThreshold, setCustomThreshold] = useState(
    summary.models.find((m) => m.isSelected)?.optimalThreshold ?? 0.5
  );
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [copied, setCopied] = useState<string | null>(null);
  const [snippetTab, setSnippetTab] = useState<'json' | 'curl' | 'python'>('json');
  const [batchResults, setBatchResults] = useState<PredictResponse[] | null>(null);
  const [batchLoading, setBatchLoading] = useState(false);

  const runPrediction = async (
    payload: PredictRequestInput,
    targetModel: ModelKey,
    thresholdOverride?: number
  ) => {
    setLoading(true);
    setError(null);
    try {
      const body = thresholdOverride !== undefined ? { ...payload, threshold: thresholdOverride } : payload;
      const res = await fetch(`/api/predict?model=${targetModel}`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(body),
      });
      const json = await res.json();
      if (!res.ok) {
        setError(json.error || 'Prediction request failed.');
      } else {
        setResult(json as PredictResponse);
      }
    } catch {
      setError('Unable to reach /api/predict.');
    } finally {
      setLoading(false);
    }
  };

  // Run an initial live prediction so the pane opens populated with real output
  useEffect(() => {
    void runPrediction(PRESETS[0].payload, summary.selectedModelKey);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [summary.runId]);

  const handleBatchDemo = async () => {
    setBatchLoading(true);
    try {
      const res = await fetch('/api/predict/batch', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ customers: PRESETS.map((p) => p.payload) }),
      });
      const json = await res.json();
      if (res.ok) setBatchResults(json.predictions as PredictResponse[]);
    } finally {
      setBatchLoading(false);
    }
  };

  const origin = typeof window !== 'undefined' ? window.location.origin : 'http://localhost:3000';
  const requestBodyObj = useCustomThreshold
    ? { ...form, threshold: customThreshold }
    : form;

  const curlSnippet = `curl -X POST "${origin}/api/predict" \\
  -H "Content-Type: application/json" \\
  -d '${JSON.stringify(requestBodyObj, null, 2)}'`;

  const pythonSnippet = `import requests

payload = ${JSON.stringify(requestBodyObj, null, 2)
    .replace(/\btrue\b/g, 'True')
    .replace(/\bfalse\b/g, 'False')
    .replace(/\bnull\b/g, 'None')}

response = requests.post("${origin}/api/predict", json=payload, timeout=10)
response.raise_for_status()
print(response.json())`;

  const copyText = (text: string, id: string) => {
    void navigator.clipboard.writeText(text);
    setCopied(id);
    setTimeout(() => setCopied(null), 1600);
  };

  const riskColor = (tier: PredictResponse['risk_tier']) => {
    if (tier === 'Critical') return 'text-red-700';
    if (tier === 'High') return 'text-amber-700';
    if (tier === 'Moderate') return 'text-blue-700';
    return 'text-emerald-700';
  };

  const probBarColor = (prob: number) => {
    if (prob >= 0.72) return 'bg-red-600';
    if (prob >= 0.5) return 'bg-amber-500';
    if (prob >= 0.28) return 'bg-blue-600';
    return 'bg-emerald-600';
  };

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-4 pb-6 border-b border-slate-200">
        <div>
          <p className="text-xs font-medium text-slate-500">
            Live endpoint: POST /api/predict · Active default: {summary.selectedModelName}
          </p>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 mt-1">
            Interactive Churn Prediction API
          </h1>
          <p className="text-sm text-slate-600 mt-1 max-w-2xl">
            Submit customer billing and contract attributes to score churn probability, binary classification, risk tier, and local counterfactual drivers in real time.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          {PRESETS.map((p) => (
            <button
              key={p.label}
              type="button"
              onClick={() => {
                setForm(p.payload);
                void runPrediction(
                  p.payload,
                  modelOverride,
                  useCustomThreshold ? customThreshold : undefined
                );
              }}
              className="px-3 py-1.5 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 whitespace-nowrap shrink-0 cursor-pointer"
            >
              {p.label}
            </button>
          ))}
        </div>
      </div>

      {/* Main split: Form (left) + Result (right) */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-start">
        <form
          onSubmit={(e) => {
            e.preventDefault();
            void runPrediction(
              form,
              modelOverride,
              useCustomThreshold ? customThreshold : undefined
            );
          }}
          className="xl:col-span-7 bg-white border border-slate-200 rounded-md p-6 space-y-5"
        >
          <div className="flex flex-wrap items-center justify-between gap-3 pb-4 border-b border-slate-200">
            <h2 className="text-base font-semibold text-slate-900">
              Customer Input Payload
            </h2>
            <select
              value={modelOverride}
              onChange={(e) => setModelOverride(e.target.value as ModelKey)}
              className="px-3 py-1.5 text-xs border border-slate-300 rounded-md bg-white text-slate-800"
            >
              {summary.models.map((m) => (
                <option key={m.key} value={m.key}>
                  {m.name}
                  {m.isSelected ? ' (Deployed)' : ''}
                </option>
              ))}
            </select>
          </div>

          <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs">
            <label className="block">
              <span className="text-slate-600 font-medium">Customer ID</span>
              <input
                type="text"
                value={form.customerID ?? ''}
                onChange={(e) => setForm({ ...form, customerID: e.target.value })}
                className="mt-1 w-full px-3 py-2 text-sm border border-slate-300 rounded-md font-mono"
              />
            </label>
            <label className="block">
              <span className="text-slate-600 font-medium">Contract Type</span>
              <select
                value={form.Contract}
                onChange={(e) =>
                  setForm({
                    ...form,
                    Contract: e.target.value as PredictRequestInput['Contract'],
                  })
                }
                className="mt-1 w-full px-3 py-2 text-sm border border-slate-300 rounded-md bg-white"
              >
                <option value="Month-to-month">Month-to-month</option>
                <option value="One year">One year</option>
                <option value="Two year">Two year</option>
              </select>
            </label>
            <label className="block">
              <span className="text-slate-600 font-medium">Payment Method</span>
              <select
                value={form.PaymentMethod}
                onChange={(e) =>
                  setForm({
                    ...form,
                    PaymentMethod: e.target.value as PredictRequestInput['PaymentMethod'],
                  })
                }
                className="mt-1 w-full px-3 py-2 text-sm border border-slate-300 rounded-md bg-white"
              >
                <option value="Electronic check">Electronic check</option>
                <option value="Mailed check">Mailed check</option>
                <option value="Bank transfer (automatic)">Bank transfer (automatic)</option>
                <option value="Credit card (automatic)">Credit card (automatic)</option>
              </select>
            </label>

            <label className="block">
              <span className="text-slate-600 font-medium">Tenure (months)</span>
              <input
                type="number"
                min={0}
                max={120}
                value={form.tenure}
                onChange={(e) => setForm({ ...form, tenure: Number(e.target.value) })}
                className="mt-1 w-full px-3 py-2 text-sm border border-slate-300 rounded-md font-mono tabular-nums"
              />
            </label>
            <label className="block">
              <span className="text-slate-600 font-medium">Monthly Charges ($)</span>
              <input
                type="number"
                min={10}
                max={250}
                step={0.1}
                value={form.MonthlyCharges}
                onChange={(e) => setForm({ ...form, MonthlyCharges: Number(e.target.value) })}
                className="mt-1 w-full px-3 py-2 text-sm border border-slate-300 rounded-md font-mono tabular-nums"
              />
            </label>
            <label className="block">
              <span className="text-slate-600 font-medium">Total Charges ($)</span>
              <input
                type="number"
                min={0}
                step={1}
                value={form.TotalCharges ?? ''}
                placeholder="Blank → auto-impute"
                onChange={(e) =>
                  setForm({
                    ...form,
                    TotalCharges: e.target.value === '' ? null : Number(e.target.value),
                  })
                }
                className="mt-1 w-full px-3 py-2 text-sm border border-slate-300 rounded-md font-mono tabular-nums"
              />
            </label>

            <label className="block">
              <span className="text-slate-600 font-medium">Internet Service</span>
              <select
                value={form.InternetService}
                onChange={(e) => {
                  const val = e.target.value as PredictRequestInput['InternetService'];
                  setForm({
                    ...form,
                    InternetService: val,
                    OnlineSecurity: val === 'No' ? 'No internet service' : 'No',
                    TechSupport: val === 'No' ? 'No internet service' : 'No',
                    OnlineBackup: val === 'No' ? 'No internet service' : 'No',
                    DeviceProtection: val === 'No' ? 'No internet service' : 'No',
                    StreamingTV: val === 'No' ? 'No internet service' : 'No',
                    StreamingMovies: val === 'No' ? 'No internet service' : 'No',
                  });
                }}
                className="mt-1 w-full px-3 py-2 text-sm border border-slate-300 rounded-md bg-white"
              >
                <option value="Fiber optic">Fiber optic</option>
                <option value="DSL">DSL</option>
                <option value="No">No</option>
              </select>
            </label>
            <label className="block">
              <span className="text-slate-600 font-medium">Online Security</span>
              <select
                disabled={form.InternetService === 'No'}
                value={form.OnlineSecurity ?? 'No'}
                onChange={(e) =>
                  setForm({
                    ...form,
                    OnlineSecurity: e.target.value as PredictRequestInput['OnlineSecurity'],
                  })
                }
                className="mt-1 w-full px-3 py-2 text-sm border border-slate-300 rounded-md bg-white disabled:bg-slate-50"
              >
                <option value="No">No</option>
                <option value="Yes">Yes</option>
                <option value="No internet service">No internet service</option>
              </select>
            </label>
            <label className="block">
              <span className="text-slate-600 font-medium">Tech Support</span>
              <select
                disabled={form.InternetService === 'No'}
                value={form.TechSupport ?? 'No'}
                onChange={(e) =>
                  setForm({
                    ...form,
                    TechSupport: e.target.value as PredictRequestInput['TechSupport'],
                  })
                }
                className="mt-1 w-full px-3 py-2 text-sm border border-slate-300 rounded-md bg-white disabled:bg-slate-50"
              >
                <option value="No">No</option>
                <option value="Yes">Yes</option>
                <option value="No internet service">No internet service</option>
              </select>
            </label>

            <label className="block">
              <span className="text-slate-600 font-medium">Senior Citizen</span>
              <select
                value={form.SeniorCitizen ?? 0}
                onChange={(e) =>
                  setForm({ ...form, SeniorCitizen: Number(e.target.value) === 1 ? 1 : 0 })
                }
                className="mt-1 w-full px-3 py-2 text-sm border border-slate-300 rounded-md bg-white"
              >
                <option value={0}>No (0)</option>
                <option value={1}>Yes (1)</option>
              </select>
            </label>
            <label className="block">
              <span className="text-slate-600 font-medium">Paperless Billing</span>
              <select
                value={form.PaperlessBilling ?? 'Yes'}
                onChange={(e) =>
                  setForm({ ...form, PaperlessBilling: e.target.value as 'Yes' | 'No' })
                }
                className="mt-1 w-full px-3 py-2 text-sm border border-slate-300 rounded-md bg-white"
              >
                <option value="Yes">Yes</option>
                <option value="No">No</option>
              </select>
            </label>
            <label className="block">
              <span className="text-slate-600 font-medium">Streaming TV</span>
              <select
                disabled={form.InternetService === 'No'}
                value={form.StreamingTV ?? 'No'}
                onChange={(e) =>
                  setForm({
                    ...form,
                    StreamingTV: e.target.value as PredictRequestInput['StreamingTV'],
                  })
                }
                className="mt-1 w-full px-3 py-2 text-sm border border-slate-300 rounded-md bg-white disabled:bg-slate-50"
              >
                <option value="No">No</option>
                <option value="Yes">Yes</option>
                <option value="No internet service">No internet service</option>
              </select>
            </label>
          </div>

          <div className="pt-4 border-t border-slate-200 flex flex-wrap items-center justify-between gap-4">
            <div className="flex items-center gap-3 text-xs">
              <label className="inline-flex items-center gap-1.5 text-slate-600 cursor-pointer">
                <input
                  type="checkbox"
                  checked={useCustomThreshold}
                  onChange={(e) => setUseCustomThreshold(e.target.checked)}
                  className="accent-blue-700"
                />
                Override threshold
              </label>
              {useCustomThreshold && (
                <div className="flex items-center gap-2">
                  <input
                    type="range"
                    min={0.1}
                    max={0.9}
                    step={0.01}
                    value={customThreshold}
                    onChange={(e) => setCustomThreshold(Number(e.target.value))}
                    className="w-24 accent-blue-700"
                  />
                  <span className="font-mono tabular-nums text-slate-900">
                    {customThreshold.toFixed(2)}
                  </span>
                </div>
              )}
            </div>

            <button
              type="submit"
              disabled={loading}
              className="inline-flex items-center gap-2 px-5 py-2.5 text-sm font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 disabled:opacity-60 whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Play className="w-4 h-4" />
              {loading ? 'Scoring...' : 'Predict Churn'}
            </button>
          </div>
          {error && (
            <div className="px-3.5 py-2.5 text-xs bg-red-50 border border-red-200 text-red-700 rounded-md">
              {error}
            </div>
          )}
        </form>

        {/* Prediction Result Panel */}
        <div className="xl:col-span-5 space-y-6">
          <div className="bg-white border border-slate-200 rounded-md p-6">
            {result ? (
              <div className="space-y-5">
                <div className="flex items-start justify-between gap-4">
                  <div>
                    <div className="text-xs font-medium text-slate-500">
                      {result.customerID} · {result.model_name}
                    </div>
                    <div className="mt-1 flex items-baseline gap-3">
                      <span className="text-3xl font-semibold font-mono tabular-nums text-slate-900">
                        {(result.churn_probability * 100).toFixed(1)}%
                      </span>
                      <span className={`text-sm font-semibold ${riskColor(result.risk_tier)}`}>
                        {result.risk_tier} Risk
                      </span>
                    </div>
                  </div>
                  <div className="text-right">
                    <div className="text-xs text-slate-500">Prediction (τ={result.threshold_used.toFixed(2)})</div>
                    <div
                      className={`mt-1 text-lg font-semibold ${
                        result.prediction === 1 ? 'text-red-700' : 'text-emerald-700'
                      }`}
                    >
                      {result.prediction_label} ({result.prediction})
                    </div>
                  </div>
                </div>

                {/* Probability bar with threshold tick */}
                <div>
                  <div className="relative h-3 w-full bg-slate-100 rounded-full overflow-hidden">
                    <div
                      className={`h-full transition-all duration-200 ${probBarColor(result.churn_probability)}`}
                      style={{ width: `${Math.round(result.churn_probability * 100)}%` }}
                    />
                    <div
                      className="absolute top-0 bottom-0 w-0.5 bg-slate-900"
                      style={{ left: `${Math.round(result.threshold_used * 100)}%` }}
                      title={`Threshold ${result.threshold_used.toFixed(2)}`}
                    />
                  </div>
                  <div className="flex justify-between text-[11px] font-mono text-slate-400 mt-1">
                    <span>0%</span>
                    <span className="text-slate-600">τ={result.threshold_used.toFixed(2)}</span>
                    <span>100%</span>
                  </div>
                </div>

                <div className="p-3.5 bg-slate-50 border border-slate-200 rounded-md">
                  <div className="text-xs font-semibold text-slate-800">
                    Recommended Retention Action
                  </div>
                  <p className="text-xs text-slate-600 mt-1 leading-relaxed">
                    {result.recommended_action}
                  </p>
                  <div className="mt-2 pt-2 border-t border-slate-200 flex items-center justify-between text-xs text-slate-500 font-mono tabular-nums">
                    <span>Annual LTV: ${result.expected_annual_ltv}</span>
                    <span>Net Save EV: ${result.expected_value_if_retained}</span>
                  </div>
                </div>

                {/* Engineered features computed server-side */}
                <div>
                  <h3 className="text-xs font-semibold text-slate-700 mb-2">
                    Engineered Features (Computed by API)
                  </h3>
                  <div className="grid grid-cols-2 gap-x-4 gap-y-2 text-xs">
                    <div className="flex justify-between border-b border-slate-100 pb-1">
                      <span className="text-slate-500">tenure_group</span>
                      <span className="font-mono text-slate-900">{result.engineered_features.tenure_group}</span>
                    </div>
                    <div className="flex justify-between border-b border-slate-100 pb-1">
                      <span className="text-slate-500">avg_monthly_spend</span>
                      <span className="font-mono text-slate-900 tabular-nums">${result.engineered_features.avg_monthly_spend.toFixed(2)}</span>
                    </div>
                    <div className="flex justify-between border-b border-slate-100 pb-1">
                      <span className="text-slate-500">spend_velocity</span>
                      <span className="font-mono text-slate-900 tabular-nums">{result.engineered_features.spend_velocity_ratio.toFixed(2)}x</span>
                    </div>
                    <div className="flex justify-between border-b border-slate-100 pb-1">
                      <span className="text-slate-500">add_ons</span>
                      <span className="font-mono text-slate-900 tabular-nums">{result.engineered_features.service_engagement_count}</span>
                    </div>
                  </div>
                </div>

                {/* Top risk drivers */}
                {result.top_risk_drivers.length > 0 && (
                  <div>
                    <h3 className="text-xs font-semibold text-slate-700 mb-2">
                      Local Counterfactual Risk Drivers
                    </h3>
                    <div className="space-y-1.5">
                      {result.top_risk_drivers.map((d) => (
                        <div key={d.feature} className="flex items-center justify-between text-xs">
                          <span className="text-slate-600 truncate pr-2">
                            {d.feature}: <span className="text-slate-900">{d.displayValue}</span>
                          </span>
                          <span
                            className={`font-mono tabular-nums shrink-0 ${
                              d.direction === 'increases_risk' ? 'text-red-700' : 'text-emerald-700'
                            }`}
                          >
                            {d.direction === 'increases_risk' ? '+' : '−'}
                            {d.impact.toFixed(1)} pp
                          </span>
                        </div>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ) : (
              <div className="py-12 text-center text-sm text-slate-500">
                Submit customer attributes to invoke POST /api/predict.
              </div>
            )}
          </div>
        </div>
      </div>

      {/* Response JSON + cURL + Python snippet */}
      <div className="bg-white border border-slate-200 rounded-md overflow-hidden">
        <div className="px-5 py-3 border-b border-slate-200 flex items-center justify-between gap-4">
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md">
            {(['json', 'curl', 'python'] as const).map((t) => (
              <button
                key={t}
                type="button"
                onClick={() => setSnippetTab(t)}
                className={`px-3 py-1 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                  snippetTab === t ? 'bg-white text-slate-900 shadow-xs' : 'text-slate-600 hover:text-slate-900'
                }`}
              >
                {t === 'json' ? 'Response JSON' : t === 'curl' ? 'cURL' : 'Python requests'}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() =>
              copyText(
                snippetTab === 'json'
                  ? JSON.stringify(result ?? {}, null, 2)
                  : snippetTab === 'curl'
                    ? curlSnippet
                    : pythonSnippet,
                snippetTab
              )
            }
            className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 border border-slate-300 rounded-md hover:bg-slate-50 cursor-pointer"
          >
            {copied === snippetTab ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
            {copied === snippetTab ? 'Copied' : 'Copy'}
          </button>
        </div>
        <pre className="p-5 text-xs font-mono text-slate-800 bg-slate-50 overflow-x-auto max-h-[280px]">
          {snippetTab === 'json'
            ? JSON.stringify(result ?? {}, null, 2)
            : snippetTab === 'curl'
              ? curlSnippet
              : pythonSnippet}
        </pre>
      </div>

      {/* Batch scoring demo */}
      <div className="bg-white border border-slate-200 rounded-md overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Batch Scoring Endpoint (POST /api/predict/batch)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Score all 3 sample customer personas in a single vectorized REST call.
            </p>
          </div>
          <button
            type="button"
            disabled={batchLoading}
            onClick={handleBatchDemo}
            className="px-4 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 disabled:opacity-60 whitespace-nowrap shrink-0 cursor-pointer"
          >
            {batchLoading ? 'Running Batch...' : 'Score 3 Sample Customers'}
          </button>
        </div>
        {batchResults && (
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-200 font-medium text-slate-600">
                  <th className="text-left px-6 py-2.5">Customer ID</th>
                  <th className="text-right px-4 py-2.5">Probability</th>
                  <th className="text-left px-4 py-2.5">Risk Tier</th>
                  <th className="text-left px-4 py-2.5">Prediction</th>
                  <th className="text-left px-6 py-2.5">Recommended Action</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {batchResults.map((b) => (
                  <tr key={b.customerID}>
                    <td className="px-6 py-3 font-mono text-slate-900">{b.customerID}</td>
                    <td className="px-4 py-3 text-right font-mono tabular-nums font-medium text-slate-900">
                      {(b.churn_probability * 100).toFixed(1)}%
                    </td>
                    <td className={`px-4 py-3 font-medium ${riskColor(b.risk_tier)}`}>
                      {b.risk_tier}
                    </td>
                    <td className="px-4 py-3 font-medium text-slate-800">
                      {b.prediction_label} ({b.prediction})
                    </td>
                    <td className="px-6 py-3 text-slate-600">{b.recommended_action}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
