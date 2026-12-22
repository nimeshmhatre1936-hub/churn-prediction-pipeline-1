import { useMemo, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { RefreshCw } from 'lucide-react';
import { computeConfusionAtThreshold } from '../ml/metrics.ts';
import type { ModelKey, PipelineSummary } from '../ml/types.ts';

interface ModelsTuningViewProps {
  summary: PipelineSummary;
  selectedModelKey: ModelKey;
  onSelectModelKey: (key: ModelKey) => void;
  onRetrained: (nextSummary: PipelineSummary) => void;
}

export function ModelsTuningView({
  summary,
  selectedModelKey,
  onSelectModelKey,
  onRetrained,
}: ModelsTuningViewProps) {
  const model = useMemo(
    () => summary.models.find((m) => m.key === selectedModelKey) ?? summary.models[0],
    [summary.models, selectedModelKey]
  );

  const [threshold, setThreshold] = useState<number>(model.optimalThreshold);
  const [selectionMetric, setSelectionMetric] = useState<'net_profit' | 'auc_roc' | 'pr_auc'>(
    summary.config.selectionMetric
  );
  const [cvFolds, setCvFolds] = useState(summary.config.cvFolds);
  const [offerCost, setOfferCost] = useState(summary.config.business.retentionOfferCost);
  const [saveRatePct, setSaveRatePct] = useState(Math.round(summary.config.business.saveRate * 100));
  const [annualLtv, setAnnualLtv] = useState(summary.config.business.annualCustomerLtv);
  const [retraining, setRetraining] = useState(false);

  const switchModel = (key: ModelKey) => {
    onSelectModelKey(key);
    const next = summary.models.find((m) => m.key === key);
    if (next) setThreshold(next.optimalThreshold);
  };

  // Compute live confusion matrix and business profit directly from real holdout probabilities
  const liveMatrix = useMemo(
    () =>
      computeConfusionAtThreshold(model.testLabels, model.testProbabilities, threshold, {
        retentionOfferCost: offerCost,
        saveRate: saveRatePct / 100,
        annualCustomerLtv: annualLtv,
      }),
    [model, threshold, offerCost, saveRatePct, annualLtv]
  );

  const liveProfitCurve = useMemo(() => {
    const biz = {
      retentionOfferCost: offerCost,
      saveRate: saveRatePct / 100,
      annualCustomerLtv: annualLtv,
    };
    const pts = [];
    for (let t = 10; t <= 90; t += 5) {
      const m = computeConfusionAtThreshold(model.testLabels, model.testProbabilities, t / 100, biz);
      pts.push({
        threshold: Number((t / 100).toFixed(2)),
        profitLift: m.profitLift,
        recall: Number((m.recall * 100).toFixed(1)),
        precision: Number((m.precision * 100).toFixed(1)),
      });
    }
    return pts;
  }, [model, offerCost, saveRatePct, annualLtv]);

  const handleRetrain = async () => {
    setRetraining(true);
    try {
      const res = await fetch('/api/pipeline/retrain', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          cvFolds,
          selectionMetric,
          retentionOfferCost: offerCost,
          saveRate: saveRatePct / 100,
          annualCustomerLtv: annualLtv,
        }),
      });
      if (res.ok) {
        const next = (await res.json()) as PipelineSummary;
        onRetrained(next);
        const match = next.models.find((m) => m.key === selectedModelKey) ?? next.models[0];
        setThreshold(match.optimalThreshold);
      }
    } finally {
      setRetraining(false);
    }
  };

  const importanceChartData = useMemo(
    () =>
      [...model.featureImportance]
        .slice(0, 12)
        .reverse()
        .map((item) => ({
          label: item.label,
          score: item.normalized,
          isEngineered: item.isEngineered,
        })),
    [model.featureImportance]
  );

  return (
    <div className="space-y-8">
      {/* Header + model tabs */}
      <div className="flex flex-col gap-5 pb-6 border-b border-slate-200">
        <div>
          <p className="text-xs font-medium text-slate-500">
            Stratified {summary.config.cvFolds}-fold cross-validation · {summary.models.length} trained algorithms
          </p>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 mt-1">
            Model Evaluation & Hyperparameter Tuning
          </h1>
        </div>

        <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-100 rounded-md w-fit">
          {summary.models.map((m) => (
            <button
              key={m.key}
              type="button"
              onClick={() => switchModel(m.key)}
              className={`px-3.5 py-2 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                m.key === model.key
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              {m.name}
              {m.isSelected ? ' ★' : ''}
            </button>
          ))}
        </div>
      </div>

      {/* Selected model summary */}
      <div className="grid grid-cols-2 lg:grid-cols-5 border border-slate-200 bg-white rounded-md divide-y lg:divide-y-0 lg:divide-x divide-slate-200">
        <div className="p-4">
          <div className="text-xs text-slate-500">CV Mean AUC</div>
          <div className="mt-1 text-xl font-semibold font-mono tabular-nums text-slate-900">
            {model.cvMeanAuc.toFixed(3)}
          </div>
          <div className="text-xs text-slate-400 font-mono tabular-nums">
            ± {model.cvStdAuc.toFixed(3)}
          </div>
        </div>
        <div className="p-4">
          <div className="text-xs text-slate-500">Holdout AUC-ROC</div>
          <div className="mt-1 text-xl font-semibold font-mono tabular-nums text-slate-900">
            {model.testAucRoc.toFixed(3)}
          </div>
          <div className="text-xs text-slate-500 font-mono tabular-nums">
            Log loss {model.logLoss.toFixed(3)}
          </div>
        </div>
        <div className="p-4">
          <div className="text-xs text-slate-500">Holdout PR-AUC</div>
          <div className="mt-1 text-xl font-semibold font-mono tabular-nums text-slate-900">
            {model.testPrAuc.toFixed(3)}
          </div>
          <div className="text-xs text-slate-500 font-mono tabular-nums">
            Brier {model.brierScore.toFixed(3)}
          </div>
        </div>
        <div className="p-4">
          <div className="text-xs text-slate-500">F1 at τ={threshold.toFixed(2)}</div>
          <div className="mt-1 text-xl font-semibold font-mono tabular-nums text-slate-900">
            {liveMatrix.f1.toFixed(3)}
          </div>
          <div className="text-xs text-slate-500 font-mono tabular-nums">
            P {(liveMatrix.precision * 100).toFixed(0)}% · R {(liveMatrix.recall * 100).toFixed(0)}%
          </div>
        </div>
        <div className="p-4">
          <div className="text-xs text-slate-500">Profit Lift (τ={threshold.toFixed(2)})</div>
          <div
            className={`mt-1 text-xl font-semibold font-mono tabular-nums ${
              liveMatrix.profitLift >= 0 ? 'text-emerald-700' : 'text-red-700'
            }`}
          >
            {liveMatrix.profitLift >= 0 ? '+' : ''}${liveMatrix.profitLift.toLocaleString()}
          </div>
          <div className="text-xs text-slate-500 tabular-nums">
            {liveMatrix.customersTargeted} targeted
          </div>
        </div>
      </div>

      {/* Threshold Optimizer + Confusion Matrix */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
        <div className="xl:col-span-5 bg-white border border-slate-200 rounded-md p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-center justify-between gap-2">
              <h2 className="text-base font-semibold text-slate-900">
                Confusion Matrix & Threshold
              </h2>
              <button
                type="button"
                onClick={() => setThreshold(model.optimalThreshold)}
                className="text-xs font-medium text-blue-700 hover:text-blue-800 cursor-pointer"
              >
                Use optimal ({model.optimalThreshold.toFixed(2)})
              </button>
            </div>
            <div className="mt-4">
              <div className="flex items-center justify-between text-xs mb-1.5">
                <span className="text-slate-600">Decision Threshold (τ)</span>
                <span className="font-mono font-semibold text-slate-900 tabular-nums">
                  {threshold.toFixed(2)}
                </span>
              </div>
              <input
                type="range"
                min={0.1}
                max={0.9}
                step={0.01}
                value={threshold}
                onChange={(e) => setThreshold(Number(e.target.value))}
                className="w-full accent-blue-700 cursor-pointer"
              />
              <div className="flex justify-between text-[11px] text-slate-400 font-mono mt-0.5">
                <span>0.10 (High Recall)</span>
                <span>0.90 (High Precision)</span>
              </div>
            </div>

            <div className="mt-6 grid grid-cols-2 gap-3 text-center">
              <div className="p-4 border border-emerald-200 bg-emerald-50/50 rounded-md">
                <div className="text-[11px] font-medium text-emerald-800">
                  True Positive (Caught)
                </div>
                <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-emerald-900">
                  {liveMatrix.tp}
                </div>
                <div className="text-[11px] text-emerald-700 mt-0.5">
                  Actual Churn → Flagged
                </div>
              </div>
              <div className="p-4 border border-amber-200 bg-amber-50/50 rounded-md">
                <div className="text-[11px] font-medium text-amber-800">
                  False Positive (Offer Cost)
                </div>
                <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-amber-900">
                  {liveMatrix.fp}
                </div>
                <div className="text-[11px] text-amber-700 mt-0.5">
                  Retained → Flagged
                </div>
              </div>
              <div className="p-4 border border-red-200 bg-red-50/50 rounded-md">
                <div className="text-[11px] font-medium text-red-800">
                  False Negative (Missed)
                </div>
                <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-red-900">
                  {liveMatrix.fn}
                </div>
                <div className="text-[11px] text-red-700 mt-0.5">
                  Actual Churn → Missed
                </div>
              </div>
              <div className="p-4 border border-slate-200 bg-slate-50 rounded-md">
                <div className="text-[11px] font-medium text-slate-600">
                  True Negative (Quiet)
                </div>
                <div className="mt-1 text-2xl font-semibold font-mono tabular-nums text-slate-900">
                  {liveMatrix.tn}
                </div>
                <div className="text-[11px] text-slate-500 mt-0.5">
                  Retained → Not Contacted
                </div>
              </div>
            </div>
          </div>

          <div className="mt-5 pt-4 border-t border-slate-200 grid grid-cols-3 gap-2 text-xs">
            <div>
              <span className="text-slate-500">Accuracy</span>
              <div className="font-mono font-medium text-slate-900 tabular-nums mt-0.5">
                {(liveMatrix.accuracy * 100).toFixed(1)}%
              </div>
            </div>
            <div>
              <span className="text-slate-500">Precision</span>
              <div className="font-mono font-medium text-slate-900 tabular-nums mt-0.5">
                {(liveMatrix.precision * 100).toFixed(1)}%
              </div>
            </div>
            <div>
              <span className="text-slate-500">Recall</span>
              <div className="font-mono font-medium text-slate-900 tabular-nums mt-0.5">
                {(liveMatrix.recall * 100).toFixed(1)}%
              </div>
            </div>
          </div>
        </div>

        <div className="xl:col-span-7 bg-white border border-slate-200 rounded-md p-6 flex flex-col">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-slate-900">
              Expected Profit Lift by Classification Threshold
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Profit Lift = (TP × Save Rate × Annual LTV) − ((TP + FP) × Retention Offer Cost)
            </p>
          </div>
          <div className="h-[290px] w-full flex-1">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={liveProfitCurve} margin={{ top: 10, right: 20, left: 0, bottom: 8 }}>
                <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 3" />
                <XAxis
                  dataKey="threshold"
                  type="number"
                  domain={[0.1, 0.9]}
                  tickCount={9}
                  tick={{ fontSize: 11, fill: '#64748b' }}
                  label={{ value: 'Classification Threshold (τ)', position: 'insideBottom', offset: -4, fontSize: 11, fill: '#64748b' }}
                />
                <YAxis
                  tickFormatter={(v) => `$${(Number(v) / 1000).toFixed(0)}k`}
                  tick={{ fontSize: 11, fill: '#64748b' }}
                />
                <Tooltip
                  formatter={(v, name) =>
                    name === 'profitLift'
                      ? [`$${Number(v).toLocaleString()}`, 'Profit Lift']
                      : [`${Number(v)}%`, name === 'recall' ? 'Recall' : 'Precision']
                  }
                  labelFormatter={(v) => `Threshold: ${Number(v).toFixed(2)}`}
                  contentStyle={{ borderRadius: '6px', border: '1px solid #e2e8f0', fontSize: '12px' }}
                />
                <ReferenceLine y={0} stroke="#94a3b8" strokeDasharray="3 3" />
                <ReferenceLine
                  x={threshold}
                  stroke="#1d4ed8"
                  strokeWidth={1.5}
                  label={{ value: `τ=${threshold.toFixed(2)}`, position: 'top', fontSize: 10, fill: '#1d4ed8' }}
                />
                <Line
                  type="monotone"
                  dataKey="profitLift"
                  name="profitLift"
                  stroke="#059669"
                  strokeWidth={2.5}
                  dot={{ r: 2.5, fill: '#059669' }}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* CV Hyperparameter Trials + Feature Importances */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
        <div className="xl:col-span-6 bg-white border border-slate-200 rounded-md overflow-hidden">
          <div className="px-6 py-4 border-b border-slate-200">
            <h2 className="text-base font-semibold text-slate-900">
              Hyperparameter Grid Search ({model.name})
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {model.cvFolds}-fold stratified CV scores · best parameter set automatically refit on full training split
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-xs">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-200 font-medium text-slate-600">
                  <th className="text-left px-5 py-2.5">Parameters</th>
                  <th className="text-right px-3 py-2.5">CV AUC</th>
                  <th className="text-right px-3 py-2.5">Std</th>
                  <th className="text-right px-3 py-2.5">PR-AUC</th>
                  <th className="text-right px-5 py-2.5">F1</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {model.tuningTrials.map((t) => (
                  <tr key={t.paramLabel} className={t.isBest ? 'bg-blue-50/50' : 'bg-white'}>
                    <td className="px-5 py-3 font-mono text-slate-900 whitespace-nowrap">
                      {t.paramLabel}
                      {t.isBest && (
                        <span className="ml-2 font-sans text-[11px] font-medium text-blue-700">
                          Best
                        </span>
                      )}
                    </td>
                    <td className="px-3 py-3 text-right font-mono tabular-nums font-medium text-slate-900">
                      {t.cvMeanAuc.toFixed(4)}
                    </td>
                    <td className="px-3 py-3 text-right font-mono tabular-nums text-slate-500">
                      ±{t.cvStdAuc.toFixed(3)}
                    </td>
                    <td className="px-3 py-3 text-right font-mono tabular-nums text-slate-700">
                      {t.cvMeanPrAuc.toFixed(3)}
                    </td>
                    <td className="px-5 py-3 text-right font-mono tabular-nums text-slate-700">
                      {t.cvMeanF1.toFixed(3)}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <div className="px-6 py-3.5 border-t border-slate-200 text-xs text-slate-600">
            {model.description}
          </div>
        </div>

        <div className="xl:col-span-6 bg-white border border-slate-200 rounded-md p-6">
          <div className="flex items-start justify-between gap-2 mb-3">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Top Feature Importances
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Relative importance (0–100) · Engineered features highlighted in cobalt blue
              </p>
            </div>
          </div>
          <div className="h-[310px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart
                data={importanceChartData}
                layout="vertical"
                margin={{ top: 4, right: 20, left: 10, bottom: 4 }}
              >
                <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 3" horizontal={false} />
                <XAxis type="number" domain={[0, 100]} tick={{ fontSize: 11, fill: '#64748b' }} />
                <YAxis
                  type="category"
                  dataKey="label"
                  width={158}
                  tick={{ fontSize: 11, fill: '#334155' }}
                />
                <Tooltip
                  formatter={(v) => [`${Number(v).toFixed(1)}`, 'Relative Importance']}
                  contentStyle={{ borderRadius: '6px', border: '1px solid #e2e8f0', fontSize: '12px' }}
                />
                <Bar dataKey="score" radius={[0, 3, 3, 0]} barSize={16} isAnimationActive={false}>
                  {importanceChartData.map((item) => (
                    <Cell
                      key={item.label}
                      fill={item.isEngineered ? '#1d4ed8' : '#64748b'}
                    />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Live Business Assumptions & Retrain Panel */}
      <div className="bg-white border border-slate-200 rounded-md p-6">
        <div className="flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4 pb-5 border-b border-slate-200">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Business Assumptions & Live Retraining
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Adjust CV folds, selection criterion, or retention economics, then retrain all 4 models on the server.
            </p>
          </div>
          <button
            type="button"
            disabled={retraining}
            onClick={handleRetrain}
            className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 disabled:opacity-60 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <RefreshCw className={`w-4 h-4 ${retraining ? 'animate-spin' : ''}`} />
            {retraining ? 'Retraining Pipeline...' : 'Retrain All Models'}
          </button>
        </div>

        <div className="mt-5 grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-5 gap-4">
          <label className="block text-xs">
            <span className="text-slate-600 font-medium">Selection Objective</span>
            <select
              value={selectionMetric}
              onChange={(e) =>
                setSelectionMetric(e.target.value as 'net_profit' | 'auc_roc' | 'pr_auc')
              }
              className="mt-1.5 w-full px-3 py-2 text-sm border border-slate-300 rounded-md bg-white text-slate-900"
            >
              <option value="net_profit">Max Net Profit Lift</option>
              <option value="auc_roc">Max AUC-ROC</option>
              <option value="pr_auc">Max PR-AUC</option>
            </select>
          </label>
          <label className="block text-xs">
            <span className="text-slate-600 font-medium">CV Folds</span>
            <select
              value={cvFolds}
              onChange={(e) => setCvFolds(Number(e.target.value))}
              className="mt-1.5 w-full px-3 py-2 text-sm border border-slate-300 rounded-md bg-white text-slate-900 font-mono"
            >
              <option value={3}>3 folds</option>
              <option value={4}>4 folds</option>
              <option value={5}>5 folds</option>
            </select>
          </label>
          <label className="block text-xs">
            <span className="text-slate-600 font-medium">Retention Offer Cost ($)</span>
            <input
              type="number"
              min={5}
              max={500}
              value={offerCost}
              onChange={(e) => setOfferCost(Number(e.target.value) || 0)}
              className="mt-1.5 w-full px-3 py-2 text-sm border border-slate-300 rounded-md bg-white text-slate-900 font-mono tabular-nums"
            />
          </label>
          <label className="block text-xs">
            <span className="text-slate-600 font-medium">Expected Save Rate (%)</span>
            <input
              type="number"
              min={5}
              max={95}
              value={saveRatePct}
              onChange={(e) => setSaveRatePct(Number(e.target.value) || 0)}
              className="mt-1.5 w-full px-3 py-2 text-sm border border-slate-300 rounded-md bg-white text-slate-900 font-mono tabular-nums"
            />
          </label>
          <label className="block text-xs">
            <span className="text-slate-600 font-medium">Annual Customer LTV ($)</span>
            <input
              type="number"
              min={100}
              max={5000}
              value={annualLtv}
              onChange={(e) => setAnnualLtv(Number(e.target.value) || 0)}
              className="mt-1.5 w-full px-3 py-2 text-sm border border-slate-300 rounded-md bg-white text-slate-900 font-mono tabular-nums"
            />
          </label>
        </div>
      </div>
    </div>
  );
}
