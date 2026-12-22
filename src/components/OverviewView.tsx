import { useMemo } from 'react';
import {
  CartesianGrid,
  Legend,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { ArrowRight } from 'lucide-react';
import type { ModelKey, PipelineSummary } from '../ml/types.ts';

const MODEL_COLORS: Record<ModelKey, string> = {
  logistic_regression: '#1d4ed8',
  random_forest: '#0f766e',
  gradient_boosting: '#b45309',
  gaussian_nb: '#64748b',
};

interface OverviewViewProps {
  summary: PipelineSummary;
  onNavigate: (tab: string) => void;
  onSelectModel: (key: ModelKey) => void;
}

export function OverviewView({
  summary,
  onNavigate,
  onSelectModel,
}: OverviewViewProps) {
  const champion = useMemo(
    () => summary.models.find((m) => m.isSelected) ?? summary.models[0],
    [summary]
  );

  // Merge ROC curves onto a common grid of FPR ticks for crisp Recharts hover tooltips
  const rocSeriesData = useMemo(() => {
    const grid: Array<Record<string, number>> = [];
    for (let i = 0; i <= 50; i++) {
      const fpr = Number((i / 50).toFixed(2));
      const row: Record<string, number> = { fpr, baseline: fpr };
      for (const m of summary.models) {
        row[m.key] = interpolateCurve(m.rocCurve, fpr);
      }
      grid.push(row);
    }
    return grid;
  }, [summary.models]);

  // Merge PR curves onto a common grid of Recall ticks
  const prSeriesData = useMemo(() => {
    const baselinePrevalence = Number((summary.dataset.churnRate / 100).toFixed(3));
    const grid: Array<Record<string, number>> = [];
    for (let i = 0; i <= 50; i++) {
      const recall = Number((i / 50).toFixed(2));
      const row: Record<string, number> = { recall, baseline: baselinePrevalence };
      for (const m of summary.models) {
        row[m.key] = interpolateCurve(m.prCurve, recall);
      }
      grid.push(row);
    }
    return grid;
  }, [summary.models, summary.dataset.churnRate]);

  const calibrationData = useMemo(() => {
    return champion.calibration.map((b) => ({
      bin: b.meanPredicted,
      observed: b.observedRate,
      ideal: b.meanPredicted,
      count: b.count,
    }));
  }, [champion]);

  const sortedModels = useMemo(
    () => [...summary.models].sort((a, b) => b.optimalMetrics.profitLift - a.optimalMetrics.profitLift),
    [summary.models]
  );

  return (
    <div className="space-y-8">
      {/* Editorial Brief */}
      <div className="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-6 pb-6 border-b border-slate-200">
        <div className="max-w-3xl space-y-2">
          <p className="text-xs font-medium text-slate-500">
            {summary.dataset.sourceName} · {summary.config.cvFolds}-fold stratified CV ·{' '}
            {summary.dataset.encodedFeatureCount} encoded features
          </p>
          <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-slate-900">
            Customer Churn Prediction Pipeline
          </h1>
          <p className="text-sm leading-relaxed text-slate-600">
            {summary.selectionReason}
          </p>
        </div>
        <div className="flex items-center gap-3 shrink-0">
          <button
            type="button"
            onClick={() => onNavigate('predict')}
            className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Test Prediction API
            <ArrowRight className="w-4 h-4" />
          </button>
          <button
            type="button"
            onClick={() => onNavigate('python')}
            className="inline-flex items-center px-4 py-2 text-sm font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            FastAPI Code
          </button>
        </div>
      </div>

      {/* 4-column KPI strip */}
      <div className="grid grid-cols-2 lg:grid-cols-4 border border-slate-200 bg-white rounded-md divide-y lg:divide-y-0 lg:divide-x divide-slate-200">
        <div className="p-5">
          <div className="text-xs font-medium text-slate-500">Deployed Model</div>
          <div className="mt-2 text-lg font-semibold text-slate-900 truncate">
            {champion.name}
          </div>
          <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
            {champion.family} · τ = {champion.optimalThreshold.toFixed(2)}
          </div>
        </div>
        <div className="p-5">
          <div className="text-xs font-medium text-slate-500">Holdout AUC-ROC</div>
          <div className="mt-2 text-2xl font-semibold text-slate-900 font-mono tabular-nums">
            {champion.testAucRoc.toFixed(3)}
          </div>
          <div className="mt-1 text-xs text-slate-500 font-mono tabular-nums">
            CV {champion.cvMeanAuc.toFixed(3)} ± {champion.cvStdAuc.toFixed(3)}
          </div>
        </div>
        <div className="p-5">
          <div className="text-xs font-medium text-slate-500">Holdout PR-AUC</div>
          <div className="mt-2 text-2xl font-semibold text-slate-900 font-mono tabular-nums">
            {champion.testPrAuc.toFixed(3)}
          </div>
          <div className="mt-1 text-xs text-slate-500 tabular-nums">
            vs {summary.dataset.churnRate.toFixed(1)}% base churn rate
          </div>
        </div>
        <div className="p-5">
          <div className="text-xs font-medium text-slate-500">Expected Profit Lift</div>
          <div className="mt-2 text-2xl font-semibold text-emerald-700 font-mono tabular-nums">
            +${champion.optimalMetrics.profitLift.toLocaleString()}
          </div>
          <div className="mt-1 text-xs text-slate-500 tabular-nums">
            on {summary.dataset.testRows} holdout accounts
          </div>
        </div>
      </div>

      {/* ROC & PR Curves */}
      <div className="grid grid-cols-1 xl:grid-cols-2 gap-6 items-stretch">
        <div className="bg-white border border-slate-200 rounded-md p-6 flex flex-col">
          <div className="flex items-start justify-between gap-4 mb-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                ROC Curve Comparison
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                True Positive Rate vs. False Positive Rate on holdout split (n={summary.dataset.testRows})
              </p>
            </div>
            <span className="text-xs font-mono text-slate-500 tabular-nums shrink-0">
              Best {champion.testAucRoc.toFixed(3)}
            </span>
          </div>
          <div className="h-[290px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={rocSeriesData} margin={{ top: 8, right: 16, left: -12, bottom: 8 }}>
                <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 3" />
                <XAxis
                  dataKey="fpr"
                  type="number"
                  domain={[0, 1]}
                  tickCount={6}
                  tick={{ fontSize: 11, fill: '#64748b' }}
                  label={{ value: 'False Positive Rate', position: 'insideBottom', offset: -4, fontSize: 11, fill: '#64748b' }}
                />
                <YAxis
                  type="number"
                  domain={[0, 1]}
                  tickCount={6}
                  tick={{ fontSize: 11, fill: '#64748b' }}
                />
                <Tooltip
                  formatter={(value) => Number(value).toFixed(3)}
                  labelFormatter={(v) => `FPR: ${Number(v).toFixed(2)}`}
                  contentStyle={{
                    borderRadius: '6px',
                    border: '1px solid #e2e8f0',
                    fontSize: '12px',
                    boxShadow: '0 2px 8px rgba(15,23,42,0.06)',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '8px' }} />
                <Line
                  type="monotone"
                  dataKey="baseline"
                  name="Random"
                  stroke="#cbd5e1"
                  strokeDasharray="4 4"
                  dot={false}
                  strokeWidth={1.5}
                  isAnimationActive={false}
                />
                {summary.models.map((m) => (
                  <Line
                    key={m.key}
                    type="monotone"
                    dataKey={m.key}
                    name={m.name}
                    stroke={MODEL_COLORS[m.key]}
                    dot={false}
                    strokeWidth={m.isSelected ? 2.6 : 1.6}
                    strokeOpacity={m.isSelected ? 1 : 0.72}
                    isAnimationActive={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-6 flex flex-col">
          <div className="flex items-start justify-between gap-4 mb-4">
            <div>
              <h2 className="text-base font-semibold text-slate-900">
                Precision-Recall Curve
              </h2>
              <p className="text-xs text-slate-500 mt-0.5">
                Critical for imbalanced churn cohorts ({summary.dataset.churnRate}% positive class)
              </p>
            </div>
            <span className="text-xs font-mono text-slate-500 tabular-nums shrink-0">
              Best {champion.testPrAuc.toFixed(3)}
            </span>
          </div>
          <div className="h-[290px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={prSeriesData} margin={{ top: 8, right: 16, left: -12, bottom: 8 }}>
                <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 3" />
                <XAxis
                  dataKey="recall"
                  type="number"
                  domain={[0, 1]}
                  tickCount={6}
                  tick={{ fontSize: 11, fill: '#64748b' }}
                  label={{ value: 'Recall (Churners Caught)', position: 'insideBottom', offset: -4, fontSize: 11, fill: '#64748b' }}
                />
                <YAxis
                  type="number"
                  domain={[0, 1]}
                  tickCount={6}
                  tick={{ fontSize: 11, fill: '#64748b' }}
                />
                <Tooltip
                  formatter={(value) => Number(value).toFixed(3)}
                  labelFormatter={(v) => `Recall: ${Number(v).toFixed(2)}`}
                  contentStyle={{
                    borderRadius: '6px',
                    border: '1px solid #e2e8f0',
                    fontSize: '12px',
                    boxShadow: '0 2px 8px rgba(15,23,42,0.06)',
                  }}
                />
                <Legend wrapperStyle={{ fontSize: '11px', paddingTop: '8px' }} />
                <ReferenceLine
                  y={summary.dataset.churnRate / 100}
                  stroke="#cbd5e1"
                  strokeDasharray="4 4"
                  label={{ value: 'Base Rate', position: 'insideTopRight', fontSize: 10, fill: '#64748b' }}
                />
                {summary.models.map((m) => (
                  <Line
                    key={m.key}
                    type="monotone"
                    dataKey={m.key}
                    name={m.name}
                    stroke={MODEL_COLORS[m.key]}
                    dot={false}
                    strokeWidth={m.isSelected ? 2.6 : 1.6}
                    strokeOpacity={m.isSelected ? 1 : 0.72}
                    isAnimationActive={false}
                  />
                ))}
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>
      </div>

      {/* Model Leaderboard Table */}
      <div className="bg-white border border-slate-200 rounded-md overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-4">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Cross-Validated Model Comparison
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Click any row to inspect its CV hyperparameter trials, confusion matrix, and threshold trade-off.
            </p>
          </div>
          <span className="text-xs text-slate-500 tabular-nums">
            Offer ${summary.config.business.retentionOfferCost} · Save {(summary.config.business.saveRate * 100).toFixed(0)}% · LTV ${summary.config.business.annualCustomerLtv}
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-600">
                <th className="text-left px-6 py-3">Model</th>
                <th className="text-left px-4 py-3">Tuned Hyperparameters</th>
                <th className="text-right px-4 py-3">CV AUC</th>
                <th className="text-right px-4 py-3">Test AUC</th>
                <th className="text-right px-4 py-3">PR-AUC</th>
                <th className="text-right px-4 py-3">F1 (Opt τ)</th>
                <th className="text-right px-4 py-3">Brier</th>
                <th className="text-right px-6 py-3">Profit Lift</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {sortedModels.map((m) => (
                <tr
                  key={m.key}
                  onClick={() => {
                    onSelectModel(m.key);
                    onNavigate('models');
                  }}
                  className={`cursor-pointer transition-colors hover:bg-slate-50 ${
                    m.isSelected ? 'bg-blue-50/40' : 'bg-white'
                  }`}
                >
                  <td className="px-6 py-3.5">
                    <div className="font-medium text-slate-900">
                      {m.name}
                      {m.isSelected && (
                        <span className="ml-2 text-xs font-normal text-blue-700">
                          (Deployed)
                        </span>
                      )}
                    </div>
                    <div className="text-xs text-slate-500">{m.family}</div>
                  </td>
                  <td className="px-4 py-3.5 font-mono text-xs text-slate-600 whitespace-nowrap">
                    {m.bestParamsLabel}
                  </td>
                  <td className="px-4 py-3.5 text-right font-mono tabular-nums text-slate-700">
                    {m.cvMeanAuc.toFixed(3)}
                    <span className="text-xs text-slate-400"> ±{m.cvStdAuc.toFixed(2)}</span>
                  </td>
                  <td className="px-4 py-3.5 text-right font-mono tabular-nums font-medium text-slate-900">
                    {m.testAucRoc.toFixed(3)}
                  </td>
                  <td className="px-4 py-3.5 text-right font-mono tabular-nums text-slate-700">
                    {m.testPrAuc.toFixed(3)}
                  </td>
                  <td className="px-4 py-3.5 text-right font-mono tabular-nums text-slate-700">
                    {m.optimalMetrics.f1.toFixed(3)}
                  </td>
                  <td className="px-4 py-3.5 text-right font-mono tabular-nums text-slate-600">
                    {m.brierScore.toFixed(3)}
                  </td>
                  <td className="px-6 py-3.5 text-right font-mono tabular-nums font-semibold text-emerald-700">
                    +${m.optimalMetrics.profitLift.toLocaleString()}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Bottom split: Probability Calibration + Retention Strategy */}
      <div className="grid grid-cols-1 xl:grid-cols-5 gap-6 items-stretch">
        <div className="xl:col-span-3 bg-white border border-slate-200 rounded-md p-6">
          <div className="mb-4">
            <h2 className="text-base font-semibold text-slate-900">
              Probability Calibration ({champion.name})
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Mean predicted probability vs. actual observed churn rate · Brier Score {champion.brierScore.toFixed(3)} · Log Loss {champion.logLoss.toFixed(3)}
            </p>
          </div>
          <div className="h-[240px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <LineChart data={calibrationData} margin={{ top: 8, right: 16, left: -12, bottom: 8 }}>
                <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 3" />
                <XAxis
                  dataKey="bin"
                  type="number"
                  domain={[0, 1]}
                  tickCount={6}
                  tick={{ fontSize: 11, fill: '#64748b' }}
                  label={{ value: 'Mean Predicted Probability', position: 'insideBottom', offset: -4, fontSize: 11, fill: '#64748b' }}
                />
                <YAxis
                  type="number"
                  domain={[0, 1]}
                  tickCount={6}
                  tick={{ fontSize: 11, fill: '#64748b' }}
                />
                <Tooltip
                  formatter={(value) => `${(Number(value) * 100).toFixed(1)}%`}
                  contentStyle={{ borderRadius: '6px', border: '1px solid #e2e8f0', fontSize: '12px' }}
                />
                <Line
                  type="linear"
                  dataKey="ideal"
                  name="Perfect Calibration"
                  stroke="#cbd5e1"
                  strokeDasharray="4 4"
                  dot={false}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="observed"
                  name={champion.name}
                  stroke="#1d4ed8"
                  strokeWidth={2.2}
                  dot={{ r: 3.5, fill: '#1d4ed8' }}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="xl:col-span-2 bg-white border border-slate-200 rounded-md p-6 flex flex-col justify-between">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Pipeline Verification Summary
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              End-to-end artifacts validated during run {summary.runId}
            </p>
            <dl className="mt-5 divide-y divide-slate-200 text-sm">
              <div className="py-2.5 flex items-center justify-between">
                <dt className="text-slate-600">Missing cells imputed</dt>
                <dd className="font-mono tabular-nums text-slate-900">
                  {summary.dataset.totalMissingCells} cells
                </dd>
              </div>
              <div className="py-2.5 flex items-center justify-between">
                <dt className="text-slate-600">Engineered features</dt>
                <dd className="font-mono tabular-nums text-slate-900">
                  {summary.dataset.engineeredFeatureCount} new features
                </dd>
              </div>
              <div className="py-2.5 flex items-center justify-between">
                <dt className="text-slate-600">Train / Holdout split</dt>
                <dd className="font-mono tabular-nums text-slate-900">
                  {summary.dataset.trainRows} / {summary.dataset.testRows}
                </dd>
              </div>
              <div className="py-2.5 flex items-center justify-between">
                <dt className="text-slate-600">Targeted at optimal τ</dt>
                <dd className="font-mono tabular-nums text-slate-900">
                  {champion.optimalMetrics.customersTargeted} accounts
                </dd>
              </div>
              <div className="py-2.5 flex items-center justify-between">
                <dt className="text-slate-600">Est. churners retained</dt>
                <dd className="font-mono tabular-nums text-emerald-700 font-medium">
                  {champion.optimalMetrics.customersSaved.toFixed(1)} saved
                </dd>
              </div>
              <div className="py-2.5 flex items-center justify-between">
                <dt className="text-slate-600">Training runtime</dt>
                <dd className="font-mono tabular-nums text-slate-900">
                  {(summary.durationMs / 1000).toFixed(2)} s
                </dd>
              </div>
            </dl>
          </div>
          <div className="mt-5 pt-4 border-t border-slate-200 flex items-center justify-between text-xs">
            <span className="text-slate-500">REST API active at /api/predict</span>
            <button
              type="button"
              onClick={() => onNavigate('data')}
              className="font-medium text-blue-700 hover:text-blue-800 cursor-pointer"
            >
              Inspect Data & Features →
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}

function interpolateCurve(
  points: Array<{ x: number; y: number }>,
  targetX: number
): number {
  if (points.length === 0) return 0;
  if (targetX <= points[0].x) return points[0].y;
  for (let i = 1; i < points.length; i++) {
    if (targetX <= points[i].x) {
      const prev = points[i - 1];
      const curr = points[i];
      const span = curr.x - prev.x;
      if (span <= 1e-9) return curr.y;
      const t = (targetX - prev.x) / span;
      return Number((prev.y + t * (curr.y - prev.y)).toFixed(4));
    }
  }
  return points[points.length - 1].y;
}
