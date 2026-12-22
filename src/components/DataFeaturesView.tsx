import { useCallback, useEffect, useRef, useState } from 'react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { Download, Search, Upload } from 'lucide-react';
import type { PipelineSummary } from '../ml/types.ts';

interface DataFeaturesViewProps {
  summary: PipelineSummary;
  onDatasetUploaded: (nextSummary: PipelineSummary) => void;
}

interface SampleResponse {
  stage: 'raw' | 'processed';
  total: number;
  offset: number;
  limit: number;
  rows: Array<Record<string, unknown>>;
}

export function DataFeaturesView({
  summary,
  onDatasetUploaded,
}: DataFeaturesViewProps) {
  const [selectedFeatureIdx, setSelectedFeatureIdx] = useState(0);
  const [stage, setStage] = useState<'processed' | 'raw'>('processed');
  const [search, setSearch] = useState('');
  const [churnFilter, setChurnFilter] = useState<'all' | 'yes' | 'no'>('all');
  const [onlyImputed, setOnlyImputed] = useState(false);
  const [offset, setOffset] = useState(0);
  const [sample, setSample] = useState<SampleResponse | null>(null);
  const [loadingSample, setLoadingSample] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadNotice, setUploadNotice] = useState<{ type: 'ok' | 'err'; text: string } | null>(null);
  const fileRef = useRef<HTMLInputElement | null>(null);

  const pageSize = 15;
  const activeFeature = summary.dataset.engineeredStats[selectedFeatureIdx] ?? summary.dataset.engineeredStats[0];

  const fetchSample = useCallback(async () => {
    setLoadingSample(true);
    try {
      const qs = new URLSearchParams({
        stage,
        q: search,
        churn: churnFilter,
        imputed: onlyImputed ? 'true' : 'false',
        limit: String(pageSize),
        offset: String(offset),
      });
      const res = await fetch(`/api/dataset/sample?${qs.toString()}`);
      const json = (await res.json()) as SampleResponse;
      setSample(json);
    } finally {
      setLoadingSample(false);
    }
  }, [stage, search, churnFilter, onlyImputed, offset]);

  useEffect(() => {
    void fetchSample();
  }, [fetchSample, summary.runId]);

  const handleUpload = async (file: File) => {
    setUploading(true);
    setUploadNotice(null);
    try {
      const csv = await file.text();
      const res = await fetch('/api/dataset/upload', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ csv, filename: file.name }),
      });
      const json = await res.json();
      if (!res.ok) {
        setUploadNotice({ type: 'err', text: json.error || 'Upload failed.' });
      } else {
        onDatasetUploaded(json as PipelineSummary);
        setOffset(0);
        setUploadNotice({
          type: 'ok',
          text: `Retrained pipeline on ${file.name} (${(json as PipelineSummary).dataset.totalRows} rows).`,
        });
      }
    } catch {
      setUploadNotice({ type: 'err', text: 'Could not read or upload CSV file.' });
    } finally {
      setUploading(false);
      if (fileRef.current) fileRef.current.value = '';
    }
  };

  return (
    <div className="space-y-8">
      {/* Header */}
      <div className="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-4 pb-6 border-b border-slate-200">
        <div>
          <p className="text-xs font-medium text-slate-500">
            {summary.dataset.rawFeatureCount} raw columns · {summary.dataset.engineeredFeatureCount} engineered ·{' '}
            {summary.dataset.encodedFeatureCount} scaled/one-hot features
          </p>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 mt-1">
            Data Preprocessing & Feature Engineering
          </h1>
          <p className="text-sm text-slate-600 mt-1 max-w-2xl">
            Imputation medians, category encodings, and StandardScaler parameters are fit strictly on the training split ({summary.dataset.trainRows} rows) to eliminate data leakage.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2 shrink-0">
          <input
            ref={fileRef}
            type="file"
            accept=".csv,text/csv"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0];
              if (f) void handleUpload(f);
            }}
          />
          <button
            type="button"
            disabled={uploading}
            onClick={() => fileRef.current?.click()}
            className="inline-flex items-center gap-2 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 disabled:opacity-60 whitespace-nowrap shrink-0 cursor-pointer"
          >
            <Upload className="w-3.5 h-3.5" />
            {uploading ? 'Training...' : 'Upload CSV'}
          </button>
          <a
            href="/api/dataset/export?stage=raw"
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-slate-700 bg-white border border-slate-300 rounded-md hover:bg-slate-50 whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" />
            Raw CSV
          </a>
          <a
            href="/api/dataset/export?stage=processed"
            className="inline-flex items-center gap-1.5 px-3.5 py-2 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 whitespace-nowrap shrink-0"
          >
            <Download className="w-3.5 h-3.5" />
            Processed CSV
          </a>
        </div>
      </div>

      {uploadNotice && (
        <div
          className={`px-4 py-3 text-sm rounded-md border ${
            uploadNotice.type === 'ok'
              ? 'bg-emerald-50 border-emerald-200 text-emerald-800'
              : 'bg-red-50 border-red-200 text-red-800'
          }`}
        >
          {uploadNotice.text}
        </div>
      )}

      {/* Missing-value Imputation Audit */}
      <div className="bg-white border border-slate-200 rounded-md overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-semibold text-slate-900">
              Missing-Value Audit & Cleaning Report
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              {summary.dataset.totalMissingCells} missing cells across {summary.dataset.rowsWithMissing} records · {summary.dataset.duplicateIds} duplicate customer IDs removed
            </p>
          </div>
          <span className="text-xs font-mono text-slate-500 tabular-nums">
            {summary.dataset.retainedCount} retained / {summary.dataset.churnCount} churned
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-sm">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-600">
                <th className="text-left px-6 py-2.5">Column</th>
                <th className="text-right px-4 py-2.5">Missing</th>
                <th className="text-right px-4 py-2.5">Share</th>
                <th className="text-left px-4 py-2.5">Imputation Strategy</th>
                <th className="text-right px-6 py-2.5">Train Fill Value</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {summary.dataset.imputationStats.map((item) => (
                <tr key={item.column} className="hover:bg-slate-50">
                  <td className="px-6 py-3 font-mono text-xs font-medium text-slate-900">
                    {item.column}
                  </td>
                  <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-700">
                    {item.missingCount}
                  </td>
                  <td className="px-4 py-3 text-right font-mono tabular-nums text-slate-500">
                    {item.missingPct.toFixed(2)}%
                  </td>
                  <td className="px-4 py-3 text-slate-600 text-xs">{item.strategy}</td>
                  <td className="px-6 py-3 text-right font-mono text-xs text-slate-700">
                    {item.fillValue}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>

      {/* Engineered Features Showcase */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-6 items-stretch">
        <div className="xl:col-span-5 bg-white border border-slate-200 rounded-md overflow-hidden flex flex-col">
          <div className="px-6 py-4 border-b border-slate-200">
            <h2 className="text-base font-semibold text-slate-900">
              Engineered Features ({summary.dataset.engineeredStats.length})
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Select a feature to examine its formula and observed churn rate by bucket.
            </p>
          </div>
          <div className="divide-y divide-slate-200 flex-1">
            {summary.dataset.engineeredStats.map((feat, idx) => {
              const active = idx === selectedFeatureIdx;
              return (
                <button
                  key={feat.name}
                  type="button"
                  onClick={() => setSelectedFeatureIdx(idx)}
                  className={`w-full text-left px-6 py-4 transition-colors cursor-pointer ${
                    active ? 'bg-blue-50/60' : 'bg-white hover:bg-slate-50'
                  }`}
                >
                  <div className="flex items-center justify-between gap-2">
                    <span className={`text-sm font-semibold ${active ? 'text-blue-800' : 'text-slate-900'}`}>
                      {idx + 1}. {feat.label}
                    </span>
                    <span className="text-xs text-slate-500 font-mono">{feat.type}</span>
                  </div>
                  <div className="mt-1 font-mono text-xs text-slate-600 truncate">
                    {feat.name}
                  </div>
                </button>
              );
            })}
          </div>
        </div>

        <div className="xl:col-span-7 bg-white border border-slate-200 rounded-md p-6 flex flex-col justify-between">
          <div>
            <div className="flex items-baseline justify-between gap-4">
              <h3 className="text-lg font-semibold text-slate-900">
                {activeFeature.label}
              </h3>
              <span className="text-xs font-mono text-slate-500">
                {activeFeature.name}
              </span>
            </div>
            <p className="mt-2 text-sm text-slate-600 leading-relaxed">
              {activeFeature.rationale}
            </p>
            <div className="mt-4 px-3.5 py-2.5 bg-slate-50 border border-slate-200 rounded-md font-mono text-xs text-slate-800 overflow-x-auto">
              {activeFeature.formula}
            </div>

            <div className="mt-6 h-[240px] w-full">
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={activeFeature.distribution}
                  margin={{ top: 10, right: 12, left: -12, bottom: 8 }}
                >
                  <CartesianGrid stroke="#e2e8f0" strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="bucket" tick={{ fontSize: 11, fill: '#475569' }} />
                  <YAxis
                    tickFormatter={(v) => `${v}%`}
                    tick={{ fontSize: 11, fill: '#64748b' }}
                  />
                  <Tooltip
                    formatter={(value) => [`${Number(value).toFixed(1)}%`, 'Churn Rate']}
                    contentStyle={{ borderRadius: '6px', border: '1px solid #e2e8f0', fontSize: '12px' }}
                  />
                  <Bar dataKey="churnRate" radius={[4, 4, 0, 0]} maxBarSize={56} isAnimationActive={false}>
                    {activeFeature.distribution.map((d) => (
                      <Cell
                        key={d.bucket}
                        fill={
                          d.churnRate >= 40
                            ? '#dc2626'
                            : d.churnRate >= 25
                              ? '#d97706'
                              : '#1d4ed8'
                        }
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
            </div>
          </div>

          <div className="mt-4 pt-4 border-t border-slate-200 grid grid-cols-2 sm:grid-cols-4 gap-3 text-xs">
            {activeFeature.distribution.map((d) => (
              <div key={d.bucket}>
                <div className="text-slate-500">{d.bucket}</div>
                <div className="font-mono tabular-nums font-medium text-slate-900 mt-0.5">
                  {d.churnRate.toFixed(1)}% · n={d.total}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Scaling & One-Hot Summary */}
      <div className="grid grid-cols-1 xl:grid-cols-3 gap-6">
        <div className="xl:col-span-2 bg-white border border-slate-200 rounded-md overflow-hidden">
          <div className="px-6 py-4 border-b border-slate-200">
            <h2 className="text-base font-semibold text-slate-900">
              StandardScaler Parameters (Train Split)
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Zero-mean, unit-variance scaling computed solely on training rows: z = (x − μ) / σ
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm">
              <thead>
                <tr className="bg-slate-50 border-b border-slate-200 text-xs font-medium text-slate-600">
                  <th className="text-left px-6 py-2.5">Feature</th>
                  <th className="text-left px-4 py-2.5">Origin</th>
                  <th className="text-right px-4 py-2.5">Mean (μ)</th>
                  <th className="text-right px-4 py-2.5">Std (σ)</th>
                  <th className="text-right px-6 py-2.5">Range</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-200">
                {summary.dataset.scalerStats.map((s) => (
                  <tr key={s.feature} className="hover:bg-slate-50">
                    <td className="px-6 py-2.5 font-mono text-xs text-slate-900">{s.feature}</td>
                    <td className="px-4 py-2.5 text-xs text-slate-500">
                      {s.isEngineered ? 'Engineered' : 'Raw'}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-xs tabular-nums text-slate-700">
                      {s.mean.toFixed(2)}
                    </td>
                    <td className="px-4 py-2.5 text-right font-mono text-xs tabular-nums text-slate-700">
                      {s.std.toFixed(2)}
                    </td>
                    <td className="px-6 py-2.5 text-right font-mono text-xs tabular-nums text-slate-500">
                      {s.min} – {s.max}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>

        <div className="bg-white border border-slate-200 rounded-md p-6">
          <h2 className="text-base font-semibold text-slate-900">
            One-Hot Encoding Matrix
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            {summary.featureNames.length - summary.dataset.scalerStats.length} binary indicator columns expanded from{' '}
            {Object.keys(summary.oneHotCategories).length} categorical fields.
          </p>
          <div className="mt-4 space-y-3 max-h-[300px] overflow-y-auto pr-1">
            {Object.entries(summary.oneHotCategories).map(([col, vals]) => (
              <div key={col} className="pb-2.5 border-b border-slate-100 last:border-b-0">
                <div className="flex items-center justify-between text-xs">
                  <span className="font-mono font-medium text-slate-800">{col}</span>
                  <span className="text-slate-400 tabular-nums">{vals.length} cols</span>
                </div>
                <div className="mt-1 text-xs text-slate-500">
                  {vals.join(' · ')}
                </div>
              </div>
            ))}
          </div>
        </div>
      </div>

      {/* Live Dataset Explorer */}
      <div className="bg-white border border-slate-200 rounded-md overflow-hidden">
        <div className="px-6 py-4 border-b border-slate-200 flex flex-col lg:flex-row lg:items-center lg:justify-between gap-4">
          <div className="flex items-center gap-1 p-1 bg-slate-100 rounded-md w-fit">
            <button
              type="button"
              onClick={() => {
                setStage('processed');
                setOffset(0);
              }}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                stage === 'processed'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Cleaned & Engineered
            </button>
            <button
              type="button"
              onClick={() => {
                setStage('raw');
                setOffset(0);
              }}
              className={`px-3 py-1.5 text-xs font-medium rounded transition-colors whitespace-nowrap shrink-0 cursor-pointer ${
                stage === 'raw'
                  ? 'bg-white text-slate-900 shadow-xs'
                  : 'text-slate-600 hover:text-slate-900'
              }`}
            >
              Raw Input
            </button>
          </div>

          <div className="flex flex-wrap items-center gap-3">
            <div className="relative">
              <Search className="w-3.5 h-3.5 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2" />
              <input
                type="text"
                value={search}
                onChange={(e) => {
                  setSearch(e.target.value);
                  setOffset(0);
                }}
                placeholder="Search ID, contract, internet..."
                className="pl-8 pr-3 py-1.5 text-xs border border-slate-300 rounded-md bg-white text-slate-900 w-56"
              />
            </div>

            <select
              value={churnFilter}
              onChange={(e) => {
                setChurnFilter(e.target.value as 'all' | 'yes' | 'no');
                setOffset(0);
              }}
              className="px-2.5 py-1.5 text-xs border border-slate-300 rounded-md bg-white text-slate-700"
            >
              <option value="all">All Labels</option>
              <option value="yes">Churned Only</option>
              <option value="no">Retained Only</option>
            </select>

            <label className="inline-flex items-center gap-1.5 text-xs text-slate-600 cursor-pointer whitespace-nowrap">
              <input
                type="checkbox"
                checked={onlyImputed}
                onChange={(e) => {
                  setOnlyImputed(e.target.checked);
                  setOffset(0);
                }}
                className="accent-blue-700"
              />
              Missing / Imputed rows
            </label>
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-xs">
            <thead>
              <tr className="bg-slate-50 border-b border-slate-200 font-medium text-slate-600">
                <th className="text-left px-4 py-2.5 whitespace-nowrap">Customer ID</th>
                <th className="text-left px-3 py-2.5 whitespace-nowrap">Contract</th>
                <th className="text-left px-3 py-2.5 whitespace-nowrap">Internet</th>
                <th className="text-right px-3 py-2.5 whitespace-nowrap">Tenure</th>
                <th className="text-right px-3 py-2.5 whitespace-nowrap">Monthly</th>
                <th className="text-right px-3 py-2.5 whitespace-nowrap">Total</th>
                {stage === 'processed' && (
                  <>
                    <th className="text-left px-3 py-2.5 whitespace-nowrap">Cohort</th>
                    <th className="text-right px-3 py-2.5 whitespace-nowrap">Avg/Mo</th>
                    <th className="text-right px-3 py-2.5 whitespace-nowrap">Velocity</th>
                    <th className="text-right px-3 py-2.5 whitespace-nowrap">Add-ons</th>
                  </>
                )}
                <th className="text-right px-4 py-2.5 whitespace-nowrap">Churn</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {loadingSample && !sample ? (
                <tr>
                  <td colSpan={11} className="px-6 py-8 text-center text-slate-500">
                    Loading customer records...
                  </td>
                </tr>
              ) : sample && sample.rows.length === 0 ? (
                <tr>
                  <td colSpan={11} className="px-6 py-8 text-center text-slate-500">
                    No customer records match your current filters.
                  </td>
                </tr>
              ) : (
                sample?.rows.map((r) => {
                  const isChurn = r.Churn === 1 || r.Churn === 'Yes';
                  const imputedFields = Array.isArray(r.imputedFields) ? (r.imputedFields as string[]) : [];
                  return (
                    <tr key={String(r.customerID)} className="hover:bg-slate-50">
                      <td className="px-4 py-2.5 font-mono text-slate-900 whitespace-nowrap">
                        {String(r.customerID)}
                        {imputedFields.length > 0 && (
                          <span className="ml-1.5 text-[11px] text-amber-700 font-sans">
                            (imputed)
                          </span>
                        )}
                      </td>
                      <td className="px-3 py-2.5 text-slate-700 whitespace-nowrap">
                        {String(r.Contract)}
                      </td>
                      <td className="px-3 py-2.5 text-slate-700 whitespace-nowrap">
                        {String(r.InternetService)}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-700">
                        {r.tenure === null ? <span className="text-red-600">NULL</span> : `${r.tenure}m`}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-700">
                        {r.MonthlyCharges === null ? (
                          <span className="text-red-600">NULL</span>
                        ) : (
                          `$${Number(r.MonthlyCharges).toFixed(2)}`
                        )}
                      </td>
                      <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-700">
                        {r.TotalCharges === null ? (
                          <span className="text-red-600">NULL</span>
                        ) : (
                          `$${Number(r.TotalCharges).toFixed(0)}`
                        )}
                      </td>
                      {stage === 'processed' && (
                        <>
                          <td className="px-3 py-2.5 font-mono text-slate-600 whitespace-nowrap">
                            {String(r.tenure_group)}
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-700">
                            ${Number(r.avg_monthly_spend).toFixed(2)}
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-700">
                            {Number(r.spend_velocity_ratio).toFixed(2)}x
                          </td>
                          <td className="px-3 py-2.5 text-right font-mono tabular-nums text-slate-700">
                            {String(r.service_engagement_count)}
                          </td>
                        </>
                      )}
                      <td
                        className={`px-4 py-2.5 text-right font-medium whitespace-nowrap ${
                          isChurn ? 'text-red-700' : 'text-emerald-700'
                        }`}
                      >
                        {isChurn ? 'Yes' : 'No'}
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>

        <div className="px-6 py-3 border-t border-slate-200 flex items-center justify-between text-xs text-slate-600">
          <span className="tabular-nums">
            Showing {sample && sample.total > 0 ? offset + 1 : 0}–
            {sample ? Math.min(offset + pageSize, sample.total) : 0} of {sample?.total ?? 0} rows
          </span>
          <div className="flex items-center gap-2">
            <button
              type="button"
              disabled={offset === 0}
              onClick={() => setOffset((o) => Math.max(0, o - pageSize))}
              className="px-3 py-1 border border-slate-300 rounded hover:bg-slate-50 disabled:opacity-40 cursor-pointer"
            >
              Previous
            </button>
            <button
              type="button"
              disabled={!sample || offset + pageSize >= sample.total}
              onClick={() => setOffset((o) => o + pageSize)}
              className="px-3 py-1 border border-slate-300 rounded hover:bg-slate-50 disabled:opacity-40 cursor-pointer"
            >
              Next
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
