import { useEffect, useState } from 'react';
import {
  Activity,
  BarChart3,
  BookOpen,
  Code2,
  Database,
  Menu,
  PlayCircle,
  X,
} from 'lucide-react';
import { ApiDocsView } from './components/ApiDocsView.tsx';
import { DataFeaturesView } from './components/DataFeaturesView.tsx';
import { ModelsTuningView } from './components/ModelsTuningView.tsx';
import { OverviewView } from './components/OverviewView.tsx';
import { PredictApiView } from './components/PredictApiView.tsx';
import { PythonCodeView } from './components/PythonCodeView.tsx';
import type { ModelKey, PipelineSummary } from './ml/types.ts';

type TabKey = 'overview' | 'data' | 'models' | 'predict' | 'docs' | 'python';

const NAV_ITEMS: Array<{
  key: TabKey;
  label: string;
  icon: typeof Activity;
}> = [
  { key: 'overview', label: 'Overview', icon: BarChart3 },
  { key: 'data', label: 'Data & Features', icon: Database },
  { key: 'models', label: 'Models & Tuning', icon: Activity },
  { key: 'predict', label: 'Predict API', icon: PlayCircle },
  { key: 'docs', label: 'API Docs', icon: BookOpen },
  { key: 'python', label: 'FastAPI Code', icon: Code2 },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<TabKey>('overview');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);
  const [summary, setSummary] = useState<PipelineSummary | null>(null);
  const [selectedModelKey, setSelectedModelKey] = useState<ModelKey>('logistic_regression');
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const load = async () => {
      try {
        const res = await fetch('/api/pipeline/summary');
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        const data = (await res.json()) as PipelineSummary;
        setSummary(data);
        setSelectedModelKey(data.selectedModelKey);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Failed to load pipeline summary.');
      }
    };
    void load();
  }, []);

  const activeNavLabel = NAV_ITEMS.find((n) => n.key === activeTab)?.label ?? 'Overview';

  const handleNavigate = (tab: string) => {
    setActiveTab(tab as TabKey);
    setMobileNavOpen(false);
    window.scrollTo({ top: 0, behavior: 'smooth' });
  };

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900">
      {/* Desktop Sidebar */}
      <aside className="hidden lg:flex lg:flex-col lg:w-60 lg:fixed lg:inset-y-0 bg-white border-r border-slate-200 z-30">
        <div className="h-16 px-6 flex items-center border-b border-slate-200">
          <button
            type="button"
            onClick={() => handleNavigate('overview')}
            className="text-lg font-semibold tracking-tight text-slate-900 font-display whitespace-nowrap cursor-pointer"
          >
            ChurnLens
          </button>
        </div>

        <nav className="flex-1 px-3 py-4 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.key;
            return (
              <button
                key={item.key}
                type="button"
                onClick={() => handleNavigate(item.key)}
                className={`w-full flex items-center gap-3 px-3 py-2.5 text-sm font-medium rounded-md transition-colors whitespace-nowrap cursor-pointer ${
                  active
                    ? 'bg-blue-50 text-blue-800'
                    : 'text-slate-600 hover:bg-slate-100 hover:text-slate-900'
                }`}
              >
                <Icon className={`w-4 h-4 shrink-0 ${active ? 'text-blue-700' : 'text-slate-400'}`} />
                {item.label}
              </button>
            );
          })}
        </nav>

        {summary && (
          <div className="p-4 border-t border-slate-200 text-xs text-slate-500 space-y-1">
            <div className="font-medium text-slate-700 truncate">
              {summary.selectedModelName}
            </div>
            <div className="font-mono tabular-nums">
              AUC {summary.models.find((m) => m.isSelected)?.testAucRoc.toFixed(3)} ·{' '}
              τ {summary.models.find((m) => m.isSelected)?.optimalThreshold.toFixed(2)}
            </div>
          </div>
        )}
      </aside>

      {/* Mobile Drawer */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/40"
            onClick={() => setMobileNavOpen(false)}
          />
          <aside className="relative w-64 max-w-[80vw] bg-white h-full border-r border-slate-200 flex flex-col">
            <div className="h-14 px-5 flex items-center justify-between border-b border-slate-200">
              <span className="text-base font-semibold text-slate-900 font-display">
                ChurnLens
              </span>
              <button
                type="button"
                aria-label="Close navigation"
                onClick={() => setMobileNavOpen(false)}
                className="p-1 text-slate-500 hover:text-slate-900 cursor-pointer"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="flex-1 p-3 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.key;
                return (
                  <button
                    key={item.key}
                    type="button"
                    onClick={() => handleNavigate(item.key)}
                    className={`w-full flex items-center gap-3 px-3 py-2.5 text-sm font-medium rounded-md cursor-pointer ${
                      active
                        ? 'bg-blue-50 text-blue-800'
                        : 'text-slate-600 hover:bg-slate-100'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    {item.label}
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content Area */}
      <div className="flex-1 lg:pl-60 flex flex-col min-w-0">
        {/* Clean Top Breadcrumb Header */}
        <header className="sticky top-0 z-20 h-14 lg:h-16 bg-white border-b border-slate-200 px-4 sm:px-8 flex items-center justify-between gap-8">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              aria-label="Open navigation"
              onClick={() => setMobileNavOpen(true)}
              className="lg:hidden p-1.5 -ml-1.5 text-slate-600 hover:text-slate-900 cursor-pointer"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0 whitespace-nowrap truncate">
              <span className="text-slate-500 hidden sm:inline">Churn Pipeline</span>
              <span className="text-slate-300 hidden sm:inline">/</span>
              <span className="font-medium text-slate-900 truncate">{activeNavLabel}</span>
            </div>
          </div>

          <button
            type="button"
            onClick={() => handleNavigate('predict')}
            className="px-4 py-2 text-xs font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 transition-colors whitespace-nowrap shrink-0 cursor-pointer"
          >
            Score Customer
          </button>
        </header>

        <main className="flex-1 px-4 sm:px-8 py-8 max-w-[1280px] w-full mx-auto">
          {error ? (
            <div className="p-6 bg-red-50 border border-red-200 rounded-md text-sm text-red-800">
              Unable to load ML pipeline: {error}
            </div>
          ) : !summary ? (
            <div className="space-y-6">
              <div className="h-24 bg-white border border-slate-200 rounded-md animate-pulse" />
              <div className="grid grid-cols-2 lg:grid-cols-4 gap-4">
                <div className="h-24 bg-white border border-slate-200 rounded-md animate-pulse" />
                <div className="h-24 bg-white border border-slate-200 rounded-md animate-pulse" />
                <div className="h-24 bg-white border border-slate-200 rounded-md animate-pulse" />
                <div className="h-24 bg-white border border-slate-200 rounded-md animate-pulse" />
              </div>
              <div className="h-72 bg-white border border-slate-200 rounded-md animate-pulse" />
            </div>
          ) : (
            <>
              {activeTab === 'overview' && (
                <OverviewView
                  summary={summary}
                  onNavigate={handleNavigate}
                  onSelectModel={setSelectedModelKey}
                />
              )}
              {activeTab === 'data' && (
                <DataFeaturesView
                  summary={summary}
                  onDatasetUploaded={(next) => {
                    setSummary(next);
                    setSelectedModelKey(next.selectedModelKey);
                  }}
                />
              )}
              {activeTab === 'models' && (
                <ModelsTuningView
                  summary={summary}
                  selectedModelKey={selectedModelKey}
                  onSelectModelKey={setSelectedModelKey}
                  onRetrained={(next) => setSummary(next)}
                />
              )}
              {activeTab === 'predict' && <PredictApiView summary={summary} />}
              {activeTab === 'docs' && <ApiDocsView />}
              {activeTab === 'python' && <PythonCodeView />}
            </>
          )}
        </main>
      </div>
    </div>
  );
}
