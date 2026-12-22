import { useState } from 'react';
import { Check, Copy, Download, FileCode2 } from 'lucide-react';
import { getPythonFastApiBundle } from '../ml/pythonBundle.ts';

export function PythonCodeView() {
  const files = getPythonFastApiBundle();
  const [selectedPath, setSelectedPath] = useState(files[2]?.path ?? files[0].path);
  const [copied, setCopied] = useState(false);

  const activeFile = files.find((f) => f.path === selectedPath) ?? files[0];

  const handleCopy = () => {
    void navigator.clipboard.writeText(activeFile.content);
    setCopied(true);
    setTimeout(() => setCopied(false), 1600);
  };

  const handleDownloadSingle = () => {
    const blob = new Blob([activeFile.content], { type: 'text/plain;charset=utf-8' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = activeFile.path;
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="space-y-8">
      <div className="flex flex-col lg:flex-row lg:items-end lg:justify-between gap-4 pb-6 border-b border-slate-200">
        <div>
          <p className="text-xs font-medium text-slate-500">
            Python 3.11 · Scikit-learn 1.5 · FastAPI · Pydantic v2 · Docker
          </p>
          <h1 className="text-2xl font-semibold tracking-tight text-slate-900 mt-1">
            Python, Scikit-learn & FastAPI Bundle
          </h1>
          <p className="text-sm text-slate-600 mt-1 max-w-2xl">
            Complete production-ready Python repository mirroring this exact pipeline, bundled with the raw training dataset CSV inside <span className="font-mono text-slate-800">data/telco_churn_raw.csv</span> so you can run <span className="font-mono text-slate-800">train_pipeline.py</span> and <span className="font-mono text-slate-800">uvicorn</span> locally.
          </p>
        </div>

        <a
          href="/api/python-bundle/download.zip"
          className="inline-flex items-center gap-2 px-4 py-2 text-sm font-medium text-white bg-blue-700 rounded-md hover:bg-blue-800 whitespace-nowrap shrink-0"
        >
          <Download className="w-4 h-4" />
          Download Project (.zip)
        </a>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 bg-white border border-slate-200 rounded-md overflow-hidden">
        {/* File sidebar */}
        <div className="xl:col-span-3 border-b xl:border-b-0 xl:border-r border-slate-200 bg-slate-50/70">
          <div className="px-4 py-3 text-xs font-semibold text-slate-600 border-b border-slate-200">
            churn_prediction_fastapi/
          </div>
          <div className="divide-y divide-slate-200/70">
            {files.map((f) => {
              const active = f.path === activeFile.path;
              return (
                <button
                  key={f.path}
                  type="button"
                  onClick={() => setSelectedPath(f.path)}
                  className={`w-full text-left px-4 py-3 flex items-center gap-2.5 text-xs transition-colors cursor-pointer ${
                    active
                      ? 'bg-white text-blue-700 font-medium'
                      : 'text-slate-700 hover:bg-white/60'
                  }`}
                >
                  <FileCode2 className="w-3.5 h-3.5 shrink-0 opacity-70" />
                  <span className="font-mono truncate">{f.path}</span>
                </button>
              );
            })}
          </div>
        </div>

        {/* Code viewer */}
        <div className="xl:col-span-9 flex flex-col min-w-0">
          <div className="px-5 py-3 border-b border-slate-200 flex flex-wrap items-center justify-between gap-3">
            <div className="min-w-0">
              <div className="font-mono text-sm font-medium text-slate-900">
                {activeFile.path}
              </div>
              <div className="text-xs text-slate-500 mt-0.5 truncate">
                {activeFile.description}
              </div>
            </div>
            <div className="flex items-center gap-2 shrink-0">
              <button
                type="button"
                onClick={handleCopy}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 border border-slate-300 rounded-md hover:bg-slate-50 cursor-pointer"
              >
                {copied ? <Check className="w-3.5 h-3.5 text-emerald-600" /> : <Copy className="w-3.5 h-3.5" />}
                {copied ? 'Copied' : 'Copy'}
              </button>
              <button
                type="button"
                onClick={handleDownloadSingle}
                className="inline-flex items-center gap-1.5 px-3 py-1.5 text-xs font-medium text-slate-700 border border-slate-300 rounded-md hover:bg-slate-50 cursor-pointer"
              >
                <Download className="w-3.5 h-3.5" />
                Save File
              </button>
            </div>
          </div>

          <pre className="p-5 text-xs font-mono leading-relaxed text-slate-100 bg-slate-900 overflow-x-auto max-h-[580px]">
            <code>{activeFile.content}</code>
          </pre>
        </div>
      </div>

      {/* Local run instructions */}
      <div className="bg-white border border-slate-200 rounded-md p-6">
        <h2 className="text-base font-semibold text-slate-900">
          Run Locally with Python & FastAPI
        </h2>
        <pre className="mt-3 p-4 text-xs font-mono bg-slate-50 border border-slate-200 rounded-md text-slate-800 overflow-x-auto">
{`unzip churn_prediction_fastapi.zip && cd churn_prediction_fastapi
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python train_pipeline.py --data data/telco_churn_raw.csv --output artifacts/
uvicorn app:app --host 0.0.0.0 --port 8000
# Open http://localhost:8000/docs for interactive FastAPI Swagger UI`}
        </pre>
      </div>
    </div>
  );
}
