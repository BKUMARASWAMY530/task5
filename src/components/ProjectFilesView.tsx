import React, { useState } from 'react';
import { Check, Copy, Download, FileCode2, FolderTree, Image as ImageIcon } from 'lucide-react';
import { PROJECT_FILES, type ProjectFileDescriptor } from '../data/projectFiles';

const DASHBOARD_IMAGE_PATH = '/src/assets/images/titanic_dashboard_preview_1796303022337.jpg';

export function downloadTextFile(filename: string, content: string) {
  const blob = new Blob([content], { type: 'text/plain;charset=utf-8' });
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  URL.revokeObjectURL(url);
}

export const ProjectFilesView: React.FC = () => {
  const [selectedId, setSelectedId] = useState<string>('app-py');
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [imgFailed, setImgFailed] = useState<boolean>(false);

  const selectedFile: ProjectFileDescriptor | undefined = PROJECT_FILES.find(
    (f) => f.id === selectedId
  );

  const handleCopy = async (file: ProjectFileDescriptor) => {
    try {
      await navigator.clipboard.writeText(file.content);
      setCopiedId(file.id);
      window.setTimeout(() => setCopiedId(null), 1800);
    } catch {
      // Fallback ignored if clipboard permissions are restricted
    }
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-200 pb-5">
        <h1 className="text-2xl font-bold tracking-tight text-[#0F2744] sm:text-3xl">
          Python & Streamlit Source Files
        </h1>
        <p className="mt-1.5 text-sm text-slate-600 max-w-2xl">
          Inspect, copy, or download every deliverable file inside{' '}
          <code className="font-mono text-xs bg-slate-100 px-1.5 py-0.5 rounded">
            ml-prediction-app/
          </code>{' '}
          ready for local execution and Streamlit Community Cloud deployment.
        </p>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-12 gap-6 items-start">
        {/* Left File Tree */}
        <aside className="lg:col-span-4 bg-white border border-slate-200 rounded-xl p-4 space-y-3">
          <div className="flex items-center gap-2 text-xs font-semibold text-[#0F2744] px-2 pt-1">
            <FolderTree className="w-4 h-4" />
            <span>ml-prediction-app/</span>
          </div>

          <nav className="space-y-1">
            {PROJECT_FILES.map((file) => {
              const shortName = file.path.replace('ml-prediction-app/', '');
              const active = selectedId === file.id;
              return (
                <button
                  key={file.id}
                  type="button"
                  onClick={() => setSelectedId(file.id)}
                  className={`w-full flex items-center justify-between gap-2 px-3 py-2.5 rounded-lg text-left text-xs font-mono transition-colors ${
                    active
                      ? 'bg-[#0F2744] text-white font-semibold'
                      : 'text-slate-700 hover:bg-slate-100'
                  }`}
                >
                  <span className="inline-flex items-center gap-2 truncate">
                    <FileCode2 className="w-3.5 h-3.5 shrink-0" />
                    <span className="truncate">{shortName}</span>
                  </span>
                </button>
              );
            })}

            <button
              type="button"
              onClick={() => setSelectedId('dashboard-png')}
              className={`w-full flex items-center justify-between gap-2 px-3 py-2.5 rounded-lg text-left text-xs font-mono transition-colors ${
                selectedId === 'dashboard-png'
                  ? 'bg-[#0F2744] text-white font-semibold'
                  : 'text-slate-700 hover:bg-slate-100'
              }`}
            >
              <span className="inline-flex items-center gap-2 truncate">
                <ImageIcon className="w-3.5 h-3.5 shrink-0" />
                <span className="truncate">assets/dashboard.png</span>
              </span>
            </button>
          </nav>

          <div className="pt-3 border-t border-slate-100 px-2 text-xs text-slate-500 leading-relaxed">
            Run <code className="font-mono text-slate-700">python train_model.py</code> locally
            to generate <code className="font-mono text-slate-700">model.joblib</code> before
            pushing to GitHub.
          </div>
        </aside>

        {/* Right File Viewer */}
        <section className="lg:col-span-8 bg-white border border-slate-200 rounded-xl overflow-hidden">
          {selectedId === 'dashboard-png' ? (
            <div>
              <div className="px-5 py-4 border-b border-slate-200 flex items-center justify-between gap-4">
                <div>
                  <h2 className="text-sm font-semibold font-mono text-[#0F2744]">
                    ml-prediction-app/assets/dashboard.png
                  </h2>
                  <p className="text-xs text-slate-500 mt-0.5">
                    Dashboard screenshot asset referenced in README.md
                  </p>
                </div>
              </div>
              <div className="p-6 bg-slate-50">
                {imgFailed ? (
                  <div className="aspect-video rounded-lg border border-slate-200 bg-gradient-to-br from-slate-100 to-slate-200 flex flex-col items-center justify-center p-6 text-center">
                    <ImageIcon className="w-8 h-8 text-[#0F2744] mb-2" />
                    <p className="text-sm font-semibold text-[#0F2744]">
                      Titanic ML Dashboard Preview
                    </p>
                    <p className="text-xs text-slate-500 mt-1">
                      Asset saved at ml-prediction-app/assets/dashboard.png
                    </p>
                  </div>
                ) : (
                  <img
                    src={DASHBOARD_IMAGE_PATH}
                    alt="Titanic Survival ML Streamlit Dashboard Preview"
                    referrerPolicy="no-referrer"
                    onError={() => setImgFailed(true)}
                    className="w-full rounded-lg border border-slate-200 object-cover"
                  />
                )}
              </div>
            </div>
          ) : selectedFile ? (
            <div>
              <div className="px-5 py-4 border-b border-slate-200 flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
                <div className="min-w-0">
                  <h2 className="text-sm font-semibold font-mono text-[#0F2744] truncate">
                    {selectedFile.path}
                  </h2>
                  <p className="text-xs text-slate-500 mt-0.5">
                    {selectedFile.description}
                  </p>
                </div>
                <div className="flex items-center gap-2 shrink-0">
                  <button
                    type="button"
                    onClick={() => handleCopy(selectedFile)}
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-xs font-medium text-slate-700 transition-colors whitespace-nowrap"
                  >
                    {copiedId === selectedFile.id ? (
                      <>
                        <Check className="w-3.5 h-3.5 text-emerald-700" />
                        Copied
                      </>
                    ) : (
                      <>
                        <Copy className="w-3.5 h-3.5" />
                        Copy
                      </>
                    )}
                  </button>
                  <button
                    type="button"
                    onClick={() =>
                      downloadTextFile(
                        selectedFile.path.split('/').pop() || 'file.txt',
                        selectedFile.content
                      )
                    }
                    className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-[#0F2744] hover:bg-[#1E3A5F] text-white text-xs font-medium transition-colors whitespace-nowrap"
                  >
                    <Download className="w-3.5 h-3.5" />
                    Download
                  </button>
                </div>
              </div>
              <pre className="p-5 text-xs font-mono leading-relaxed text-slate-800 bg-slate-50 overflow-x-auto max-h-[580px]">
                <code>
                  {selectedFile.id === 'titanic-csv'
                    ? selectedFile.content.split('\n').slice(0, 60).join('\n') +
                      `\n\n# ... (${selectedFile.content.split('\n').length - 1} total rows in titanic.csv)`
                    : selectedFile.content}
                </code>
              </pre>
            </div>
          ) : null}
        </section>
      </div>
    </div>
  );
};
