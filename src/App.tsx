import React, { useMemo, useState } from 'react';
import {
  BarChart3,
  Compass,
  Download,
  FileCode2,
  Menu,
  Rocket,
  Ship,
  X,
} from 'lucide-react';
import { PROJECT_FILES, TITANIC_CSV_RAW } from './data/projectFiles';
import { TitanicRandomForestEngine } from './ml/randomForest';
import { PredictionView } from './components/PredictionView';
import { InsightsView } from './components/InsightsView';
import { ProjectFilesView, downloadTextFile } from './components/ProjectFilesView';
import { DeploymentView } from './components/DeploymentView';

type ActiveTab = 'predict' | 'insights' | 'files' | 'deploy';

const NAV_ITEMS: Array<{
  id: ActiveTab;
  label: string;
  icon: React.ComponentType<{ className?: string }>;
}> = [
  { id: 'predict', label: 'Prediction Studio', icon: Compass },
  { id: 'insights', label: 'Dataset & Model', icon: BarChart3 },
  { id: 'files', label: 'Project Files', icon: FileCode2 },
  { id: 'deploy', label: 'Deployment Guide', icon: Rocket },
];

export default function App() {
  const [activeTab, setActiveTab] = useState<ActiveTab>('predict');
  const [mobileNavOpen, setMobileNavOpen] = useState(false);

  // Train real Random Forest Classifier on the 891-row Titanic CSV once
  const engine = useMemo(() => new TitanicRandomForestEngine(TITANIC_CSV_RAW), []);

  const currentNav = NAV_ITEMS.find((item) => item.id === activeTab) ?? NAV_ITEMS[0];

  const handleDownloadAppPy = () => {
    const appFile = PROJECT_FILES.find((f) => f.id === 'app-py');
    if (appFile) {
      downloadTextFile('app.py', appFile.content);
    }
  };

  return (
    <div className="min-h-screen flex bg-slate-50 text-slate-900">
      {/* Desktop Navy Sidebar (260px) */}
      <aside className="hidden lg:flex lg:w-[260px] lg:flex-col lg:fixed lg:inset-y-0 bg-[#0F2744] text-slate-100 border-r border-[#1E3A5F]">
        <div className="h-16 px-6 flex items-center gap-2.5 border-b border-white/10">
          <Ship className="w-5 h-5 text-white shrink-0" />
          <span className="text-base font-bold tracking-tight text-white whitespace-nowrap">
            Titanic ML Studio
          </span>
        </div>

        <nav className="flex-1 px-3 py-5 space-y-1">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                type="button"
                onClick={() => setActiveTab(item.id)}
                className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-sm font-medium transition-colors whitespace-nowrap cursor-pointer ${
                  active
                    ? 'bg-white/15 text-white'
                    : 'text-slate-300 hover:bg-white/10 hover:text-white'
                }`}
              >
                <Icon className="w-4 h-4 shrink-0" />
                <span>{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-5 border-t border-white/10 space-y-2.5 text-xs text-slate-300">
          <p className="font-semibold text-white">Model Schema</p>
          <div className="space-y-1 font-mono text-[11px] text-slate-300">
            <div>1. Pclass (1, 2, 3)</div>
            <div>2. Sex (0=F, 1=M)</div>
            <div>3. Age (Years)</div>
            <div>4. Fare (£ GBP)</div>
          </div>
          <p className="pt-2 text-[11px] text-slate-400">
            Scikit-learn Random Forest · Joblib · Streamlit
          </p>
        </div>
      </aside>

      {/* Mobile Drawer Overlay */}
      {mobileNavOpen && (
        <div className="fixed inset-0 z-50 lg:hidden flex">
          <div
            className="fixed inset-0 bg-slate-900/50"
            onClick={() => setMobileNavOpen(false)}
          />
          <aside className="relative w-64 max-w-[80vw] bg-[#0F2744] text-white flex flex-col h-full z-10">
            <div className="h-16 px-5 flex items-center justify-between border-b border-white/10">
              <span className="font-bold text-base">Titanic ML Studio</span>
              <button
                type="button"
                aria-label="Close navigation"
                onClick={() => setMobileNavOpen(false)}
                className="p-1.5 rounded-lg text-slate-300 hover:text-white"
              >
                <X className="w-5 h-5" />
              </button>
            </div>
            <nav className="flex-1 px-3 py-4 space-y-1">
              {NAV_ITEMS.map((item) => {
                const Icon = item.icon;
                const active = activeTab === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    onClick={() => {
                      setActiveTab(item.id);
                      setMobileNavOpen(false);
                    }}
                    className={`w-full flex items-center gap-3 px-3.5 py-2.5 rounded-lg text-sm font-medium ${
                      active ? 'bg-white/15 text-white' : 'text-slate-300 hover:bg-white/10'
                    }`}
                  >
                    <Icon className="w-4 h-4 shrink-0" />
                    <span>{item.label}</span>
                  </button>
                );
              })}
            </nav>
          </aside>
        </div>
      )}

      {/* Main Content Shell */}
      <div className="flex-1 lg:pl-[260px] flex flex-col min-w-0">
        {/* Clean Top Header Bar */}
        <header className="sticky top-0 z-30 h-16 bg-white border-b border-slate-200 px-4 sm:px-8 flex items-center justify-between gap-4">
          <div className="flex items-center gap-3 min-w-0">
            <button
              type="button"
              aria-label="Open navigation"
              onClick={() => setMobileNavOpen(true)}
              className="lg:hidden p-2 -ml-2 rounded-lg text-slate-600 hover:bg-slate-100"
            >
              <Menu className="w-5 h-5" />
            </button>
            <div className="flex items-center gap-2 text-sm min-w-0">
              <span className="text-slate-400 hidden sm:inline whitespace-nowrap">
                ml-prediction-app
              </span>
              <span className="text-slate-300 hidden sm:inline">/</span>
              <span className="font-semibold text-[#0F2744] truncate">
                {currentNav.label}
              </span>
            </div>
          </div>

          <div className="flex items-center gap-3 shrink-0">
            <button
              type="button"
              onClick={handleDownloadAppPy}
              className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-[#0F2744] hover:bg-[#1E3A5F] text-white text-xs font-semibold transition-colors whitespace-nowrap shrink-0 cursor-pointer"
            >
              <Download className="w-3.5 h-3.5" />
              Download app.py
            </button>
          </div>
        </header>

        {/* Main Workspace Viewport */}
        <main className="flex-1 p-4 sm:p-8 max-w-[1200px] w-full mx-auto">
          {activeTab === 'predict' && (
            <PredictionView
              metrics={engine.metrics}
              onPredict={(input) => engine.predict(input)}
              validateInput={(input) => engine.validateInput(input)}
            />
          )}
          {activeTab === 'insights' && (
            <InsightsView
              metrics={engine.metrics}
              featureImportances={engine.featureImportances}
              cohortStats={engine.cohortStats}
              rows={engine.rows}
            />
          )}
          {activeTab === 'files' && <ProjectFilesView />}
          {activeTab === 'deploy' && <DeploymentView />}
        </main>
      </div>
    </div>
  );
}
