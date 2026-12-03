import React, { useState } from 'react';
import { Check, Copy, ExternalLink, Terminal } from 'lucide-react';

interface CommandStep {
  id: string;
  stepNumber: string;
  title: string;
  description: string;
  commands: string;
}

const DEPLOYMENT_STEPS: CommandStep[] = [
  {
    id: 'folders',
    stepNumber: '01.',
    title: 'Initialize Project Directory Structure',
    description:
      'Create the required folders and navigate into the application workspace.',
    commands: `mkdir -p ml-prediction-app/data ml-prediction-app/assets
cd ml-prediction-app`,
  },
  {
    id: 'env',
    stepNumber: '02.',
    title: 'Create Virtual Environment & Install Dependencies',
    description:
      'Isolate Python 3.10+ dependencies and install Streamlit, Pandas, Scikit-learn, Joblib, and Matplotlib.',
    commands: `python -m venv .venv
source .venv/bin/activate   # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt`,
  },
  {
    id: 'train',
    stepNumber: '03.',
    title: 'Train the ML Model & Generate model.joblib',
    description:
      'Runs data cleaning, median imputation, stratified 80/20 split, RandomForestClassifier training, and saves model.joblib.',
    commands: `python train_model.py`,
  },
  {
    id: 'run',
    stepNumber: '04.',
    title: 'Run the Streamlit Web App Locally',
    description:
      'Launches the interactive dashboard at http://localhost:8501 for local desktop and mobile verification.',
    commands: `streamlit run app.py`,
  },
  {
    id: 'github',
    stepNumber: '05.',
    title: 'Push Project to GitHub',
    description:
      'Commit all source code, requirements.txt, data/titanic.csv, assets/dashboard.png, and model.joblib to your repository.',
    commands: `git init
git add .
git commit -m "feat: Titanic survival prediction Streamlit ML web app"
git branch -M main
git remote add origin https://github.com/<your-username>/ml-prediction-app.git
git push -u origin main`,
  },
];

export const DeploymentView: React.FC = () => {
  const [copiedId, setCopiedId] = useState<string | null>(null);
  const [completedSteps, setCompletedSteps] = useState<Record<string, boolean>>({});

  const copyBlock = async (id: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedId(id);
      window.setTimeout(() => setCopiedId(null), 1800);
    } catch {
      // Ignore clipboard failure
    }
  };

  const toggleStep = (id: string) => {
    setCompletedSteps((prev) => ({ ...prev, [id]: !prev[id] }));
  };

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-200 pb-5">
        <h1 className="text-2xl font-bold tracking-tight text-[#0F2744] sm:text-3xl">
          Local Training & Streamlit Cloud Deployment
        </h1>
        <p className="mt-1.5 text-sm text-slate-600 max-w-2xl">
          Follow these reproducible steps to train <code className="font-mono text-xs">model.joblib</code>,
          verify the Streamlit app locally, push to GitHub, and publish a public URL on Streamlit Community Cloud.
        </p>
      </div>

      {/* Interactive Command Steps */}
      <div className="space-y-4">
        {DEPLOYMENT_STEPS.map((step) => {
          const isDone = Boolean(completedSteps[step.id]);
          return (
            <section
              key={step.id}
              className="bg-white border border-slate-200 rounded-xl p-5 space-y-3"
            >
              <div className="flex flex-col gap-2 sm:flex-row sm:items-center sm:justify-between">
                <div className="flex items-start gap-3">
                  <input
                    type="checkbox"
                    aria-label={`Mark ${step.title} complete`}
                    checked={isDone}
                    onChange={() => toggleStep(step.id)}
                    className="mt-1 w-4 h-4 accent-[#0F2744] cursor-pointer"
                  />
                  <div>
                    <h2
                      className={`text-base font-semibold ${
                        isDone ? 'line-through text-slate-400' : 'text-[#0F2744]'
                      }`}
                    >
                      {step.stepNumber} {step.title}
                    </h2>
                    <p className="text-xs text-slate-500 mt-0.5">{step.description}</p>
                  </div>
                </div>

                <button
                  type="button"
                  onClick={() => copyBlock(step.id, step.commands)}
                  className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg border border-slate-300 bg-white hover:bg-slate-50 text-xs font-medium text-slate-700 transition-colors self-start sm:self-auto whitespace-nowrap shrink-0"
                >
                  {copiedId === step.id ? (
                    <>
                      <Check className="w-3.5 h-3.5 text-emerald-700" />
                      Copied
                    </>
                  ) : (
                    <>
                      <Copy className="w-3.5 h-3.5" />
                      Copy Commands
                    </>
                  )}
                </button>
              </div>

              <div className="rounded-lg bg-[#0F2744] text-slate-100 p-4 font-mono text-xs overflow-x-auto flex items-start gap-3">
                <Terminal className="w-4 h-4 text-slate-400 shrink-0 mt-0.5" />
                <pre className="leading-relaxed">{step.commands}</pre>
              </div>
            </section>
          );
        })}
      </div>

      {/* Streamlit Community Cloud & Testing Guide */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
          <div className="flex items-center justify-between gap-2">
            <h2 className="text-base font-semibold text-[#0F2744]">
              06. Streamlit Community Cloud Setup
            </h2>
            <a
              href="https://share.streamlit.io"
              target="_blank"
              rel="noreferrer"
              className="inline-flex items-center gap-1 text-xs font-medium text-[#0F2744] hover:underline whitespace-nowrap"
            >
              share.streamlit.io
              <ExternalLink className="w-3.5 h-3.5" />
            </a>
          </div>
          <ol className="space-y-2 text-sm text-slate-700 list-decimal list-inside leading-relaxed">
            <li>Sign in to Streamlit Community Cloud with your GitHub account.</li>
            <li>
              Click <strong>New app</strong> and select your{' '}
              <code className="font-mono text-xs bg-slate-100 px-1 py-0.5 rounded">
                ml-prediction-app
              </code>{' '}
              repository.
            </li>
            <li>
              Set Branch to <code className="font-mono text-xs bg-slate-100 px-1 py-0.5 rounded">main</code>{' '}
              and Main file path to{' '}
              <code className="font-mono text-xs bg-slate-100 px-1 py-0.5 rounded">app.py</code>.
            </li>
            <li>
              Click <strong>Deploy</strong>. Your public URL will be generated at{' '}
              <code className="font-mono text-xs bg-slate-100 px-1 py-0.5 rounded">
                https://&lt;your-app-name&gt;.streamlit.app
              </code>.
            </li>
          </ol>
        </section>

        <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-3">
          <h2 className="text-base font-semibold text-[#0F2744]">
            07. Desktop & Mobile Verification
          </h2>
          <ul className="space-y-2 text-sm text-slate-700 list-disc list-inside leading-relaxed">
            <li>
              <strong>Desktop (1440px):</strong> Confirm sidebar navigation, two-column form and
              results layout, metric cards, and Matplotlib bar chart clarity.
            </li>
            <li>
              <strong>Mobile (390px):</strong> Open the public <code className="font-mono text-xs">.streamlit.app</code>{' '}
              URL on a smartphone or DevTools mobile emulator to verify stacked columns and
              touch-friendly sliders.
            </li>
            <li>
              <strong>Error Handling Check:</strong> Temporarily rename <code className="font-mono text-xs">model.joblib</code>{' '}
              locally to confirm the friendly missing-model banner displays without a Python traceback.
            </li>
          </ul>
        </section>
      </div>
    </div>
  );
};
