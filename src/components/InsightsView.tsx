import React, { useMemo, useState } from 'react';
import { Search } from 'lucide-react';
import type {
  CohortStat,
  FeatureImportanceItem,
  ModelMetrics,
  TitanicPassengerRow,
} from '../ml/randomForest';

interface InsightsViewProps {
  metrics: ModelMetrics;
  featureImportances: FeatureImportanceItem[];
  cohortStats: CohortStat[];
  rows: TitanicPassengerRow[];
}

export const InsightsView: React.FC<InsightsViewProps> = ({
  metrics,
  featureImportances,
  cohortStats,
  rows,
}) => {
  const [searchQuery, setSearchQuery] = useState('');
  const [survivalFilter, setSurvivalFilter] = useState<'all' | 'survived' | 'deceased'>('all');
  const [classFilter, setClassFilter] = useState<'all' | '1' | '2' | '3'>('all');

  const filteredRows = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return rows
      .filter((row) => {
        if (survivalFilter === 'survived' && row.survived !== 1) return false;
        if (survivalFilter === 'deceased' && row.survived !== 0) return false;
        if (classFilter !== 'all' && row.pclass !== Number(classFilter)) return false;
        if (q && !row.name.toLowerCase().includes(q)) return false;
        return true;
      })
      .slice(0, 40);
  }, [rows, searchQuery, survivalFilter, classFilter]);

  const [[tn, fp], [fn, tp]] = metrics.confusionMatrix;

  return (
    <div className="space-y-6">
      <div className="border-b border-slate-200 pb-5">
        <h1 className="text-2xl font-bold tracking-tight text-[#0F2744] sm:text-3xl">
          Dataset & Model Performance Insights
        </h1>
        <p className="mt-1.5 text-sm text-slate-600 max-w-2xl">
          Real evaluation metrics computed on the 20% stratified holdout set ({metrics.testSamples}{' '}
          passengers) and manifest exploration across all {metrics.totalSamples} Titanic records.
        </p>
      </div>

      {/* Model Evaluation KPI Strip */}
      <div className="grid grid-cols-2 sm:grid-cols-5 gap-3">
        <div className="bg-white border border-slate-200 rounded-xl p-4">
          <p className="text-xs text-slate-500">Test Accuracy</p>
          <p className="mt-1 text-2xl font-bold font-mono text-[#0F2744] tabular-nums">
            {(metrics.accuracy * 100).toFixed(1)}%
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-4">
          <p className="text-xs text-slate-500">Precision</p>
          <p className="mt-1 text-2xl font-bold font-mono text-[#0F2744] tabular-nums">
            {(metrics.precision * 100).toFixed(1)}%
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-4">
          <p className="text-xs text-slate-500">Recall</p>
          <p className="mt-1 text-2xl font-bold font-mono text-[#0F2744] tabular-nums">
            {(metrics.recall * 100).toFixed(1)}%
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-4">
          <p className="text-xs text-slate-500">F1-Score</p>
          <p className="mt-1 text-2xl font-bold font-mono text-[#0F2744] tabular-nums">
            {(metrics.f1Score * 100).toFixed(1)}%
          </p>
        </div>
        <div className="bg-white border border-slate-200 rounded-xl p-4 col-span-2 sm:col-span-1">
          <p className="text-xs text-slate-500">ROC-AUC</p>
          <p className="mt-1 text-2xl font-bold font-mono text-[#0F2744] tabular-nums">
            {metrics.rocAuc.toFixed(3)}
          </p>
        </div>
      </div>

      {/* Feature Importances & Confusion Matrix */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <div>
            <h2 className="text-base font-semibold text-[#0F2744]">
              Gini Feature Importances
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Relative contribution of each feature across the 80-tree ensemble
            </p>
          </div>
          <div className="space-y-3.5 pt-1">
            {featureImportances.map((item) => {
              const pct = item.importance * 100;
              return (
                <div key={item.feature} className="space-y-1">
                  <div className="flex justify-between text-xs font-medium">
                    <span className="text-slate-800">{item.label}</span>
                    <span className="font-mono text-[#0F2744] tabular-nums">
                      {pct.toFixed(1)}%
                    </span>
                  </div>
                  <div className="h-3 w-full bg-slate-100 rounded-full overflow-hidden">
                    <div
                      className="h-full bg-[#0F2744] rounded-full"
                      style={{ width: `${Math.max(3, pct)}%` }}
                    />
                  </div>
                </div>
              );
            })}
          </div>
          <div className="pt-3 border-t border-slate-100 text-xs text-slate-500 flex flex-wrap gap-x-4 gap-y-1">
            <span>
              Imputed Age Median:{' '}
              <strong className="font-mono text-slate-700 tabular-nums">
                {metrics.ageMedian.toFixed(1)} yrs
              </strong>
            </span>
            <span>
              Imputed Fare Median:{' '}
              <strong className="font-mono text-slate-700 tabular-nums">
                £{metrics.fareMedian.toFixed(2)}
              </strong>
            </span>
          </div>
        </section>

        <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
          <div>
            <h2 className="text-base font-semibold text-[#0F2744]">
              Holdout Confusion Matrix
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Predicted vs. actual outcomes on {metrics.testSamples} test passengers
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-sm border-collapse">
              <thead>
                <tr className="border-b border-slate-200 text-xs text-slate-500">
                  <th className="py-2.5 px-3 text-left font-medium">Actual \ Predicted</th>
                  <th className="py-2.5 px-3 text-right font-medium">Did Not Survive (0)</th>
                  <th className="py-2.5 px-3 text-right font-medium">Survived (1)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-100">
                <tr>
                  <td className="py-3.5 px-3 font-medium text-slate-800">
                    Actual: Did Not Survive (0)
                  </td>
                  <td className="py-3.5 px-3 text-right font-mono font-semibold text-[#0F2744] bg-slate-50/70 tabular-nums">
                    {tn}
                  </td>
                  <td className="py-3.5 px-3 text-right font-mono text-slate-600 tabular-nums">
                    {fp}
                  </td>
                </tr>
                <tr>
                  <td className="py-3.5 px-3 font-medium text-slate-800">
                    Actual: Survived (1)
                  </td>
                  <td className="py-3.5 px-3 text-right font-mono text-slate-600 tabular-nums">
                    {fn}
                  </td>
                  <td className="py-3.5 px-3 text-right font-mono font-semibold text-emerald-700 bg-emerald-50/50 tabular-nums">
                    {tp}
                  </td>
                </tr>
              </tbody>
            </table>
          </div>
        </section>
      </div>

      {/* Cohort Survival Rates */}
      <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
        <div>
          <h2 className="text-base font-semibold text-[#0F2744]">
            Historical Survival Rates by Class & Gender
          </h2>
          <p className="text-xs text-slate-500 mt-0.5">
            Computed directly from all {metrics.totalSamples} passengers in titanic.csv
          </p>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-3 gap-4">
          {cohortStats.map((cohort) => (
            <div
              key={cohort.label}
              className="p-3.5 rounded-lg border border-slate-200 space-y-2"
            >
              <div className="flex items-center justify-between text-xs">
                <span className="font-semibold text-slate-800">{cohort.label}</span>
                <span className="font-mono font-semibold text-[#0F2744] tabular-nums">
                  {(cohort.rate * 100).toFixed(1)}%
                </span>
              </div>
              <div className="h-2 w-full bg-slate-100 rounded-full overflow-hidden">
                <div
                  className="h-full bg-[#0F2744] rounded-full"
                  style={{ width: `${Math.max(3, cohort.rate * 100)}%` }}
                />
              </div>
              <p className="text-xs text-slate-500 tabular-nums">
                {cohort.survived} survived of {cohort.total} passengers
              </p>
            </div>
          ))}
        </div>
      </section>

      {/* Searchable Passenger Manifest Explorer */}
      <section className="bg-white border border-slate-200 rounded-xl p-6 space-y-4">
        <div className="flex flex-col gap-3 sm:flex-row sm:items-center sm:justify-between">
          <div>
            <h2 className="text-base font-semibold text-[#0F2744]">
              Titanic Passenger Manifest Explorer
            </h2>
            <p className="text-xs text-slate-500 mt-0.5">
              Showing up to 40 matching records from data/titanic.csv
            </p>
          </div>
          <div className="flex flex-wrap items-center gap-2">
            <div className="relative">
              <Search className="w-4 h-4 text-slate-400 absolute left-3 top-1/2 -translate-y-1/2 pointer-events-none" />
              <input
                type="text"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                placeholder="Search passenger name..."
                className="h-9 pl-9 pr-3 text-xs border border-slate-300 rounded-lg bg-white text-slate-800 focus:outline-none focus:border-[#0F2744]"
              />
            </div>

            <div className="flex items-center gap-1 p-0.5 bg-slate-100 rounded-lg">
              {(['all', 'survived', 'deceased'] as const).map((status) => (
                <button
                  key={status}
                  type="button"
                  onClick={() => setSurvivalFilter(status)}
                  className={`px-2.5 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap ${
                    survivalFilter === status
                      ? 'bg-white text-[#0F2744] shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {status === 'all' ? 'All' : status === 'survived' ? 'Survived' : 'Did Not Survive'}
                </button>
              ))}
            </div>

            <select
              aria-label="Filter by class"
              value={classFilter}
              onChange={(e) =>
                setClassFilter(e.target.value as 'all' | '1' | '2' | '3')
              }
              className="h-9 px-2.5 text-xs border border-slate-300 rounded-lg bg-white text-slate-800 focus:outline-none focus:border-[#0F2744]"
            >
              <option value="all">All Classes</option>
              <option value="1">1st Class</option>
              <option value="2">2nd Class</option>
              <option value="3">3rd Class</option>
            </select>
          </div>
        </div>

        <div className="overflow-x-auto border border-slate-200 rounded-lg">
          <table className="w-full text-xs border-collapse">
            <thead className="bg-slate-50 border-b border-slate-200 text-slate-600">
              <tr>
                <th className="py-2.5 px-3 text-left font-semibold">ID</th>
                <th className="py-2.5 px-3 text-left font-semibold">Passenger Name</th>
                <th className="py-2.5 px-3 text-left font-semibold">Class</th>
                <th className="py-2.5 px-3 text-left font-semibold">Gender</th>
                <th className="py-2.5 px-3 text-right font-semibold">Age</th>
                <th className="py-2.5 px-3 text-right font-semibold">Fare (£)</th>
                <th className="py-2.5 px-3 text-right font-semibold">Outcome</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-100">
              {filteredRows.length === 0 ? (
                <tr>
                  <td colSpan={7} className="py-8 text-center text-slate-500">
                    No passenger records match the current filters.
                  </td>
                </tr>
              ) : (
                filteredRows.map((row) => (
                  <tr key={row.passengerId} className="hover:bg-slate-50/70">
                    <td className="py-2.5 px-3 font-mono text-slate-500 tabular-nums">
                      #{row.passengerId}
                    </td>
                    <td className="py-2.5 px-3 font-medium text-slate-900 max-w-xs truncate">
                      {row.name}
                    </td>
                    <td className="py-2.5 px-3 text-slate-700 tabular-nums">
                      {row.pclass === 1 ? '1st' : row.pclass === 2 ? '2nd' : '3rd'}
                    </td>
                    <td className="py-2.5 px-3 text-slate-700 capitalize">{row.sex}</td>
                    <td className="py-2.5 px-3 text-right font-mono text-slate-700 tabular-nums">
                      {row.age !== null ? row.age.toFixed(1) : '—'}
                    </td>
                    <td className="py-2.5 px-3 text-right font-mono text-slate-700 tabular-nums">
                      {row.fare !== null ? row.fare.toFixed(2) : '—'}
                    </td>
                    <td
                      className={`py-2.5 px-3 text-right font-medium ${
                        row.survived === 1 ? 'text-emerald-700' : 'text-slate-600'
                      }`}
                    >
                      {row.survived === 1 ? 'Survived' : 'Did Not Survive'}
                    </td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
