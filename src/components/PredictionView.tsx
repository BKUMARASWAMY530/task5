import React, { useState } from 'react';
import {
  AlertCircle,
  CheckCircle2,
  RotateCcw,
  Sparkles,
  TrendingUp,
} from 'lucide-react';
import type {
  ModelMetrics,
  PassengerInput,
  PredictionResult,
} from '../ml/randomForest';

interface PredictionViewProps {
  metrics: ModelMetrics;
  onPredict: (input: PassengerInput) => PredictionResult;
  validateInput: (input: PassengerInput) => string | null;
}

const PRESETS: Array<{ id: string; label: string; values: PassengerInput }> = [
  {
    id: 'first-female',
    label: '1st Class Woman',
    values: { pclass: 1, sex: 'Female', age: 38, fare: 71.5 },
  },
  {
    id: 'third-male',
    label: '3rd Class Man',
    values: { pclass: 3, sex: 'Male', age: 22, fare: 7.25 },
  },
  {
    id: 'second-child',
    label: '2nd Class Child',
    values: { pclass: 2, sex: 'Male', age: 6, fare: 26.0 },
  },
];

const DEFAULT_INPUT: PassengerInput = {
  pclass: 1,
  sex: 'Female',
  age: 29,
  fare: 52.0,
};

export const PredictionView: React.FC<PredictionViewProps> = ({
  metrics,
  onPredict,
  validateInput,
}) => {
  const [formInput, setFormInput] = useState<PassengerInput>(DEFAULT_INPUT);
  const [activePreset, setActivePreset] = useState<string>('custom');
  const [result, setResult] = useState<PredictionResult>(() =>
    onPredict(DEFAULT_INPUT)
  );
  const [validationError, setValidationError] = useState<string | null>(null);

  const runPrediction = (candidate: PassengerInput) => {
    const err = validateInput(candidate);
    if (err) {
      setValidationError(err);
      return;
    }
    try {
      const next = onPredict(candidate);
      setValidationError(null);
      setResult(next);
    } catch (e) {
      setValidationError(
        e instanceof Error ? e.message : 'Unable to compute survival prediction.'
      );
    }
  };

  const handleSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    runPrediction(formInput);
  };

  const handlePresetClick = (preset: (typeof PRESETS)[number]) => {
    setActivePreset(preset.id);
    setFormInput(preset.values);
    runPrediction(preset.values);
  };

  const handleReset = () => {
    setActivePreset('custom');
    setFormInput(DEFAULT_INPUT);
    runPrediction(DEFAULT_INPUT);
  };

  const isSurvived = result.predictedClass === 1;
  const survivalPct = result.survivalProbability * 100;
  const nonSurvivalPct = result.nonSurvivalProbability * 100;
  const historicalPct = result.cohortComparison.historicalSurvivalRate * 100;

  return (
    <div className="space-y-6">
      {/* Page Introduction */}
      <div className="flex flex-col gap-2 sm:flex-row sm:items-end sm:justify-between border-b border-slate-200 pb-5">
        <div>
          <h1 className="text-2xl font-bold tracking-tight text-[#0F2744] sm:text-3xl">
            Titanic Passenger Survival Predictor
          </h1>
          <p className="mt-1.5 text-sm text-slate-600 max-w-2xl">
            Adjust passenger class, gender, age, and ticket fare below to run live inference
            with an 80-tree Random Forest Classifier trained on the 891-passenger Titanic manifest.
          </p>
        </div>
        <div className="flex items-center gap-2 text-xs text-slate-500 shrink-0">
          <span>RandomForestClassifier</span>
          <span aria-hidden="true">·</span>
          <span className="font-mono tabular-nums">
            {metrics.trainSamples} train / {metrics.testSamples} test
          </span>
        </div>
      </div>

      {/* Main 2-Column Workspace Grid */}
      <div className="grid grid-cols-1 gap-6 lg:grid-cols-12 items-stretch">
        {/* Left Column: Input Form */}
        <section className="lg:col-span-5 bg-white border border-slate-200 rounded-xl p-6 flex flex-col justify-between">
          <form onSubmit={handleSubmit} className="space-y-6">
            <div className="flex items-center justify-between gap-4">
              <div>
                <h2 className="text-base font-semibold text-[#0F2744]">
                  Passenger Profile
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Configure input features or load a historical profile
                </p>
              </div>
              <button
                type="button"
                onClick={handleReset}
                className="inline-flex items-center gap-1.5 text-xs font-medium text-slate-600 hover:text-[#0F2744] px-2.5 py-1.5 rounded-lg hover:bg-slate-100 transition-colors whitespace-nowrap shrink-0"
              >
                <RotateCcw className="w-3.5 h-3.5" />
                Reset
              </button>
            </div>

            {/* Interactive Quick Presets */}
            <div className="space-y-1.5">
              <span className="block text-xs font-medium text-slate-600">
                Sample Profiles
              </span>
              <div className="grid grid-cols-3 gap-1.5 p-1 bg-slate-100 rounded-lg">
                {PRESETS.map((preset) => {
                  const isActive = activePreset === preset.id;
                  return (
                    <button
                      key={preset.id}
                      type="button"
                      onClick={() => handlePresetClick(preset)}
                      className={`px-2 py-2 text-xs font-medium rounded-md transition-colors truncate ${
                        isActive
                          ? 'bg-white text-[#0F2744] shadow-sm'
                          : 'text-slate-600 hover:text-slate-900'
                      }`}
                    >
                      {preset.label}
                    </button>
                  );
                })}
              </div>
            </div>

            {/* Passenger Class Dropdown */}
            <div className="space-y-1.5">
              <label
                htmlFor="pclass-select"
                className="block text-sm font-medium text-slate-800"
              >
                Passenger Class (Pclass)
              </label>
              <select
                id="pclass-select"
                value={formInput.pclass}
                onChange={(e) => {
                  setActivePreset('custom');
                  setFormInput((prev) => ({
                    ...prev,
                    pclass: Number(e.target.value) as 1 | 2 | 3,
                  }));
                }}
                className="w-full h-11 px-3.5 text-sm bg-white border border-slate-300 rounded-lg text-slate-900 focus:outline-none focus:ring-2 focus:ring-[#0F2744]/20 focus:border-[#0F2744]"
              >
                <option value={1}>1st Class — Upper Deck (Luxury Cabins)</option>
                <option value={2}>2nd Class — Middle Deck (Standard Cabins)</option>
                <option value={3}>3rd Class — Lower Deck (Steerage Berths)</option>
              </select>
            </div>

            {/* Gender Radio Buttons */}
            <fieldset className="space-y-2">
              <legend className="block text-sm font-medium text-slate-800">
                Gender (Sex)
              </legend>
              <div className="grid grid-cols-2 gap-3">
                {(['Female', 'Male'] as const).map((gender) => {
                  const selected = formInput.sex === gender;
                  return (
                    <label
                      key={gender}
                      className={`flex items-center justify-center gap-2.5 h-11 px-4 rounded-lg border text-sm font-medium cursor-pointer transition-colors ${
                        selected
                          ? 'border-[#0F2744] bg-[#0F2744]/5 text-[#0F2744]'
                          : 'border-slate-200 bg-white text-slate-700 hover:bg-slate-50'
                      }`}
                    >
                      <input
                        type="radio"
                        name="sex"
                        value={gender}
                        checked={selected}
                        onChange={() => {
                          setActivePreset('custom');
                          setFormInput((prev) => ({ ...prev, sex: gender }));
                        }}
                        className="accent-[#0F2744] w-4 h-4"
                      />
                      <span>{gender}</span>
                    </label>
                  );
                })}
              </div>
            </fieldset>

            {/* Age Slider */}
            <div className="space-y-2.5">
              <div className="flex items-center justify-between gap-4">
                <label
                  htmlFor="age-slider"
                  className="text-sm font-medium text-slate-800"
                >
                  Age (Years)
                </label>
                <span className="font-mono text-sm font-semibold text-[#0F2744] tabular-nums">
                  {formInput.age.toFixed(1)} yrs
                </span>
              </div>
              <input
                id="age-slider"
                type="range"
                min={0.5}
                max={80}
                step={0.5}
                value={formInput.age}
                onChange={(e) => {
                  setActivePreset('custom');
                  setFormInput((prev) => ({
                    ...prev,
                    age: Number.parseFloat(e.target.value),
                  }));
                }}
                className="w-full navy-slider"
              />
              <div className="flex justify-between text-xs text-slate-400 font-mono tabular-nums">
                <span>0.5 yrs</span>
                <span>40 yrs</span>
                <span>80 yrs</span>
              </div>
            </div>

            {/* Fare Slider */}
            <div className="space-y-2.5">
              <div className="flex items-center justify-between gap-4">
                <label
                  htmlFor="fare-slider"
                  className="text-sm font-medium text-slate-800"
                >
                  Ticket Fare (£ GBP)
                </label>
                <span className="font-mono text-sm font-semibold text-[#0F2744] tabular-nums">
                  £{formInput.fare.toFixed(2)}
                </span>
              </div>
              <input
                id="fare-slider"
                type="range"
                min={0}
                max={515}
                step={0.5}
                value={formInput.fare}
                onChange={(e) => {
                  setActivePreset('custom');
                  setFormInput((prev) => ({
                    ...prev,
                    fare: Number.parseFloat(e.target.value),
                  }));
                }}
                className="w-full navy-slider"
              />
              <div className="flex justify-between text-xs text-slate-400 font-mono tabular-nums">
                <span>£0.00</span>
                <span>£250.00</span>
                <span>£515.00</span>
              </div>
            </div>

            {validationError && (
              <div
                role="alert"
                className="flex items-start gap-2.5 p-3 rounded-lg bg-red-50 border border-red-200 text-xs text-red-800"
              >
                <AlertCircle className="w-4 h-4 shrink-0 mt-0.5 text-red-600" />
                <span>{validationError}</span>
              </div>
            )}

            <button
              type="submit"
              className="w-full h-12 px-5 inline-flex items-center justify-center gap-2 rounded-lg bg-[#0F2744] hover:bg-[#1E3A5F] text-white text-sm font-semibold transition-colors cursor-pointer whitespace-nowrap"
            >
              <Sparkles className="w-4 h-4" />
              Predict Survival
            </button>
          </form>

          {/* Exact Feature Order Indicator */}
          <div className="mt-6 pt-4 border-t border-slate-100 flex items-center justify-between text-xs text-slate-500">
            <span>Encoded Feature Vector</span>
            <code className="font-mono text-slate-700 tabular-nums">
              [{result.featureVectors.join(', ')}]
            </code>
          </div>
        </section>

        {/* Right Column: Prediction Results & Visualization */}
        <section className="lg:col-span-7 bg-white border border-slate-200 rounded-xl p-6 flex flex-col justify-between space-y-6">
          <div className="space-y-6">
            <div className="flex items-center justify-between gap-4">
              <div>
                <h2 className="text-base font-semibold text-[#0F2744]">
                  Prediction Analysis
                </h2>
                <p className="text-xs text-slate-500 mt-0.5">
                  Real-time class output and tree ensemble probability distribution
                </p>
              </div>
              <span className="text-xs font-medium text-slate-500 whitespace-nowrap">
                {result.confidenceLabel}
              </span>
            </div>

            {/* Visual Result Banner */}
            <div
              className={`rounded-xl border p-4 flex items-start gap-3.5 ${
                isSurvived
                  ? 'bg-emerald-50/80 border-emerald-200'
                  : 'bg-red-50/80 border-red-200'
              }`}
            >
              {isSurvived ? (
                <CheckCircle2 className="w-6 h-6 text-emerald-700 shrink-0 mt-0.5" />
              ) : (
                <AlertCircle className="w-6 h-6 text-red-700 shrink-0 mt-0.5" />
              )}
              <div>
                <p
                  className={`text-base font-bold ${
                    isSurvived ? 'text-emerald-900' : 'text-red-900'
                  }`}
                >
                  {isSurvived
                    ? 'Predicted Outcome: Likely Survived'
                    : 'Predicted Outcome: Likely Did Not Survive'}
                </p>
                <p
                  className={`text-sm mt-0.5 ${
                    isSurvived ? 'text-emerald-800' : 'text-red-800'
                  }`}
                >
                  {isSurvived
                    ? 'The Random Forest classifier predicts survival (Class 1) based on passenger attributes.'
                    : 'The Random Forest classifier predicts non-survival (Class 0) based on passenger attributes.'}
                </p>
              </div>
            </div>

            {/* 4-Column Metric Strip */}
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
              <div className="p-3.5 rounded-lg border border-slate-200 bg-slate-50/60">
                <p className="text-xs text-slate-500">Predicted Class</p>
                <p className="mt-1 text-base font-bold text-[#0F2744] tabular-nums">
                  {isSurvived ? 'Survived (1)' : 'No (0)'}
                </p>
              </div>
              <div className="p-3.5 rounded-lg border border-slate-200 bg-slate-50/60">
                <p className="text-xs text-slate-500">Survival Prob.</p>
                <p className="mt-1 text-xl font-bold font-mono text-[#0F2744] tabular-nums">
                  {survivalPct.toFixed(1)}%
                </p>
              </div>
              <div className="p-3.5 rounded-lg border border-slate-200 bg-slate-50/60">
                <p className="text-xs text-slate-500">Non-Survival</p>
                <p className="mt-1 text-xl font-bold font-mono text-slate-700 tabular-nums">
                  {nonSurvivalPct.toFixed(1)}%
                </p>
              </div>
              <div className="p-3.5 rounded-lg border border-slate-200 bg-slate-50/60">
                <p className="text-xs text-slate-500">Test Accuracy</p>
                <p className="mt-1 text-xl font-bold font-mono text-[#0F2744] tabular-nums">
                  {(metrics.accuracy * 100).toFixed(1)}%
                </p>
              </div>
            </div>

            {/* Probability Distribution Visualization */}
            <div className="space-y-3 pt-1">
              <div className="flex items-center justify-between text-xs text-slate-500">
                <span className="font-medium text-slate-700">
                  Class Probability Distribution
                </span>
                <span className="font-mono tabular-nums">Decision Threshold: 50.0%</span>
              </div>

              <div className="space-y-3">
                {/* Survived Bar */}
                <div className="space-y-1">
                  <div className="flex justify-between text-xs font-medium">
                    <span className="text-[#0F2744]">Survived (Class 1)</span>
                    <span className="font-mono text-[#0F2744] tabular-nums">
                      {survivalPct.toFixed(1)}%
                    </span>
                  </div>
                  <div className="relative h-7 w-full bg-slate-100 rounded-md overflow-hidden">
                    <div
                      className="h-full bg-[#0F2744] transition-all duration-200 ease-out"
                      style={{ width: `${Math.max(2, survivalPct)}%` }}
                    />
                    <div
                      aria-hidden="true"
                      className="absolute top-0 bottom-0 left-1/2 w-px border-l border-dashed border-slate-400"
                    />
                  </div>
                </div>

                {/* Did Not Survive Bar */}
                <div className="space-y-1">
                  <div className="flex justify-between text-xs font-medium">
                    <span className="text-slate-600">Did Not Survive (Class 0)</span>
                    <span className="font-mono text-slate-700 tabular-nums">
                      {nonSurvivalPct.toFixed(1)}%
                    </span>
                  </div>
                  <div className="relative h-7 w-full bg-slate-100 rounded-md overflow-hidden">
                    <div
                      className="h-full bg-slate-400 transition-all duration-200 ease-out"
                      style={{ width: `${Math.max(2, nonSurvivalPct)}%` }}
                    />
                    <div
                      aria-hidden="true"
                      className="absolute top-0 bottom-0 left-1/2 w-px border-l border-dashed border-slate-400"
                    />
                  </div>
                </div>
              </div>
            </div>
          </div>

          {/* Model Explanation & Historical Cohort Benchmark */}
          <div className="space-y-3 pt-4 border-t border-slate-100">
            <div className="flex items-start gap-2.5 text-sm text-slate-700 leading-relaxed">
              <TrendingUp className="w-4 h-4 text-[#0F2744] shrink-0 mt-1" />
              <p>{result.explanation}</p>
            </div>
            <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-slate-500">
              <span>
                Historical {result.cohortComparison.groupLabel} survival rate:
              </span>
              <span className="font-mono font-semibold text-[#0F2744] tabular-nums">
                {historicalPct.toFixed(1)}%
              </span>
              <span aria-hidden="true">·</span>
              <span className="tabular-nums">
                {result.cohortComparison.sampleSize} matching passengers in manifest
              </span>
            </div>
          </div>
        </section>
      </div>
    </div>
  );
};
