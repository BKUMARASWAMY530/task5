export interface TitanicPassengerRow {
  passengerId: number;
  survived: 0 | 1;
  pclass: 1 | 2 | 3;
  name: string;
  sex: 'female' | 'male';
  age: number | null;
  sibSp: number;
  parch: number;
  ticket: string;
  fare: number | null;
  embarked: string;
}

export interface PassengerInput {
  pclass: 1 | 2 | 3;
  sex: 'Female' | 'Male';
  age: number;
  fare: number;
}

export interface ModelMetrics {
  accuracy: number;
  precision: number;
  recall: number;
  f1Score: number;
  rocAuc: number;
  confusionMatrix: [[number, number], [number, number]];
  trainSamples: number;
  testSamples: number;
  totalSamples: number;
  ageMedian: number;
  fareMedian: number;
}

export interface FeatureImportanceItem {
  feature: 'Pclass' | 'Sex' | 'Age' | 'Fare';
  label: string;
  importance: number;
}

export interface CohortStat {
  label: string;
  total: number;
  survived: number;
  rate: number;
}

export interface PredictionResult {
  predictedClass: 0 | 1;
  survivalProbability: number;
  nonSurvivalProbability: number;
  confidenceLabel: string;
  explanation: string;
  featureVectors: number[];
  cohortComparison: {
    groupLabel: string;
    historicalSurvivalRate: number;
    sampleSize: number;
  };
}

interface TreeNode {
  isLeaf: boolean;
  probPositive: number;
  featureIndex?: number;
  threshold?: number;
  left?: TreeNode;
  right?: TreeNode;
}

const FEATURE_NAMES = ['Pclass', 'Sex', 'Age', 'Fare'] as const;

// Deterministic PRNG (Mulberry32) so training matches reproducible seed=42 behavior
function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = Math.imul(state ^ (state >>> 15), 1 | state);
    t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function parseCsvLine(line: string): string[] {
  const fields: string[] = [];
  let current = '';
  let inQuotes = false;

  for (let i = 0; i < line.length; i++) {
    const ch = line[i];
    if (ch === '"') {
      if (inQuotes && line[i + 1] === '"') {
        current += '"';
        i++;
      } else {
        inQuotes = !inQuotes;
      }
    } else if (ch === ',' && !inQuotes) {
      fields.push(current);
      current = '';
    } else {
      current += ch;
    }
  }
  fields.push(current);
  return fields;
}

export function parseTitanicCsv(rawCsv: string): TitanicPassengerRow[] {
  const lines = rawCsv
    .split(/\r?\n/)
    .map((l) => l.trimEnd())
    .filter((l) => l.length > 0);

  if (lines.length < 2) {
    throw new Error('Titanic CSV appears empty or malformed.');
  }

  const rows: TitanicPassengerRow[] = [];
  for (let i = 1; i < lines.length; i++) {
    const cols = parseCsvLine(lines[i]);
    if (cols.length < 12) continue;

    const passengerId = Number.parseInt(cols[0], 10);
    const survivedRaw = Number.parseInt(cols[1], 10);
    const pclassRaw = Number.parseInt(cols[2], 10);
    const name = cols[3];
    const sexRaw = cols[4].trim().toLowerCase();
    const ageRaw = cols[5].trim();
    const sibSp = Number.parseInt(cols[6], 10) || 0;
    const parch = Number.parseInt(cols[7], 10) || 0;
    const ticket = cols[8];
    const fareRaw = cols[9].trim();
    const embarked = cols[11]?.trim() || 'S';

    if (
      Number.isNaN(passengerId) ||
      (survivedRaw !== 0 && survivedRaw !== 1) ||
      (pclassRaw !== 1 && pclassRaw !== 2 && pclassRaw !== 3) ||
      (sexRaw !== 'female' && sexRaw !== 'male')
    ) {
      continue;
    }

    const ageParsed = ageRaw === '' ? null : Number.parseFloat(ageRaw);
    const fareParsed = fareRaw === '' ? null : Number.parseFloat(fareRaw);

    rows.push({
      passengerId,
      survived: survivedRaw,
      pclass: pclassRaw,
      name,
      sex: sexRaw,
      age: ageParsed !== null && Number.isFinite(ageParsed) ? ageParsed : null,
      sibSp,
      parch,
      ticket,
      fare: fareParsed !== null && Number.isFinite(fareParsed) ? fareParsed : null,
      embarked,
    });
  }

  return rows;
}

function computeMedian(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

function giniImpurity(posCount: number, totalCount: number): number {
  if (totalCount === 0) return 0;
  const p1 = posCount / totalCount;
  const p0 = 1 - p1;
  return 1 - (p1 * p1 + p0 * p0);
}

interface TrainingSample {
  features: [number, number, number, number];
  label: 0 | 1;
}

function buildDecisionTree(
  samples: TrainingSample[],
  depth: number,
  maxDepth: number,
  minSamplesLeaf: number,
  maxFeatures: number,
  rng: () => number,
  importanceAccumulator: number[],
  totalTrainSamples: number
): TreeNode {
  const n = samples.length;
  let posCount = 0;
  for (let i = 0; i < n; i++) {
    posCount += samples[i].label;
  }
  const probPositive = n > 0 ? posCount / n : 0.5;

  if (depth >= maxDepth || n < minSamplesLeaf * 2 || posCount === 0 || posCount === n) {
    return { isLeaf: true, probPositive };
  }

  const parentGini = giniImpurity(posCount, n);

  // Sample random subset of feature indices (Fisher-Yates partial shuffle)
  const featureIndices = [0, 1, 2, 3];
  for (let i = featureIndices.length - 1; i > 0; i--) {
    const j = Math.floor(rng() * (i + 1));
    const tmp = featureIndices[i];
    featureIndices[i] = featureIndices[j];
    featureIndices[j] = tmp;
  }
  const selectedFeatures = featureIndices.slice(0, maxFeatures);

  let bestGain = 0;
  let bestFeature = -1;
  let bestThreshold = 0;

  for (const fIdx of selectedFeatures) {
    const sorted = [...samples].sort((a, b) => a.features[fIdx] - b.features[fIdx]);

    let leftPos = 0;
    let leftCount = 0;

    for (let i = 0; i < n - 1; i++) {
      leftCount++;
      leftPos += sorted[i].label;

      const currVal = sorted[i].features[fIdx];
      const nextVal = sorted[i + 1].features[fIdx];
      if (currVal === nextVal) continue;
      if (leftCount < minSamplesLeaf || n - leftCount < minSamplesLeaf) continue;

      const rightCount = n - leftCount;
      const rightPos = posCount - leftPos;

      const weightedGini =
        (leftCount / n) * giniImpurity(leftPos, leftCount) +
        (rightCount / n) * giniImpurity(rightPos, rightCount);
      const gain = parentGini - weightedGini;

      if (gain > bestGain) {
        bestGain = gain;
        bestFeature = fIdx;
        bestThreshold = (currVal + nextVal) / 2;
      }
    }
  }

  if (bestFeature === -1 || bestGain <= 1e-7) {
    return { isLeaf: true, probPositive };
  }

  // Accumulate weighted impurity decrease for Gini feature importance
  importanceAccumulator[bestFeature] += (n / totalTrainSamples) * bestGain;

  const leftSamples: TrainingSample[] = [];
  const rightSamples: TrainingSample[] = [];
  for (let i = 0; i < n; i++) {
    if (samples[i].features[bestFeature] <= bestThreshold) {
      leftSamples.push(samples[i]);
    } else {
      rightSamples.push(samples[i]);
    }
  }

  return {
    isLeaf: false,
    probPositive,
    featureIndex: bestFeature,
    threshold: bestThreshold,
    left: buildDecisionTree(
      leftSamples,
      depth + 1,
      maxDepth,
      minSamplesLeaf,
      maxFeatures,
      rng,
      importanceAccumulator,
      totalTrainSamples
    ),
    right: buildDecisionTree(
      rightSamples,
      depth + 1,
      maxDepth,
      minSamplesLeaf,
      maxFeatures,
      rng,
      importanceAccumulator,
      totalTrainSamples
    ),
  };
}

function predictTreeProba(node: TreeNode, features: number[]): number {
  let curr: TreeNode | undefined = node;
  while (curr && !curr.isLeaf) {
    const fIdx: number = curr.featureIndex ?? 0;
    const threshold: number = curr.threshold ?? 0;
    curr = features[fIdx] <= threshold ? curr.left : curr.right;
  }
  return curr ? curr.probPositive : 0.5;
}

function computeRocAuc(yTrue: number[], yScores: number[]): number {
  const pairs = yScores.map((score, idx) => ({ score, label: yTrue[idx] }));
  pairs.sort((a, b) => b.score - a.score);

  const totalPos = yTrue.filter((y) => y === 1).length;
  const totalNeg = yTrue.length - totalPos;
  if (totalPos === 0 || totalNeg === 0) return 0.5;

  let tp = 0;
  let fp = 0;
  let prevTpr = 0;
  let prevFpr = 0;
  let auc = 0;

  for (let i = 0; i < pairs.length; i++) {
    if (pairs[i].label === 1) tp++;
    else fp++;

    const tpr = tp / totalPos;
    const fpr = fp / totalNeg;
    auc += ((fpr - prevFpr) * (tpr + prevTpr)) / 2;
    prevTpr = tpr;
    prevFpr = fpr;
  }
  return auc;
}

export class TitanicRandomForestEngine {
  public readonly rows: TitanicPassengerRow[];
  public readonly metrics: ModelMetrics;
  public readonly featureImportances: FeatureImportanceItem[];
  public readonly cohortStats: CohortStat[];
  private readonly trees: TreeNode[];

  constructor(rawCsv: string) {
    this.rows = parseTitanicCsv(rawCsv);
    const rng = createRng(42);

    // Stratified 80/20 split matching train_model.py
    const survivedRows = this.rows.filter((r) => r.survived === 1);
    const nonSurvivedRows = this.rows.filter((r) => r.survived === 0);

    const shuffle = <T,>(arr: T[]): T[] => {
      const copy = [...arr];
      for (let i = copy.length - 1; i > 0; i--) {
        const j = Math.floor(rng() * (i + 1));
        [copy[i], copy[j]] = [copy[j], copy[i]];
      }
      return copy;
    };

    const survShuffled = shuffle(survivedRows);
    const nonSurvShuffled = shuffle(nonSurvivedRows);

    const survTestCount = Math.round(survShuffled.length * 0.2);
    const nonSurvTestCount = Math.round(nonSurvShuffled.length * 0.2);

    const testRows = [
      ...survShuffled.slice(0, survTestCount),
      ...nonSurvShuffled.slice(0, nonSurvTestCount),
    ];
    const trainRows = [
      ...survShuffled.slice(survTestCount),
      ...nonSurvShuffled.slice(nonSurvTestCount),
    ];

    // Impute Age & Fare medians strictly from training split
    const ageMedian = computeMedian(
      trainRows.map((r) => r.age).filter((v): v is number => v !== null)
    );
    const fareMedian = computeMedian(
      trainRows.map((r) => r.fare).filter((v): v is number => v !== null)
    );

    const toSample = (row: TitanicPassengerRow): TrainingSample => ({
      features: [
        row.pclass,
        row.sex === 'female' ? 0 : 1,
        row.age ?? ageMedian,
        row.fare ?? fareMedian,
      ],
      label: row.survived,
    });

    const trainSamples = trainRows.map(toSample);
    const testSamples = testRows.map(toSample);

    // Train 80-tree Random Forest Classifier
    const nEstimators = 80;
    const importanceAccumulator = [0, 0, 0, 0];
    this.trees = [];

    for (let t = 0; t < nEstimators; t++) {
      const bootstrap: TrainingSample[] = [];
      for (let i = 0; i < trainSamples.length; i++) {
        const idx = Math.floor(rng() * trainSamples.length);
        bootstrap.push(trainSamples[idx]);
      }
      const tree = buildDecisionTree(
        bootstrap,
        0,
        7,
        4,
        2,
        rng,
        importanceAccumulator,
        bootstrap.length
      );
      this.trees.push(tree);
    }

    // Normalize feature importances
    const totalImp = importanceAccumulator.reduce((acc, v) => acc + v, 0) || 1;
    const labelsMap: Record<(typeof FEATURE_NAMES)[number], string> = {
      Sex: 'Gender (Sex)',
      Fare: 'Ticket Fare (£)',
      Pclass: 'Passenger Class',
      Age: 'Age (Years)',
    };

    this.featureImportances = FEATURE_NAMES.map((name, idx) => ({
      feature: name,
      label: labelsMap[name],
      importance: importanceAccumulator[idx] / totalImp,
    })).sort((a, b) => b.importance - a.importance);

    // Evaluate on stratified holdout test set
    let tp = 0;
    let tn = 0;
    let fp = 0;
    let fn = 0;
    const yTrue: number[] = [];
    const yScores: number[] = [];

    for (const sample of testSamples) {
      const prob = this.predictProbabilityFromVector(sample.features);
      const pred = prob >= 0.5 ? 1 : 0;
      yTrue.push(sample.label);
      yScores.push(prob);

      if (sample.label === 1 && pred === 1) tp++;
      else if (sample.label === 0 && pred === 0) tn++;
      else if (sample.label === 0 && pred === 1) fp++;
      else fn++;
    }

    const accuracy = (tp + tn) / testSamples.length;
    const precision = tp + fp > 0 ? tp / (tp + fp) : 0;
    const recall = tp + fn > 0 ? tp / (tp + fn) : 0;
    const f1Score = precision + recall > 0 ? (2 * precision * recall) / (precision + recall) : 0;
    const rocAuc = computeRocAuc(yTrue, yScores);

    this.metrics = {
      accuracy,
      precision,
      recall,
      f1Score,
      rocAuc,
      confusionMatrix: [
        [tn, fp],
        [fn, tp],
      ],
      trainSamples: trainSamples.length,
      testSamples: testSamples.length,
      totalSamples: this.rows.length,
      ageMedian,
      fareMedian,
    };

    // Real historical cohort survival rates
    const cohorts: Array<{ label: string; pred: (r: TitanicPassengerRow) => boolean }> = [
      { label: '1st Class Female', pred: (r) => r.pclass === 1 && r.sex === 'female' },
      { label: '2nd Class Female', pred: (r) => r.pclass === 2 && r.sex === 'female' },
      { label: '3rd Class Female', pred: (r) => r.pclass === 3 && r.sex === 'female' },
      { label: '1st Class Male', pred: (r) => r.pclass === 1 && r.sex === 'male' },
      { label: '2nd Class Male', pred: (r) => r.pclass === 2 && r.sex === 'male' },
      { label: '3rd Class Male', pred: (r) => r.pclass === 3 && r.sex === 'male' },
    ];

    this.cohortStats = cohorts.map(({ label, pred }) => {
      const subset = this.rows.filter(pred);
      const survived = subset.filter((r) => r.survived === 1).length;
      return {
        label,
        total: subset.length,
        survived,
        rate: subset.length > 0 ? survived / subset.length : 0,
      };
    });
  }

  private predictProbabilityFromVector(features: number[]): number {
    let sum = 0;
    for (let i = 0; i < this.trees.length; i++) {
      sum += predictTreeProba(this.trees[i], features);
    }
    return sum / this.trees.length;
  }

  public validateInput(input: PassengerInput): string | null {
    if (![1, 2, 3].includes(input.pclass)) {
      return 'Passenger class must be 1, 2, or 3.';
    }
    if (input.sex !== 'Female' && input.sex !== 'Male') {
      return 'Gender must be Female or Male.';
    }
    if (!Number.isFinite(input.age) || input.age < 0 || input.age > 100) {
      return 'Age must be a valid number between 0 and 100 years.';
    }
    if (!Number.isFinite(input.fare) || input.fare < 0 || input.fare > 600) {
      return 'Ticket fare must be a valid number between £0 and £600.';
    }
    return null;
  }

  public predict(input: PassengerInput): PredictionResult {
    const validationErr = this.validateInput(input);
    if (validationErr) {
      throw new Error(validationErr);
    }

    // Exact feature order: ["Pclass", "Sex", "Age", "Fare"]
    const sexEncoded = input.sex === 'Female' ? 0 : 1;
    const featureVectors = [input.pclass, sexEncoded, input.age, input.fare];

    const survivalProbability = this.predictProbabilityFromVector(featureVectors);
    const nonSurvivalProbability = 1 - survivalProbability;
    const predictedClass: 0 | 1 = survivalProbability >= 0.5 ? 1 : 0;

    const margin = Math.abs(survivalProbability - 0.5);
    const confidenceLabel =
      margin >= 0.3 ? 'High Confidence' : margin >= 0.15 ? 'Moderate Confidence' : 'Borderline';

    // Historical cohort comparison
    const sexLower = input.sex.toLowerCase() as 'female' | 'male';
    const matchingCohort = this.rows.filter(
      (r) => r.pclass === input.pclass && r.sex === sexLower
    );
    const cohortSurvived = matchingCohort.filter((r) => r.survived === 1).length;
    const historicalSurvivalRate =
      matchingCohort.length > 0 ? cohortSurvived / matchingCohort.length : 0;

    const factors: string[] = [];
    if (input.sex === 'Female') {
      factors.push(
        "female passengers received priority boarding under the 'women and children first' protocol"
      );
    } else {
      factors.push(
        'adult male passengers historically faced lower lifeboat boarding priority'
      );
    }

    if (input.pclass === 1) {
      factors.push('1st Class cabins sat closest to the boat deck');
    } else if (input.pclass === 2) {
      factors.push('2nd Class berths had intermediate deck access');
    } else {
      factors.push('3rd Class berths were deep in the lower hull with delayed access');
    }

    if (input.age < 12) {
      factors.push(`young age (${input.age} yrs) improved evacuation priority`);
    } else if (input.age >= 60) {
      factors.push(`older age (${input.age} yrs) lowered physical evacuation odds`);
    }

    if (input.fare >= 50) {
      factors.push(`higher fare (£${input.fare.toFixed(2)}) correlates with upper-deck berths`);
    } else if (input.fare < 15) {
      factors.push(`lower fare (£${input.fare.toFixed(2)}) correlates with lower-deck accommodations`);
    }

    const explanation = `Across the 80 decision trees trained on the Titanic manifest, this profile yields a ${(
      survivalProbability * 100
    ).toFixed(1)}% survival probability. Key factors: ${factors.join('; ')}.`;

    return {
      predictedClass,
      survivalProbability,
      nonSurvivalProbability,
      confidenceLabel,
      explanation,
      featureVectors,
      cohortComparison: {
        groupLabel: `${
          input.pclass === 1 ? '1st' : input.pclass === 2 ? '2nd' : '3rd'
        } Class ${input.sex}`,
        historicalSurvivalRate,
        sampleSize: matchingCohort.length,
      },
    };
  }
}
