import appPyRaw from '../../ml-prediction-app/app.py?raw';
import trainModelPyRaw from '../../ml-prediction-app/train_model.py?raw';
import requirementsRaw from '../../ml-prediction-app/requirements.txt?raw';
import readmeRaw from '../../ml-prediction-app/README.md?raw';
import titanicCsvRaw from '../../ml-prediction-app/data/titanic.csv?raw';

export interface ProjectFileDescriptor {
  id: string;
  path: string;
  language: 'python' | 'markdown' | 'text' | 'csv';
  description: string;
  content: string;
}

export const TITANIC_CSV_RAW = titanicCsvRaw;

export const PROJECT_FILES: ProjectFileDescriptor[] = [
  {
    id: 'app-py',
    path: 'ml-prediction-app/app.py',
    language: 'python',
    description:
      'Interactive Streamlit web application with white & navy-blue theme, @st.cache_resource model loading, validation, metrics, and Matplotlib chart.',
    content: appPyRaw,
  },
  {
    id: 'train-model-py',
    path: 'ml-prediction-app/train_model.py',
    language: 'python',
    description:
      'Complete Scikit-learn ML pipeline: loads data/titanic.csv, cleans & imputes medians, trains RandomForestClassifier, evaluates metrics, and exports model.joblib.',
    content: trainModelPyRaw,
  },
  {
    id: 'requirements-txt',
    path: 'ml-prediction-app/requirements.txt',
    language: 'text',
    description:
      'Pinned dependencies for reproducible local execution and Streamlit Community Cloud deployment.',
    content: requirementsRaw,
  },
  {
    id: 'readme-md',
    path: 'ml-prediction-app/README.md',
    language: 'markdown',
    description:
      'Full project documentation including ML workflow, local setup commands, GitHub push workflow, and Streamlit Cloud deployment guide.',
    content: readmeRaw,
  },
  {
    id: 'titanic-csv',
    path: 'ml-prediction-app/data/titanic.csv',
    language: 'csv',
    description:
      'Complete 891-row Titanic passenger dataset used for training, evaluation, and cohort benchmarking.',
    content: titanicCsvRaw,
  },
];
