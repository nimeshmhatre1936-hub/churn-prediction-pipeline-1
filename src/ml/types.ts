export type YesNo = 'Yes' | 'No';
export type ContractType = 'Month-to-month' | 'One year' | 'Two year';
export type InternetServiceType = 'Fiber optic' | 'DSL' | 'No';
export type PaymentMethodType =
  | 'Electronic check'
  | 'Mailed check'
  | 'Bank transfer (automatic)'
  | 'Credit card (automatic)';

export type TenureGroup = '0-12m' | '13-24m' | '25-48m' | '49m+';

export interface RawCustomerRecord {
  customerID: string;
  gender: 'Male' | 'Female';
  SeniorCitizen: 0 | 1;
  Partner: YesNo;
  Dependents: YesNo;
  tenure: number | null;
  PhoneService: YesNo;
  MultipleLines: 'Yes' | 'No' | 'No phone service';
  InternetService: InternetServiceType;
  OnlineSecurity: 'Yes' | 'No' | 'No internet service';
  OnlineBackup: 'Yes' | 'No' | 'No internet service';
  DeviceProtection: 'Yes' | 'No' | 'No internet service';
  TechSupport: 'Yes' | 'No' | 'No internet service' | null;
  StreamingTV: 'Yes' | 'No' | 'No internet service';
  StreamingMovies: 'Yes' | 'No' | 'No internet service';
  Contract: ContractType;
  PaperlessBilling: YesNo;
  PaymentMethod: PaymentMethodType;
  MonthlyCharges: number | null;
  TotalCharges: number | null;
  Churn?: YesNo;
}

export interface CleanedCustomerRecord {
  customerID: string;
  gender: 'Male' | 'Female';
  SeniorCitizen: 0 | 1;
  Partner: YesNo;
  Dependents: YesNo;
  tenure: number;
  PhoneService: YesNo;
  MultipleLines: 'Yes' | 'No' | 'No phone service';
  InternetService: InternetServiceType;
  OnlineSecurity: 'Yes' | 'No' | 'No internet service';
  OnlineBackup: 'Yes' | 'No' | 'No internet service';
  DeviceProtection: 'Yes' | 'No' | 'No internet service';
  TechSupport: 'Yes' | 'No' | 'No internet service';
  StreamingTV: 'Yes' | 'No' | 'No internet service';
  StreamingMovies: 'Yes' | 'No' | 'No internet service';
  Contract: ContractType;
  PaperlessBilling: YesNo;
  PaymentMethod: PaymentMethodType;
  MonthlyCharges: number;
  TotalCharges: number;
  // Engineered features
  tenure_group: TenureGroup;
  avg_monthly_spend: number;
  spend_velocity_ratio: number;
  service_engagement_count: number;
  high_value_at_risk: 0 | 1;
  // Optional label
  Churn: 0 | 1;
  wasImputed: boolean;
  imputedFields: string[];
}

export interface ScalerStat {
  feature: string;
  mean: number;
  std: number;
  min: number;
  max: number;
  isEngineered: boolean;
}

export interface ImputationStat {
  column: string;
  missingCount: number;
  missingPct: number;
  strategy: string;
  fillValue: string;
}

export interface PreprocessorState {
  numericalFeatures: string[];
  categoricalFeatures: string[];
  categoricalValues: Record<string, string[]>;
  featureNames: string[];
  numericMedians: Record<string, number>;
  categoricalModes: Record<string, string>;
  medianMonthlyCharges: number;
  scalerStats: ScalerStat[];
  imputationStats: ImputationStat[];
  oneHotCount: number;
}

export interface CurvePoint {
  x: number;
  y: number;
  threshold?: number;
}

export interface CalibrationBin {
  binCenter: number;
  meanPredicted: number;
  observedRate: number;
  count: number;
}

export interface ConfusionMatrix {
  tp: number;
  fp: number;
  tn: number;
  fn: number;
  threshold: number;
  accuracy: number;
  precision: number;
  recall: number;
  f1: number;
  specificity: number;
  fpr: number;
  netProfit: number;
  baselineProfit: number;
  profitLift: number;
  customersTargeted: number;
  customersSaved: number;
}

export interface BusinessAssumptions {
  retentionOfferCost: number;
  saveRate: number;
  annualCustomerLtv: number;
}

export interface HyperparamTrial {
  params: Record<string, string | number>;
  paramLabel: string;
  cvMeanAuc: number;
  cvStdAuc: number;
  cvMeanPrAuc: number;
  cvMeanF1: number;
  foldScores: number[];
  isBest: boolean;
}

export interface FeatureImportanceItem {
  feature: string;
  label: string;
  importance: number;
  normalized: number;
  isEngineered: boolean;
}

export type ModelKey =
  | 'logistic_regression'
  | 'random_forest'
  | 'gradient_boosting'
  | 'gaussian_nb';

export interface TrainedModelReport {
  key: ModelKey;
  name: string;
  family: string;
  description: string;
  bestParams: Record<string, string | number>;
  bestParamsLabel: string;
  cvFolds: number;
  cvMeanAuc: number;
  cvStdAuc: number;
  testAucRoc: number;
  testPrAuc: number;
  logLoss: number;
  brierScore: number;
  optimalThreshold: number;
  defaultMetrics: ConfusionMatrix;
  optimalMetrics: ConfusionMatrix;
  thresholdSweep: ConfusionMatrix[];
  rocCurve: CurvePoint[];
  prCurve: CurvePoint[];
  calibration: CalibrationBin[];
  featureImportance: FeatureImportanceItem[];
  tuningTrials: HyperparamTrial[];
  trainingMs: number;
  testProbabilities: number[];
  testLabels: number[];
  isSelected: boolean;
}

export interface EngineeredFeatureStat {
  name: string;
  label: string;
  formula: string;
  rationale: string;
  type: 'numerical' | 'categorical' | 'binary';
  distribution: Array<{
    bucket: string;
    churnRate: number;
    retainedCount: number;
    churnedCount: number;
    total: number;
  }>;
}

export interface PipelineConfig {
  testSize: number;
  cvFolds: number;
  seed: number;
  selectionMetric: 'net_profit' | 'auc_roc' | 'pr_auc';
  business: BusinessAssumptions;
}

export interface DatasetSummary {
  sourceName: string;
  totalRows: number;
  trainRows: number;
  testRows: number;
  churnCount: number;
  retainedCount: number;
  churnRate: number;
  rawFeatureCount: number;
  engineeredFeatureCount: number;
  encodedFeatureCount: number;
  totalMissingCells: number;
  rowsWithMissing: number;
  duplicateIds: number;
  imputationStats: ImputationStat[];
  scalerStats: ScalerStat[];
  engineeredStats: EngineeredFeatureStat[];
}

export interface PipelineSummary {
  runId: string;
  trainedAt: string;
  durationMs: number;
  config: PipelineConfig;
  selectedModelKey: ModelKey;
  selectedModelName: string;
  selectionReason: string;
  dataset: DatasetSummary;
  models: TrainedModelReport[];
  featureNames: string[];
  oneHotCategories: Record<string, string[]>;
}

export interface PredictRequestInput {
  customerID?: string;
  gender?: 'Male' | 'Female';
  SeniorCitizen?: 0 | 1;
  Partner?: YesNo;
  Dependents?: YesNo;
  tenure: number;
  PhoneService?: YesNo;
  MultipleLines?: 'Yes' | 'No' | 'No phone service';
  InternetService: InternetServiceType;
  OnlineSecurity?: 'Yes' | 'No' | 'No internet service';
  OnlineBackup?: 'Yes' | 'No' | 'No internet service';
  DeviceProtection?: 'Yes' | 'No' | 'No internet service';
  TechSupport?: 'Yes' | 'No' | 'No internet service';
  StreamingTV?: 'Yes' | 'No' | 'No internet service';
  StreamingMovies?: 'Yes' | 'No' | 'No internet service';
  Contract: ContractType;
  PaperlessBilling?: YesNo;
  PaymentMethod: PaymentMethodType;
  MonthlyCharges: number;
  TotalCharges?: number | null;
  threshold?: number;
}

export interface RiskDriver {
  feature: string;
  displayValue: string;
  impact: number;
  direction: 'increases_risk' | 'reduces_risk';
}

export interface PredictResponse {
  customerID: string;
  churn_probability: number;
  prediction: 0 | 1;
  prediction_label: 'Churn' | 'Retain';
  risk_tier: 'Low' | 'Moderate' | 'High' | 'Critical';
  threshold_used: number;
  model_name: string;
  model_key: ModelKey;
  recommended_action: string;
  expected_annual_ltv: number;
  expected_value_if_retained: number;
  engineered_features: {
    tenure_group: TenureGroup;
    avg_monthly_spend: number;
    spend_velocity_ratio: number;
    service_engagement_count: number;
    high_value_at_risk: 0 | 1;
  };
  top_risk_drivers: RiskDriver[];
  latency_ms: number;
  scored_at: string;
}

export interface PythonFileArtifact {
  path: string;
  language: string;
  description: string;
  content: string;
}
