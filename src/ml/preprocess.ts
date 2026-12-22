import type {
  CleanedCustomerRecord,
  EngineeredFeatureStat,
  ImputationStat,
  PreprocessorState,
  RawCustomerRecord,
  ScalerStat,
  TenureGroup,
} from './types.ts';

export const NUMERICAL_FEATURES = [
  'SeniorCitizen',
  'tenure',
  'MonthlyCharges',
  'TotalCharges',
  // Engineered numerical / binary features
  'avg_monthly_spend',
  'spend_velocity_ratio',
  'service_engagement_count',
  'high_value_at_risk',
] as const;

export const ENGINEERED_NUMERICAL = new Set<string>([
  'avg_monthly_spend',
  'spend_velocity_ratio',
  'service_engagement_count',
  'high_value_at_risk',
]);

export const CATEGORICAL_FEATURES = [
  'gender',
  'Partner',
  'Dependents',
  'PhoneService',
  'MultipleLines',
  'InternetService',
  'OnlineSecurity',
  'OnlineBackup',
  'DeviceProtection',
  'TechSupport',
  'StreamingTV',
  'StreamingMovies',
  'Contract',
  'PaperlessBilling',
  'PaymentMethod',
  'tenure_group',
] as const;

export function computeTenureGroup(tenure: number): TenureGroup {
  if (tenure <= 12) return '0-12m';
  if (tenure <= 24) return '13-24m';
  if (tenure <= 48) return '25-48m';
  return '49m+';
}

export function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0 ? (sorted[mid - 1] + sorted[mid]) / 2 : sorted[mid];
}

function mode(values: string[]): string {
  const counts = new Map<string, number>();
  for (const v of values) {
    counts.set(v, (counts.get(v) ?? 0) + 1);
  }
  let best = values[0] ?? 'No';
  let bestCount = -1;
  for (const [k, c] of counts.entries()) {
    if (c > bestCount) {
      best = k;
      bestCount = c;
    }
  }
  return best;
}

export function formatFeatureLabel(name: string): string {
  const map: Record<string, string> = {
    SeniorCitizen: 'Senior Citizen',
    tenure: 'Tenure (Months)',
    MonthlyCharges: 'Monthly Charges ($)',
    TotalCharges: 'Total Charges ($)',
    avg_monthly_spend: 'Avg Monthly Spend',
    spend_velocity_ratio: 'Spend Velocity Ratio',
    service_engagement_count: 'Active Add-On Count',
    high_value_at_risk: 'High-Value M2M Flag',
  };
  if (map[name]) return map[name];
  if (name.includes('=')) {
    const [col, val] = name.split('=');
    const prettyCol = col.replace(/_/g, ' ').replace(/([a-z])([A-Z])/g, '$1 $2');
    return `${prettyCol}: ${val}`;
  }
  return name.replace(/_/g, ' ').replace(/([a-z])([A-Z])/g, '$1 $2');
}

export function engineerFeatures(
  base: Omit<
    CleanedCustomerRecord,
    | 'tenure_group'
    | 'avg_monthly_spend'
    | 'spend_velocity_ratio'
    | 'service_engagement_count'
    | 'high_value_at_risk'
  >,
  medianMonthlyCharges: number
): CleanedCustomerRecord {
  const tenure_group = computeTenureGroup(base.tenure);
  const avg_monthly_spend = Number(
    (base.TotalCharges / Math.max(base.tenure, 1)).toFixed(2)
  );
  const spend_velocity_ratio = Number(
    (
      base.tenure === 0
        ? 1
        : Math.max(0.5, Math.min(2.0, base.MonthlyCharges / Math.max(avg_monthly_spend, 1)))
    ).toFixed(3)
  );
  const service_engagement_count = [
    base.OnlineSecurity,
    base.OnlineBackup,
    base.DeviceProtection,
    base.TechSupport,
    base.StreamingTV,
    base.StreamingMovies,
  ].filter((v) => v === 'Yes').length;

  const high_value_at_risk: 0 | 1 =
    base.Contract === 'Month-to-month' && base.MonthlyCharges >= medianMonthlyCharges
      ? 1
      : 0;

  return {
    ...base,
    tenure_group,
    avg_monthly_spend,
    spend_velocity_ratio,
    service_engagement_count,
    high_value_at_risk,
  };
}

export function auditMissingValues(
  rawRows: RawCustomerRecord[],
  numericMedians: Record<string, number>,
  categoricalModes: Record<string, string>
): ImputationStat[] {
  const n = Math.max(1, rawRows.length);
  const checks: Array<{ column: string; strategy: string; fillValue: string; count: number }> = [
    {
      column: 'tenure',
      strategy: 'Median imputation (train split)',
      fillValue: String(numericMedians.tenure ?? 0),
      count: rawRows.filter((r) => r.tenure === null || Number.isNaN(r.tenure)).length,
    },
    {
      column: 'MonthlyCharges',
      strategy: 'Median imputation (train split)',
      fillValue: `$${(numericMedians.MonthlyCharges ?? 0).toFixed(2)}`,
      count: rawRows.filter((r) => r.MonthlyCharges === null || Number.isNaN(r.MonthlyCharges)).length,
    },
    {
      column: 'TotalCharges',
      strategy: 'tenure * MonthlyCharges (0 if tenure=0), fallback median',
      fillValue: `dynamic / $${(numericMedians.TotalCharges ?? 0).toFixed(2)}`,
      count: rawRows.filter((r) => r.TotalCharges === null || Number.isNaN(r.TotalCharges)).length,
    },
    {
      column: 'TechSupport',
      strategy: 'No internet service / train mode',
      fillValue: categoricalModes.TechSupport ?? 'No',
      count: rawRows.filter((r) => r.TechSupport === null || !r.TechSupport).length,
    },
  ];
  return checks.map((c) => ({
    column: c.column,
    missingCount: c.count,
    missingPct: Number(((c.count / n) * 100).toFixed(2)),
    strategy: c.strategy,
    fillValue: c.fillValue,
  }));
}

export function cleanRecord(
  raw: RawCustomerRecord,
  numericMedians: Record<string, number>,
  categoricalModes: Record<string, string>,
  medianMonthlyCharges: number
): CleanedCustomerRecord {
  const imputedFields: string[] = [];

  let tenure = raw.tenure;
  if (tenure === null || Number.isNaN(tenure)) {
    tenure = Math.round(numericMedians.tenure);
    imputedFields.push('tenure');
  }
  tenure = Math.max(0, Math.min(120, Math.round(tenure)));

  let monthly = raw.MonthlyCharges;
  if (monthly === null || Number.isNaN(monthly)) {
    monthly = Number(numericMedians.MonthlyCharges.toFixed(2));
    imputedFields.push('MonthlyCharges');
  }
  monthly = Number(Math.max(10, Math.min(250, monthly)).toFixed(2));

  let total = raw.TotalCharges;
  if (total === null || Number.isNaN(total)) {
    total = tenure === 0 ? monthly : Number((monthly * tenure).toFixed(2));
    imputedFields.push('TotalCharges');
  }
  total = Number(Math.max(0, total).toFixed(2));

  let techSupport = raw.TechSupport;
  if (!techSupport) {
    techSupport =
      raw.InternetService === 'No'
        ? 'No internet service'
        : ((categoricalModes.TechSupport as 'Yes' | 'No') || 'No');
    imputedFields.push('TechSupport');
  }

  return engineerFeatures(
    {
      customerID: raw.customerID.trim(),
      gender: raw.gender === 'Female' ? 'Female' : 'Male',
      SeniorCitizen: raw.SeniorCitizen === 1 ? 1 : 0,
      Partner: raw.Partner === 'Yes' ? 'Yes' : 'No',
      Dependents: raw.Dependents === 'Yes' ? 'Yes' : 'No',
      tenure,
      PhoneService: raw.PhoneService === 'No' ? 'No' : 'Yes',
      MultipleLines: raw.MultipleLines,
      InternetService: raw.InternetService,
      OnlineSecurity: raw.OnlineSecurity,
      OnlineBackup: raw.OnlineBackup,
      DeviceProtection: raw.DeviceProtection,
      TechSupport: techSupport,
      StreamingTV: raw.StreamingTV,
      StreamingMovies: raw.StreamingMovies,
      Contract: raw.Contract,
      PaperlessBilling: raw.PaperlessBilling === 'No' ? 'No' : 'Yes',
      PaymentMethod: raw.PaymentMethod,
      MonthlyCharges: monthly,
      TotalCharges: total,
      Churn: raw.Churn === 'Yes' ? 1 : 0,
      wasImputed: imputedFields.length > 0,
      imputedFields,
    },
    medianMonthlyCharges
  );
}

/**
 * Fits imputation stats, one-hot encoding categories, and z-score StandardScaler
 * strictly on the training split to prevent data leakage.
 */
export function fitPreprocessor(
  trainRaw: RawCustomerRecord[],
  fullRawForAudit: RawCustomerRecord[]
): PreprocessorState {
  const validTenures = trainRaw
    .map((r) => r.tenure)
    .filter((v): v is number => v !== null && Number.isFinite(v));
  const validMonthly = trainRaw
    .map((r) => r.MonthlyCharges)
    .filter((v): v is number => v !== null && Number.isFinite(v));
  const validTotal = trainRaw
    .map((r) => r.TotalCharges)
    .filter((v): v is number => v !== null && Number.isFinite(v));
  const validTech = trainRaw
    .filter((r) => r.InternetService !== 'No' && r.TechSupport !== null)
    .map((r) => r.TechSupport as string);

  const numericMedians: Record<string, number> = {
    tenure: Math.round(median(validTenures)),
    MonthlyCharges: Number(median(validMonthly).toFixed(2)),
    TotalCharges: Number(median(validTotal).toFixed(2)),
  };
  const categoricalModes: Record<string, string> = {
    TechSupport: mode(validTech),
  };
  const medianMonthlyCharges = numericMedians.MonthlyCharges;

  const cleanedTrain = trainRaw.map((r) =>
    cleanRecord(r, numericMedians, categoricalModes, medianMonthlyCharges)
  );

  // Build ordered unique categories for one-hot encoding (drop first not used so trees & linear
  // models share identical interpretable feature columns with L2 regularization).
  const categoricalValues: Record<string, string[]> = {};
  for (const col of CATEGORICAL_FEATURES) {
    const uniq = Array.from(
      new Set(cleanedTrain.map((r) => String(r[col])))
    ).sort();
    categoricalValues[col] = uniq;
  }

  const featureNames: string[] = [...NUMERICAL_FEATURES];
  let oneHotCount = 0;
  for (const col of CATEGORICAL_FEATURES) {
    const cats = categoricalValues[col];
    for (const val of cats) {
      featureNames.push(`${col}=${val}`);
      oneHotCount++;
    }
  }

  // Fit StandardScaler strictly on cleaned train rows
  const scalerStats: ScalerStat[] = [];
  for (const col of NUMERICAL_FEATURES) {
    const vals = cleanedTrain.map((r) => Number(r[col]));
    const mean = vals.reduce((a, b) => a + b, 0) / Math.max(1, vals.length);
    const variance =
      vals.reduce((a, b) => a + (b - mean) * (b - mean), 0) / Math.max(1, vals.length);
    const std = Math.sqrt(variance) || 1;
    scalerStats.push({
      feature: col,
      mean: Number(mean.toFixed(4)),
      std: Number(std.toFixed(4)),
      min: Number(Math.min(...vals).toFixed(3)),
      max: Number(Math.max(...vals).toFixed(3)),
      isEngineered: ENGINEERED_NUMERICAL.has(col),
    });
  }

  const imputationStats = auditMissingValues(
    fullRawForAudit,
    numericMedians,
    categoricalModes
  );

  return {
    numericalFeatures: [...NUMERICAL_FEATURES],
    categoricalFeatures: [...CATEGORICAL_FEATURES],
    categoricalValues,
    featureNames,
    numericMedians,
    categoricalModes,
    medianMonthlyCharges,
    scalerStats,
    imputationStats,
    oneHotCount,
  };
}

export function transformCleanedRecord(
  record: CleanedCustomerRecord,
  state: PreprocessorState
): number[] {
  const vector: number[] = [];

  for (let i = 0; i < state.numericalFeatures.length; i++) {
    const col = state.numericalFeatures[i] as keyof CleanedCustomerRecord;
    const rawVal = Number(record[col]);
    const stat = state.scalerStats[i];
    vector.push((rawVal - stat.mean) / (stat.std || 1));
  }

  for (const col of state.categoricalFeatures) {
    const cats = state.categoricalValues[col];
    const current = String(record[col as keyof CleanedCustomerRecord]);
    for (const val of cats) {
      vector.push(current === val ? 1 : 0);
    }
  }

  return vector;
}

export function transformDataset(
  rawRows: RawCustomerRecord[],
  state: PreprocessorState
): { X: number[][]; y: number[]; cleaned: CleanedCustomerRecord[] } {
  const cleaned = rawRows.map((r) =>
    cleanRecord(
      r,
      state.numericMedians,
      state.categoricalModes,
      state.medianMonthlyCharges
    )
  );
  const X = cleaned.map((row) => transformCleanedRecord(row, state));
  const y = cleaned.map((row) => row.Churn);
  return { X, y, cleaned };
}

export function computeEngineeredFeatureStats(
  cleaned: CleanedCustomerRecord[]
): EngineeredFeatureStat[] {
  const bucketize = (
    labels: string[],
    getBucket: (r: CleanedCustomerRecord) => string
  ) => {
    const map = new Map<string, { retained: number; churned: number }>();
    for (const l of labels) map.set(l, { retained: 0, churned: 0 });
    for (const r of cleaned) {
      const b = getBucket(r);
      const entry = map.get(b);
      if (!entry) continue;
      if (r.Churn === 1) entry.churned++;
      else entry.retained++;
    }
    return labels.map((bucket) => {
      const e = map.get(bucket)!;
      const total = e.retained + e.churned;
      return {
        bucket,
        retainedCount: e.retained,
        churnedCount: e.churned,
        total,
        churnRate: total > 0 ? Number(((e.churned / total) * 100).toFixed(1)) : 0,
      };
    });
  };

  return [
    {
      name: 'tenure_group',
      label: 'Tenure Cohort',
      formula: 'pd.cut(tenure, bins=[0, 12, 24, 48, 72])',
      rationale: 'Captures the steep early-lifecycle churn hazard where first-year customers churn far more than multi-year accounts.',
      type: 'categorical',
      distribution: bucketize(['0-12m', '13-24m', '25-48m', '49m+'], (r) => r.tenure_group),
    },
    {
      name: 'avg_monthly_spend',
      label: 'Average Monthly Spend',
      formula: 'TotalCharges / max(tenure, 1)',
      rationale: 'Normalizes cumulative billing by tenure to surface effective historical price paid regardless of account age.',
      type: 'numerical',
      distribution: bucketize(
        ['<$35', '$35–$65', '$65–$90', '$90+'],
        (r) =>
          r.avg_monthly_spend < 35
            ? '<$35'
            : r.avg_monthly_spend < 65
              ? '$35–$65'
              : r.avg_monthly_spend < 90
                ? '$65–$90'
                : '$90+'
      ),
    },
    {
      name: 'spend_velocity_ratio',
      label: 'Spend Velocity Ratio',
      formula: 'MonthlyCharges / max(avg_monthly_spend, 1)',
      rationale: 'Values above 1.08 indicate recent bill increases or expiring promotional discounts — a strong leading churn indicator.',
      type: 'numerical',
      distribution: bucketize(
        ['<0.96', '0.96–1.02', '1.02–1.08', '>1.08'],
        (r) =>
          r.spend_velocity_ratio < 0.96
            ? '<0.96'
            : r.spend_velocity_ratio < 1.02
              ? '0.96–1.02'
              : r.spend_velocity_ratio < 1.08
                ? '1.02–1.08'
                : '>1.08'
      ),
    },
    {
      name: 'service_engagement_count',
      label: 'Service Engagement Count',
      formula: 'sum(security, backup, protection, support, tv, movies == "Yes")',
      rationale: 'Measures switching-cost depth. Accounts bundled with 4+ active add-ons show dramatically lower voluntary attrition.',
      type: 'numerical',
      distribution: bucketize(
        ['0–1 add-ons', '2–3 add-ons', '4–6 add-ons'],
        (r) =>
          r.service_engagement_count <= 1
            ? '0–1 add-ons'
            : r.service_engagement_count <= 3
              ? '2–3 add-ons'
              : '4–6 add-ons'
      ),
    },
    {
      name: 'high_value_at_risk',
      label: 'High-Value Month-to-Month Flag',
      formula: '(Contract == "Month-to-month") & (MonthlyCharges >= train_median)',
      rationale: 'Explicit interaction term isolating high-revenue accounts without lock-in contract protection for prioritized retention.',
      type: 'binary',
      distribution: bucketize(
        ['Standard (0)', 'High-Value M2M (1)'],
        (r) => (r.high_value_at_risk === 1 ? 'High-Value M2M (1)' : 'Standard (0)')
      ),
    },
  ];
}
