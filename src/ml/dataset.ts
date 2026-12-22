import type {
  ContractType,
  InternetServiceType,
  PaymentMethodType,
  RawCustomerRecord,
  YesNo,
} from './types.ts';

/** Deterministic mulberry32 PRNG for reproducible datasets & CV splits. */
export function createRng(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state += 0x6d2b79f5;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normalSample(rng: () => number, mean: number, std: number): number {
  const u1 = Math.max(1e-7, rng());
  const u2 = rng();
  const z = Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
  return mean + z * std;
}

function sigmoid(x: number): number {
  if (x >= 0) {
    const z = Math.exp(-x);
    return 1 / (1 + z);
  }
  const z = Math.exp(x);
  return z / (1 + z);
}

function pickWeighted<T>(rng: () => number, options: Array<[T, number]>): T {
  const r = rng();
  let acc = 0;
  for (const [value, weight] of options) {
    acc += weight;
    if (r <= acc) return value;
  }
  return options[options.length - 1][0];
}

/**
 * Generates a realistic subscription telecom churn dataset modeled after
 * industry Telco Customer Churn distributions (including realistic missingness
 * in TotalCharges, MonthlyCharges, tenure, and TechSupport so preprocessing
 * performs real cleaning and imputation).
 */
export function generateTelcoChurnDataset(
  count = 1200,
  seed = 202604
): RawCustomerRecord[] {
  const rng = createRng(seed);
  const rows: RawCustomerRecord[] = [];

  for (let i = 0; i < count; i++) {
    const idPrefix = String(1000 + Math.floor(rng() * 9000));
    const idSuffix = ['KQXW', 'MNVB', 'TRPL', 'HGFD', 'ZCYJ', 'SRAU'][
      Math.floor(rng() * 6)
    ];
    const customerID = `${idPrefix}-${idSuffix.slice(0, 2)}${String(i).padStart(3, '0')}`;

    const gender: 'Male' | 'Female' = rng() < 0.5 ? 'Male' : 'Female';
    const SeniorCitizen: 0 | 1 = rng() < 0.16 ? 1 : 0;
    const Partner: YesNo = rng() < 0.48 ? 'Yes' : 'No';
    const Dependents: YesNo = Partner === 'Yes' ? (rng() < 0.46 ? 'Yes' : 'No') : rng() < 0.14 ? 'Yes' : 'No';

    const Contract: ContractType = pickWeighted(rng, [
      ['Month-to-month', 0.55],
      ['One year', 0.21],
      ['Two year', 0.24],
    ]);

    // Realistic tenure conditioned on contract duration
    let rawTenure = 1;
    if (Contract === 'Month-to-month') {
      rawTenure = Math.round(Math.pow(rng(), 1.45) * 48);
    } else if (Contract === 'One year') {
      rawTenure = Math.round(10 + rng() * 52);
    } else {
      rawTenure = Math.round(24 + rng() * 48);
    }
    const tenure = Math.max(0, Math.min(72, rawTenure));

    const PhoneService: YesNo = rng() < 0.9 ? 'Yes' : 'No';
    const MultipleLines: 'Yes' | 'No' | 'No phone service' =
      PhoneService === 'No'
        ? 'No phone service'
        : tenure > 18 && rng() < 0.52
          ? 'Yes'
          : rng() < 0.34
            ? 'Yes'
            : 'No';

    const InternetService: InternetServiceType = pickWeighted(rng, [
      ['Fiber optic', 0.44],
      ['DSL', 0.34],
      ['No', 0.22],
    ]);

    const addOn = (baseProb: number): 'Yes' | 'No' | 'No internet service' => {
      if (InternetService === 'No') return 'No internet service';
      const tenureBoost = tenure > 24 ? 0.15 : 0;
      const contractBoost = Contract !== 'Month-to-month' ? 0.14 : -0.05;
      return rng() < Math.max(0.08, Math.min(0.85, baseProb + tenureBoost + contractBoost))
        ? 'Yes'
        : 'No';
    };

    const OnlineSecurity = addOn(0.32);
    const OnlineBackup = addOn(0.36);
    const DeviceProtection = addOn(0.34);
    const TechSupport = addOn(0.3);
    const StreamingTV = addOn(InternetService === 'Fiber optic' ? 0.52 : 0.26);
    const StreamingMovies = addOn(InternetService === 'Fiber optic' ? 0.52 : 0.26);

    const PaperlessBilling: YesNo =
      InternetService === 'Fiber optic'
        ? rng() < 0.72 ? 'Yes' : 'No'
        : rng() < 0.5 ? 'Yes' : 'No';

    const PaymentMethod: PaymentMethodType =
      Contract === 'Month-to-month'
        ? pickWeighted(rng, [
            ['Electronic check', 0.48],
            ['Mailed check', 0.2],
            ['Bank transfer (automatic)', 0.16],
            ['Credit card (automatic)', 0.16],
          ])
        : pickWeighted(rng, [
            ['Electronic check', 0.14],
            ['Mailed check', 0.18],
            ['Bank transfer (automatic)', 0.34],
            ['Credit card (automatic)', 0.34],
          ]);

    // MonthlyCharges derived realistically from selected services
    let monthly = PhoneService === 'Yes' ? 20 : 12;
    if (MultipleLines === 'Yes') monthly += 6;
    if (InternetService === 'DSL') monthly += 26;
    if (InternetService === 'Fiber optic') monthly += 52;
    if (OnlineSecurity === 'Yes') monthly += 5;
    if (OnlineBackup === 'Yes') monthly += 5;
    if (DeviceProtection === 'Yes') monthly += 5;
    if (TechSupport === 'Yes') monthly += 5;
    if (StreamingTV === 'Yes') monthly += 9;
    if (StreamingMovies === 'Yes') monthly += 9;
    monthly += normalSample(rng, 0, 3.8);
    monthly = Number(Math.max(18.25, Math.min(118.75, monthly)).toFixed(2));

    // Historical spend velocity variation (recent price change / promo expiry)
    const promoDiscount =
      Contract === 'Month-to-month' && tenure < 14 && InternetService === 'Fiber optic'
        ? 0.84 + rng() * 0.18
        : 0.94 + rng() * 0.12;
    const totalChargesRaw =
      tenure === 0 ? 0 : Number(Math.max(monthly, monthly * tenure * promoDiscount).toFixed(2));

    // Ground-truth latent churn propensity (non-linear + interaction signal)
    const serviceCount = [
      OnlineSecurity,
      OnlineBackup,
      DeviceProtection,
      TechSupport,
      StreamingTV,
      StreamingMovies,
    ].filter((v) => v === 'Yes').length;

    const avgMonthlyHist = tenure > 0 ? totalChargesRaw / tenure : monthly;
    const spendVelocity = monthly / Math.max(avgMonthlyHist, 1);

    let logit = -2.62;
    if (Contract === 'Month-to-month') logit += 1.42;
    else if (Contract === 'One year') logit -= 0.65;
    else logit -= 1.65;

    if (InternetService === 'Fiber optic') logit += 0.92;
    else if (InternetService === 'No') logit -= 0.78;

    if (PaymentMethod === 'Electronic check') logit += 0.56;
    if (PaymentMethod === 'Credit card (automatic)' || PaymentMethod === 'Bank transfer (automatic)') {
      logit -= 0.25;
    }

    if (PaperlessBilling === 'Yes') logit += 0.28;
    if (SeniorCitizen === 1) logit += 0.34;
    if (Partner === 'No' && Dependents === 'No') logit += 0.22;

    if (OnlineSecurity === 'No') logit += 0.38;
    if (TechSupport === 'No') logit += 0.42;
    if (OnlineBackup === 'No') logit += 0.14;

    // Non-linear tenure effect: steep early churn hazard
    if (tenure <= 6) logit += 0.95;
    else if (tenure <= 12) logit += 0.48;
    else if (tenure <= 24) logit -= 0.08;
    else if (tenure <= 48) logit -= 0.55;
    else logit -= 1.05;

    // Interaction terms that reward tree ensembles and engineered features
    if (Contract === 'Month-to-month' && monthly > 72) logit += 0.52;
    if (spendVelocity > 1.09) logit += 0.68;
    if (serviceCount >= 4 && tenure >= 18) logit -= 0.55;
    if (serviceCount === 0 && InternetService === 'Fiber optic') logit += 0.48;

    logit += (monthly - 64) * 0.014;
    logit += normalSample(rng, 0, 0.78);

    const churnProb = sigmoid(logit);
    const Churn: YesNo = rng() < churnProb ? 'Yes' : 'No';

    // Inject realistic raw-data missingness for preprocessing demo
    const missingTotal =
      tenure === 0 || rng() < 0.019;
    const missingMonthly = rng() < 0.012;
    const missingTech = InternetService !== 'No' && rng() < 0.015;
    const missingTenure = rng() < 0.008;

    rows.push({
      customerID,
      gender,
      SeniorCitizen,
      Partner,
      Dependents,
      tenure: missingTenure ? null : tenure,
      PhoneService,
      MultipleLines,
      InternetService,
      OnlineSecurity,
      OnlineBackup,
      DeviceProtection,
      TechSupport: missingTech ? null : TechSupport,
      StreamingTV,
      StreamingMovies,
      Contract,
      PaperlessBilling,
      PaymentMethod,
      MonthlyCharges: missingMonthly ? null : monthly,
      TotalCharges: missingTotal ? null : totalChargesRaw,
      Churn,
    });
  }

  return rows;
}

export const RAW_CSV_COLUMNS = [
  'customerID',
  'gender',
  'SeniorCitizen',
  'Partner',
  'Dependents',
  'tenure',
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
  'MonthlyCharges',
  'TotalCharges',
  'Churn',
] as const;

export function recordsToCsv<T extends Record<string, unknown>>(
  records: T[],
  columns?: string[]
): string {
  if (records.length === 0) return '';
  const keys = columns ?? Object.keys(records[0]);
  const escapeCell = (val: unknown): string => {
    if (val === null || val === undefined) return '';
    const str = String(val);
    if (/[",\n\r]/.test(str)) {
      return `"${str.replace(/"/g, '""')}"`;
    }
    return str;
  };
  const header = keys.join(',');
  const lines = records.map((row) => keys.map((k) => escapeCell(row[k])).join(','));
  return [header, ...lines].join('\n');
}

function splitCsvLine(line: string): string[] {
  const result: string[] = [];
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
      result.push(current.trim());
      current = '';
    } else {
      current += ch;
    }
  }
  result.push(current.trim());
  return result;
}

export function parseChurnCsv(csvText: string): RawCustomerRecord[] {
  const lines = csvText
    .replace(/\r\n/g, '\n')
    .replace(/\r/g, '\n')
    .split('\n')
    .filter((l) => l.trim().length > 0);
  if (lines.length < 2) {
    throw new Error('CSV must include a header row and at least one customer record.');
  }
  const headers = splitCsvLine(lines[0]);
  const parseNum = (v: string | undefined): number | null => {
    if (v === undefined || v === '' || v.toLowerCase() === 'na' || v.toLowerCase() === 'null') {
      return null;
    }
    const n = Number(v);
    return Number.isFinite(n) ? n : null;
  };
  const records: RawCustomerRecord[] = [];
  for (let i = 1; i < lines.length; i++) {
    const cells = splitCsvLine(lines[i]);
    const row: Record<string, string> = {};
    headers.forEach((h, idx) => {
      row[h] = cells[idx] ?? '';
    });
    const contract = (row.Contract as ContractType) || 'Month-to-month';
    const internet = (row.InternetService as InternetServiceType) || 'Fiber optic';
    const payment = (row.PaymentMethod as PaymentMethodType) || 'Electronic check';
    const churnVal = row.Churn?.trim();
    records.push({
      customerID: row.customerID || `CSV-${String(i).padStart(4, '0')}`,
      gender: row.gender === 'Female' ? 'Female' : 'Male',
      SeniorCitizen: Number(row.SeniorCitizen) === 1 ? 1 : 0,
      Partner: row.Partner === 'Yes' ? 'Yes' : 'No',
      Dependents: row.Dependents === 'Yes' ? 'Yes' : 'No',
      tenure: parseNum(row.tenure),
      PhoneService: row.PhoneService === 'No' ? 'No' : 'Yes',
      MultipleLines:
        row.MultipleLines === 'Yes' || row.MultipleLines === 'No phone service'
          ? row.MultipleLines
          : 'No',
      InternetService:
        internet === 'DSL' || internet === 'No' ? internet : 'Fiber optic',
      OnlineSecurity:
        row.OnlineSecurity === 'Yes' || row.OnlineSecurity === 'No internet service'
          ? row.OnlineSecurity
          : 'No',
      OnlineBackup:
        row.OnlineBackup === 'Yes' || row.OnlineBackup === 'No internet service'
          ? row.OnlineBackup
          : 'No',
      DeviceProtection:
        row.DeviceProtection === 'Yes' || row.DeviceProtection === 'No internet service'
          ? row.DeviceProtection
          : 'No',
      TechSupport: !row.TechSupport
        ? null
        : row.TechSupport === 'Yes' || row.TechSupport === 'No internet service'
          ? row.TechSupport
          : 'No',
      StreamingTV:
        row.StreamingTV === 'Yes' || row.StreamingTV === 'No internet service'
          ? row.StreamingTV
          : 'No',
      StreamingMovies:
        row.StreamingMovies === 'Yes' || row.StreamingMovies === 'No internet service'
          ? row.StreamingMovies
          : 'No',
      Contract:
        contract === 'One year' || contract === 'Two year' ? contract : 'Month-to-month',
      PaperlessBilling: row.PaperlessBilling === 'No' ? 'No' : 'Yes',
      PaymentMethod:
        payment === 'Mailed check' ||
        payment === 'Bank transfer (automatic)' ||
        payment === 'Credit card (automatic)'
          ? payment
          : 'Electronic check',
      MonthlyCharges: parseNum(row.MonthlyCharges),
      TotalCharges: parseNum(row.TotalCharges),
      Churn: churnVal === 'Yes' ? 'Yes' : churnVal === 'No' ? 'No' : undefined,
    });
  }
  return records;
}
