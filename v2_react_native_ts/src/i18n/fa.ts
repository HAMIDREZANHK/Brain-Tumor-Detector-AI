export const CLASS_NAMES_FA: readonly string[] = [
  'سالم (بدون تومور)',
  'گلیوما (Glioma)',
  'مننژیوما (Meningioma)',
  'تومور هیپوفیز (Pituitary)',
] as const;

export const CLASS_DESCRIPTIONS_FA: readonly string[] = [
  'بافت مغزی بدون ضایعه توموری قابل تشخیص در این برش MRI.',
  'گلیوما از سلول‌های گلیال مغز منشأ می‌گیرد و معمولاً حاشیه‌های نامنظم‌تری دارد.',
  'مننژیوما از پرده‌های مننژ اطراف مغز منشأ می‌گیرد و معمولاً مرز مشخص‌تری دارد.',
  'آدنوم هیپوفیز در ناحیه غده هیپوفیز (پایه مغز) تشکیل می‌شود.',
] as const;

const PERSIAN_MAP: Record<string, string> = {
  '0': '۰', '1': '۱', '2': '۲', '3': '۳', '4': '۴',
  '5': '۵', '6': '۶', '7': '۷', '8': '۸', '9': '۹',
};

export function toFaDigits(input: string | number): string {
  return String(input).replace(/[0-9]/g, (d) => PERSIAN_MAP[d] ?? d);
}

export interface BenchmarkRow {
  name: string;
  paramsM: string;
  figshareDice: string;
  figshareClsAcc: string;
  tcgaMedianDice: string;
  ixiSpec: string;
  combinedDice: string;
  highlight?: boolean;
}

export const BENCHMARK_TABLE: BenchmarkRow[] = [
  {
    name: 'ResNet34-TransUNet (مدل اصلی v2)',
    paramsM: '۲۴.۵۰ میلیون',
    figshareDice: '۸۱.۳۰٪',
    figshareClsAcc: '۹۸.۵۲٪',
    tcgaMedianDice: '۸۹.۳۸٪',
    ixiSpec: '۱۰۰٪',
    combinedDice: '۷۹.۱۷٪',
    highlight: true,
  },
  {
    name: 'EfficientNet-B0 + CBAM U-Net',
    paramsM: '۵.۸۰ میلیون',
    figshareDice: '۸۲.۳۲٪',
    figshareClsAcc: '۹۷.۲۳٪',
    tcgaMedianDice: '۸۸.۹۲٪',
    ixiSpec: '۱۰۰٪',
    combinedDice: '۷۸.۹۸٪',
  },
  {
    name: 'nnU-Net-Lite (Res-SE-ASPP)',
    paramsM: '۶.۷۶ میلیون',
    figshareDice: '۷۷.۴۱٪',
    figshareClsAcc: '۹۱.۷۰٪',
    tcgaMedianDice: '۸۶.۷۳٪',
    ixiSpec: '۱۰۰٪',
    combinedDice: '۷۵.۲۲٪',
  },
  {
    name: 'Attention-UNet++ (Nested Dense)',
    paramsM: '۲.۴۲ میلیون',
    figshareDice: '۷۵.۰۵٪',
    figshareClsAcc: '۹۲.۴۴٪',
    tcgaMedianDice: '۸۴.۶۱٪',
    ixiSpec: '۱۰۰٪',
    combinedDice: '۷۳.۵۰٪',
  },
  {
    name: 'Ultralytics YOLO26x-seg (Baseline)',
    paramsM: '۷۰.۴۸ میلیون',
    figshareDice: '۳۷.۶۰٪',
    figshareClsAcc: '—',
    tcgaMedianDice: '۹۰.۶۸٪',
    ixiSpec: '۱۰۰٪',
    combinedDice: '۵۹.۶۸٪',
  },
];
