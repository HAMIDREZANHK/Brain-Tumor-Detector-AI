import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Image,
  ScrollView,
  StyleSheet,
  Text,
  TouchableOpacity,
  View,
} from 'react-native';
import {
  BENCHMARK_TABLE,
  CLASS_DESCRIPTIONS_FA,
  CLASS_NAMES_FA,
  toFaDigits,
} from './i18n/fa';
import {
  BrainTumorOnnxEngine,
  RawInferenceResult,
  RenderedVisuals,
  buildCompositeReportDataUrl,
  renderVisuals,
} from './inference/onnxEngine';

type TabKey = 'diagnose' | 'history' | 'model';
type ThemeMode = 'dark' | 'light';
type ViewMode = 'grid' | 'orig' | 'overlay' | 'heatmap';

interface HistoryItem {
  id: string;
  fileName: string;
  timestampFa: string;
  hasTumor: boolean;
  clsNameFa: string;
  areaPct: number;
  origDataUrl: string;
  rawResult: RawInferenceResult;
}

const PALETTES = {
  dark: {
    bg: '#05040a',
    surface: '#0c0916',
    card: '#120d21',
    cardElevated: '#18112d',
    border: '#3b1d66',
    borderSoft: '#261442',
    text: '#f5f3ff',
    subtext: '#c4b5fd',
    muted: '#8b7aa8',
    accent: '#c084fc',
    neon: '#a855f7',
    accentBg: '#6b21a8',
    primary: '#9333ea',
    dangerBg: '#3b071e',
    dangerBorder: '#f43f5e',
    dangerText: '#fecdd3',
    safeBg: '#052e22',
    safeBorder: '#10b981',
    safeText: '#a7f3d0',
    viewportBg: '#030207',
    barTrack: '#1f1535',
    warnBg: '#140c24',
    warnText: '#e9d5ff',
  },
  light: {
    bg: '#f5f3ff',
    surface: '#ffffff',
    card: '#ffffff',
    cardElevated: '#faf5ff',
    border: '#d8b4fe',
    borderSoft: '#e9d5ff',
    text: '#1e1033',
    subtext: '#5b21b6',
    muted: '#7c3aed',
    accent: '#9333ea',
    neon: '#7c3aed',
    accentBg: '#6b21a8',
    primary: '#7c3aed',
    dangerBg: '#fef2f2',
    dangerBorder: '#ef4444',
    dangerText: '#991b1b',
    safeBg: '#ecfdf5',
    safeBorder: '#10b981',
    safeText: '#065f46',
    viewportBg: '#090612',
    barTrack: '#ede9fe',
    warnBg: '#faf5ff',
    warnText: '#6b21a8',
  },
};

export default function App() {
  const [themeMode, setThemeMode] = useState<ThemeMode>('dark');
  const [activeTab, setActiveTab] = useState<TabKey>('diagnose');
  const [viewMode, setViewMode] = useState<ViewMode>('grid');
  const [modelState, setModelState] = useState<'loading' | 'ready' | 'error'>('loading');
  const [modelError, setModelError] = useState<string>('');

  const [fileName, setFileName] = useState<string>('');
  const [selectedUrl, setSelectedUrl] = useState<string | null>(null);
  const [isAnalyzing, setIsAnalyzing] = useState<boolean>(false);
  const [isDragging, setIsDragging] = useState<boolean>(false);

  const [threshold, setThreshold] = useState<number>(0.5);
  const [opacity, setOpacity] = useState<number>(0.48);
  const [useTta, setUseTta] = useState<boolean>(true);

  const [rawResult, setRawResult] = useState<RawInferenceResult | null>(null);
  const [history, setHistory] = useState<HistoryItem[]>([]);
  const [statusNotice, setStatusNotice] = useState<string>('');

  const engineRef = useRef<BrainTumorOnnxEngine | null>(null);
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const colors = PALETTES[themeMode];

  useEffect(() => {
    let cancelled = false;
    const engine = new BrainTumorOnnxEngine();
    engineRef.current = engine;
    engine
      .load()
      .then(() => {
        if (!cancelled) setModelState('ready');
      })
      .catch((err) => {
        if (!cancelled) {
          setModelState('error');
          setModelError(err?.message || String(err));
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const visuals: RenderedVisuals | null = useMemo(() => {
    if (!rawResult) return null;
    return renderVisuals(rawResult, threshold, opacity);
  }, [rawResult, threshold, opacity]);

  const runAnalysis = useCallback(
    async (imgUrl: string, name: string, ttaFlag: boolean) => {
      if (!engineRef.current || modelState !== 'ready') return;
      setIsAnalyzing(true);
      setStatusNotice('');
      try {
        const res = await engineRef.current.predictFromUrl(imgUrl, ttaFlag);
        setRawResult(res);
        const vis = renderVisuals(res, threshold, opacity);
        const now = new Date();
        const ts = toFaDigits(
          `${String(now.getHours()).padStart(2, '0')}:${String(now.getMinutes()).padStart(2, '0')}:${String(
            now.getSeconds()
          ).padStart(2, '0')}`
        );
        setHistory((prev) => [
          {
            id: `${Date.now()}`,
            fileName: name,
            timestampFa: ts,
            hasTumor: vis.hasTumor,
            clsNameFa: vis.tumorClsNameFa,
            areaPct: vis.areaPct,
            origDataUrl: res.origDataUrl,
            rawResult: res,
          },
          ...prev.slice(0, 19),
        ]);
      } catch (err: any) {
        setStatusNotice(`خطا در تحلیل تصویر: ${err?.message || String(err)}`);
      } finally {
        setIsAnalyzing(false);
      }
    },
    [modelState, threshold, opacity]
  );

  const handleFile = useCallback(
    (file: File) => {
      const url = URL.createObjectURL(file);
      setFileName(file.name);
      setSelectedUrl(url);
      setActiveTab('diagnose');
      if (modelState === 'ready') {
        runAnalysis(url, file.name, useTta);
      }
    },
    [modelState, runAnalysis, useTta]
  );

  const handleDemoLoad = useCallback(
    (kind: 'tumor' | 'healthy') => {
      const url = kind === 'tumor' ? './samples/demo_tumor.png' : './samples/demo_healthy.png';
      const label = kind === 'tumor' ? 'نمونه آزمایشی — تومور گلیوما' : 'نمونه آزمایشی — مغز سالم';
      setFileName(label);
      setSelectedUrl(url);
      setActiveTab('diagnose');
      if (modelState === 'ready') {
        runAnalysis(url, label, useTta);
      }
    },
    [modelState, runAnalysis, useTta]
  );

  const handleSaveReport = useCallback(async () => {
    if (!rawResult || !visuals) return;
    const composite = await buildCompositeReportDataUrl(
      rawResult.origDataUrl,
      visuals.overlayDataUrl,
      visuals.heatmapDataUrl
    );
    const outName = `${(fileName || 'mri').replace(/\.[^.]+$/, '')}_report_v2.png`;
    if (window.electronAPI?.saveReportPng) {
      const saved = await window.electronAPI.saveReportPng(composite, outName);
      if (saved) setStatusNotice(`گزارش تصویری با موفقیت ذخیره شد: ${saved}`);
    } else {
      const a = document.createElement('a');
      a.href = composite;
      a.download = outName;
      a.click();
      setStatusNotice('گزارش تصویری ذخیره شد.');
    }
  }, [rawResult, visuals, fileName]);

  const onDragOver = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(true);
  };
  const onDragLeave = () => setIsDragging(false);
  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setIsDragging(false);
    const file = e.dataTransfer.files?.[0];
    if (file && file.type.startsWith('image/')) {
      handleFile(file);
    }
  };

  return (
    <div
      className={themeMode === 'dark' ? 'pro-shell' : ''}
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
      style={{
        minHeight: '100vh',
        backgroundColor: colors.bg,
        color: colors.text,
        display: 'flex',
        flexDirection: 'column',
        direction: 'rtl',
      }}
    >
      <input
        ref={fileInputRef}
        type="file"
        accept="image/png,image/jpeg,image/bmp,image/tiff,image/webp"
        style={{ display: 'none' }}
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) handleFile(f);
          e.target.value = '';
        }}
      />

      {/* Top Navigation Bar */}
      <View
        style={[
          styles.header,
          { backgroundColor: colors.surface, borderBottomColor: colors.border },
        ]}
      >
        <View style={styles.brandRow}>
          <View
            style={[
              styles.logoBadge,
              { backgroundColor: '#ffffff', borderWidth: 2, borderColor: colors.neon },
            ]}
          >
            <Image source={{ uri: './logo.png' }} style={{ width: 42, height: 42 }} resizeMode="contain" />
          </View>
          <View>
            <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>
              <Text style={[styles.appTitle, { color: colors.text }]}>
                سامانه هوشمند تشخیص تومور مغزی MRI
              </Text>
              <View style={[styles.verChip, { backgroundColor: colors.primary }]}>
                <Text style={{ color: '#ffffff', fontSize: 10.5, fontWeight: '800' }}>v2.0 PRO</Text>
              </View>
            </View>
            <Text style={[styles.appSub, { color: colors.subtext }]}>
              RESIDENT TRACE  •  معماری ResNet34-TransUNet  •  طراحی و توسعه داده شده توسط حمیدرضا نباتی حسن کیاده
            </Text>
          </View>
        </View>

        <View style={styles.navRow}>
          {(
            [
              ['diagnose', '🔬 تشخیص هوشمند'],
              ['history', `🗂 تاریخچه (${toFaDigits(history.length)})`],
              ['model', '📊 معماری و نتایج علمی'],
            ] as [TabKey, string][]
          ).map(([key, label]) => {
            const active = activeTab === key;
            return (
              <TouchableOpacity
                key={key}
                onPress={() => setActiveTab(key)}
                style={[
                  styles.navBtn,
                  {
                    backgroundColor: active ? colors.primary : colors.card,
                    borderColor: active ? colors.accent : colors.border,
                  },
                ]}
              >
                <Text style={[styles.navBtnText, { color: active ? '#ffffff' : colors.subtext }]}>
                  {label}
                </Text>
              </TouchableOpacity>
            );
          })}

          <TouchableOpacity
            onPress={() => setThemeMode((m) => (m === 'dark' ? 'light' : 'dark'))}
            style={[styles.themeBtn, { borderColor: colors.border, backgroundColor: colors.card }]}
          >
            <Text style={{ color: colors.text, fontSize: 12.5, fontWeight: '600' }}>
              {themeMode === 'dark' ? '☀️ روشن' : '🌙 مشکی-نئون'}
            </Text>
          </TouchableOpacity>

          <View
            style={[
              styles.statusPill,
              {
                backgroundColor:
                  modelState === 'ready'
                    ? colors.safeBg
                    : modelState === 'error'
                    ? colors.dangerBg
                    : colors.warnBg,
                borderColor:
                  modelState === 'ready'
                    ? colors.safeBorder
                    : modelState === 'error'
                    ? colors.dangerBorder
                    : colors.border,
              },
            ]}
          >
            <Text
              style={{
                fontSize: 11.5,
                fontWeight: '700',
                color:
                  modelState === 'ready'
                    ? colors.safeText
                    : modelState === 'error'
                    ? colors.dangerText
                    : colors.warnText,
              }}
            >
              {modelState === 'ready'
                ? '● موتور ONNX آماده'
                : modelState === 'error'
                ? '● خطای مدل'
                : '◌ بارگذاری مدل...'}
            </Text>
          </View>
        </View>
      </View>

      {/* Main Content */}
      <ScrollView style={{ flex: 1 }} contentContainerStyle={styles.mainContainer}>
        {modelState === 'error' && (
          <View style={[styles.alertBox, { backgroundColor: colors.dangerBg, borderColor: colors.dangerBorder }]}>
            <Text style={{ color: colors.dangerText, fontWeight: '700' }}>
              خطا در بارگذاری مدل ONNX: {modelError}
            </Text>
          </View>
        )}

        {activeTab === 'diagnose' && (
          <View style={styles.diagnoseGrid}>
            {/* Right Sidebar: Controls & Diagnosis Report */}
            <View style={[styles.sidebar, { backgroundColor: colors.card, borderColor: colors.border }]}>
              <TouchableOpacity
                onPress={() => fileInputRef.current?.click()}
                style={[styles.primaryBtn, { backgroundColor: colors.primary }]}
              >
                <Text style={styles.btnText}>📂  انتخاب تصویر MRI از سیستم</Text>
              </TouchableOpacity>

              <View style={styles.demoRow}>
                <TouchableOpacity
                  disabled={modelState !== 'ready' || isAnalyzing}
                  onPress={() => handleDemoLoad('tumor')}
                  style={[styles.demoBtn, { borderColor: colors.border, backgroundColor: colors.cardElevated }]}
                >
                  <Text style={[styles.demoBtnText, { color: colors.text }]}>🧪 نمونه تومور</Text>
                </TouchableOpacity>
                <TouchableOpacity
                  disabled={modelState !== 'ready' || isAnalyzing}
                  onPress={() => handleDemoLoad('healthy')}
                  style={[styles.demoBtn, { borderColor: colors.border, backgroundColor: colors.cardElevated }]}
                >
                  <Text style={[styles.demoBtnText, { color: colors.text }]}>✅ نمونه سالم</Text>
                </TouchableOpacity>
              </View>

              <View style={styles.actionRow}>
                <TouchableOpacity
                  disabled={!selectedUrl || modelState !== 'ready' || isAnalyzing}
                  onPress={() => selectedUrl && runAnalysis(selectedUrl, fileName, useTta)}
                  style={[
                    styles.secondaryBtn,
                    {
                      backgroundColor: selectedUrl && modelState === 'ready' ? '#059669' : colors.barTrack,
                      flex: 1,
                    },
                  ]}
                >
                  <Text style={styles.btnText}>
                    {isAnalyzing ? '⏳ در حال تحلیل...' : '🔍 تحلیل مجدد'}
                  </Text>
                </TouchableOpacity>

                <TouchableOpacity
                  disabled={!visuals}
                  onPress={handleSaveReport}
                  style={[
                    styles.secondaryBtn,
                    {
                      backgroundColor: visuals ? colors.accentBg : colors.barTrack,
                      flex: 1,
                    },
                  ]}
                >
                  <Text style={styles.btnText}>💾 ذخیره گزارش</Text>
                </TouchableOpacity>
              </View>

              {/* Tuning Controls */}
              <View style={[styles.innerBox, { backgroundColor: colors.surface, borderColor: colors.borderSoft }]}>
                <Text style={[styles.miniHeader, { color: colors.accent }]}>⚙️ تنظیمات دقیق تشخیص</Text>

                <View style={styles.sliderHeader}>
                  <Text style={[styles.smallLabel, { color: colors.subtext }]}>آستانه حساسیت (Threshold):</Text>
                  <Text style={[styles.monoVal, { color: colors.accent }]}>{toFaDigits(threshold.toFixed(2))}</Text>
                </View>
                <input
                  type="range"
                  min={20}
                  max={85}
                  value={Math.round(threshold * 100)}
                  onChange={(e) => setThreshold(Number(e.target.value) / 100)}
                  style={{ width: '100%' }}
                />

                <View style={[styles.sliderHeader, { marginTop: 6 }]}>
                  <Text style={[styles.smallLabel, { color: colors.subtext }]}>شفافیت پوشش تومور:</Text>
                  <Text style={[styles.monoVal, { color: colors.accent }]}>
                    {toFaDigits(`${Math.round(opacity * 100)}٪`)}
                  </Text>
                </View>
                <input
                  type="range"
                  min={20}
                  max={80}
                  value={Math.round(opacity * 100)}
                  onChange={(e) => setOpacity(Number(e.target.value) / 100)}
                  style={{ width: '100%' }}
                />

                <TouchableOpacity onPress={() => setUseTta((v) => !v)} style={styles.checkboxRow}>
                  <Text style={{ fontSize: 16, color: colors.accent }}>{useTta ? '☑' : '☐'}</Text>
                  <Text style={[styles.smallLabel, { color: colors.text }]}>
                    دقت بالاتر با بررسی تقارن افقی (TTA)
                  </Text>
                </TouchableOpacity>
              </View>

              {/* Diagnostic Result Panel */}
              <View style={[styles.innerBox, { backgroundColor: colors.surface, borderColor: colors.borderSoft }]}>
                <Text style={[styles.miniHeader, { color: colors.accent }]}>🧠 گزارش تحلیل هوش مصنوعی</Text>

                {isAnalyzing ? (
                  <View style={styles.loadingBox}>
                    <ActivityIndicator size="small" color={colors.accent} />
                    <Text style={{ color: colors.subtext, marginTop: 8, fontSize: 12 }}>
                      در حال پردازش شبکه ResNet34-TransUNet...
                    </Text>
                  </View>
                ) : visuals && rawResult ? (
                  <>
                    <View
                      style={[
                        styles.verdictBadge,
                        {
                          backgroundColor: visuals.hasTumor ? colors.dangerBg : colors.safeBg,
                          borderColor: visuals.hasTumor ? colors.dangerBorder : colors.safeBorder,
                        },
                      ]}
                    >
                      <Text
                        style={{
                          fontSize: 14.5,
                          fontWeight: '800',
                          color: visuals.hasTumor ? colors.dangerText : colors.safeText,
                          textAlign: 'center',
                        }}
                      >
                        {visuals.hasTumor
                          ? '⚠️  تومور مغزی شناسایی شد'
                          : '✓  تومور مغزی مشاهده نشد (سالم)'}
                      </Text>
                    </View>

                    <Text style={[styles.descText, { color: colors.subtext }]}>
                      {CLASS_DESCRIPTIONS_FA[visuals.tumorClsId]}
                    </Text>

                    <Text style={[styles.smallLabel, { color: colors.muted, marginTop: 4, marginBottom: 6 }]}>
                      توزیع احتمال کلاس‌های چهارگانه:
                    </Text>
                    {CLASS_NAMES_FA.map((cname, idx) => {
                      const pct = rawResult.clsProbs[idx] * 100;
                      const isTop = idx === visuals.tumorClsId;
                      return (
                        <View key={cname} style={{ marginBottom: 8 }}>
                          <View style={styles.sliderHeader}>
                            <Text
                              style={{
                                fontSize: 12,
                                color: isTop ? colors.text : colors.subtext,
                                fontWeight: isTop ? '700' : '400',
                              }}
                            >
                              {cname}
                            </Text>
                            <Text style={{ fontSize: 12, fontWeight: '700', color: colors.accent }}>
                              {toFaDigits(`${pct.toFixed(1)}٪`)}
                            </Text>
                          </View>
                          <View style={[styles.barTrack, { backgroundColor: colors.barTrack }]}>
                            <View
                              style={[
                                styles.barFill,
                                {
                                  width: `${Math.min(100, Math.max(1, pct))}%` as any,
                                  backgroundColor: idx === 0 ? '#10b981' : '#a855f7',
                                },
                              ]}
                            />
                          </View>
                        </View>
                      );
                    })}
                  </>
                ) : (
                  <Text style={{ color: colors.muted, textAlign: 'center', paddingVertical: 18, fontSize: 12.5 }}>
                    تصویر MRI را انتخاب یا روی صفحه رها کنید، یا از دکمه‌های نمونه آزمایشی استفاده نمایید.
                  </Text>
                )}
              </View>

              {statusNotice ? (
                <Text style={{ color: colors.accent, fontSize: 12, textAlign: 'center' }}>{statusNotice}</Text>
              ) : null}
            </View>

            {/* Left Workspace: KPI Strip + Mode Switcher + Viewports + Legend */}
            <View style={styles.viewportsArea}>
              {/* 4-Card Clinical KPI Telemetry Strip */}
              <View style={styles.kpiRow}>
                <KpiCard
                  label="وضعیت تشخیص"
                  value={visuals ? (visuals.hasTumor ? 'دارای تومور' : 'سالم') : '—'}
                  valueColor={visuals ? (visuals.hasTumor ? '#fb7185' : '#34d399') : colors.muted}
                  colors={colors}
                />
                <KpiCard
                  label="کلاس احتمالی"
                  value={visuals ? visuals.tumorClsNameFa : '—'}
                  valueColor={colors.accent}
                  colors={colors}
                />
                <KpiCard
                  label="مساحت ناحیه تومور"
                  value={visuals ? toFaDigits(`${visuals.areaPct.toFixed(2)}٪`) : '—'}
                  subValue={visuals ? toFaDigits(`${visuals.areaPx.toLocaleString()} پیکسل`) : ''}
                  valueColor={colors.text}
                  colors={colors}
                />
                <KpiCard
                  label="زمان پردازش (CPU)"
                  value={rawResult ? toFaDigits(`${Math.round(rawResult.elapsedMs)} ms`) : '—'}
                  subValue={visuals ? toFaDigits(`حداکثر احتمال: ${(visuals.maxProb * 100).toFixed(0)}٪`) : ''}
                  valueColor={colors.accent}
                  colors={colors}
                />
              </View>

              {/* Toolbar: Drag hint + View Mode Switcher */}
              <View
                style={[
                  styles.toolbarBar,
                  {
                    backgroundColor: isDragging ? colors.primary : colors.card,
                    borderColor: isDragging ? colors.accent : colors.border,
                  },
                ]}
              >
                <Text style={{ color: isDragging ? '#ffffff' : colors.subtext, fontSize: 12.5, flex: 1 }}>
                  {isDragging
                    ? '📥 تصویر MRI را اینجا رها کنید...'
                    : fileName
                    ? `📄 فایل فعال: ${fileName}`
                    : '💡 تصویر MRI (PNG, JPG, BMP, TIFF) را بکشید و رها کنید یا از پنل راست انتخاب کنید.'}
                </Text>

                <View style={styles.modeSwitchRow}>
                  {(
                    [
                      ['grid', '⊞ نمای ۳ پنله'],
                      ['overlay', '🎯 زوم تشخیص'],
                      ['heatmap', '🔥 زوم حرارتی'],
                      ['orig', '🖼 زوم اصلی'],
                    ] as [ViewMode, string][]
                  ).map(([mKey, mLbl]) => {
                    const active = viewMode === mKey;
                    return (
                      <TouchableOpacity
                        key={mKey}
                        onPress={() => setViewMode(mKey)}
                        style={[
                          styles.modeBtn,
                          {
                            backgroundColor: active ? colors.primary : colors.surface,
                            borderColor: active ? colors.accent : colors.borderSoft,
                          },
                        ]}
                      >
                        <Text style={{ fontSize: 11.5, fontWeight: '700', color: active ? '#fff' : colors.subtext }}>
                          {mLbl}
                        </Text>
                      </TouchableOpacity>
                    );
                  })}
                </View>
              </View>

              {/* Image Viewports */}
              {viewMode === 'grid' ? (
                <View style={styles.cardsRow}>
                  <ViewportCard
                    title="۱. تصویر اصلی MRI"
                    imageUri={rawResult?.origDataUrl || selectedUrl}
                    placeholder="تصویر اصلی اینجا نمایش داده می‌شود"
                    colors={colors}
                    height={365}
                    onPress={() => selectedUrl && setViewMode('orig')}
                  />
                  <ViewportCard
                    title="۲. ناحیه تومور + کادر تشخیص"
                    imageUri={visuals?.overlayDataUrl || null}
                    placeholder="مرز فیروزه‌ای و کادر زرد اطراف تومور"
                    colors={colors}
                    height={365}
                    onPress={() => visuals && setViewMode('overlay')}
                  />
                  <ViewportCard
                    title="۳. نقشه حرارتی احتمال"
                    imageUri={visuals?.heatmapDataUrl || null}
                    placeholder="توزیع احتمال پیکسل‌به‌پیکسل"
                    colors={colors}
                    height={365}
                    onPress={() => visuals && setViewMode('heatmap')}
                  />
                </View>
              ) : (
                <ViewportCard
                  title={
                    viewMode === 'overlay'
                      ? 'نمای بزرگ — ناحیه تومور و کادر تشخیص (برای بازگشت روی «نمای ۳ پنله» کلیک کنید)'
                      : viewMode === 'heatmap'
                      ? 'نمای بزرگ — نقشه حرارتی احتمال تومور'
                      : 'نمای بزرگ — تصویر اصلی MRI'
                  }
                  imageUri={
                    viewMode === 'overlay'
                      ? visuals?.overlayDataUrl || null
                      : viewMode === 'heatmap'
                      ? visuals?.heatmapDataUrl || null
                      : rawResult?.origDataUrl || selectedUrl
                  }
                  placeholder="تصویری برای نمایش وجود ندارد"
                  colors={colors}
                  height={460}
                  onPress={() => setViewMode('grid')}
                />
              )}

              {/* Clinical Color Legend */}
              <View style={[styles.legendBar, { backgroundColor: colors.card, borderColor: colors.borderSoft }]}>
                <LegendDot color="#00f5ff" label="خط فیروزه‌ای: مرز دقیق تومور" colors={colors} />
                <LegendDot color="#facc15" label="کادر زرد: محدوده شناسایی‌شده" colors={colors} />
                <LegendDot color="#ff3848" label="پوشش قرمز: بافت مشکوک به تومور" colors={colors} />
                <LegendDot color="#a855f7" label="برای بزرگ‌نمایی روی هر تصویر کلیک کنید" colors={colors} />
              </View>
            </View>
          </View>
        )}

        {activeTab === 'history' && (
          <View style={[styles.panelCard, { backgroundColor: colors.card, borderColor: colors.border }]}>
            <Text style={[styles.panelTitle, { color: colors.text }]}>تاریخچه تصاویر بررسی‌شده در این نشست</Text>
            {history.length === 0 ? (
              <Text style={{ color: colors.subtext, paddingVertical: 28, textAlign: 'center' }}>
                هنوز هیچ تصویری تحلیل نشده است. از تب «تشخیص هوشمند» یک تصویر MRI بارگذاری کنید.
              </Text>
            ) : (
              <View style={styles.historyGrid}>
                {history.map((item) => (
                  <TouchableOpacity
                    key={item.id}
                    onPress={() => {
                      setFileName(item.fileName);
                      setSelectedUrl(item.origDataUrl);
                      setRawResult(item.rawResult);
                      setActiveTab('diagnose');
                    }}
                    style={[styles.historyCard, { backgroundColor: colors.surface, borderColor: colors.border }]}
                  >
                    <Image source={{ uri: item.origDataUrl }} style={styles.historyThumb} resizeMode="cover" />
                    <View style={{ flex: 1 }}>
                      <Text style={{ color: colors.text, fontWeight: '700', fontSize: 13 }} numberOfLines={1}>
                        {item.fileName}
                      </Text>
                      <Text
                        style={{
                          color: item.hasTumor ? '#fb7185' : '#34d399',
                          fontWeight: '700',
                          fontSize: 12,
                          marginTop: 4,
                        }}
                      >
                        {item.hasTumor ? `⚠️ ${item.clsNameFa}` : '✓ سالم (بدون تومور)'}
                      </Text>
                      <Text style={{ color: colors.subtext, fontSize: 11, marginTop: 4 }}>
                        مساحت: {toFaDigits(`${item.areaPct.toFixed(2)}٪`)} • ساعت {item.timestampFa}
                      </Text>
                    </View>
                  </TouchableOpacity>
                ))}
              </View>
            )}
          </View>
        )}

        {activeTab === 'model' && (
          <View style={[styles.panelCard, { backgroundColor: colors.card, borderColor: colors.border }]}>
            <Text style={[styles.panelTitle, { color: colors.text }]}>
              معماری شبکه عصبی و مقایسه علمی روی داده‌های آزمایشی مستقل (Leak-Free)
            </Text>
            <Text style={{ color: colors.subtext, lineHeight: 24, marginBottom: 14 }}>
              این سامانه از معماری ترکیبی ResNet34-TransUNet استفاده می‌کند که شامل رمزگذار پیش‌آموزش‌دیده ResNet-34،
              تنگنای ترنسفورمر دوبعدی (2D Multi-Head Self-Attention) برای درک تقارن دو نیمکره مغز، و رمزگشای U-Net مجهز
              به توجه فضایی-کانالی (scSE) است. مدل روی سه مجموعه داده بین‌المللی Figshare، TCGA-LGG و IXI با تفکیک
              کامل بیماران و همچنین آموزش تکمیلی روی ۹٬۶۵۰ تصویر طبقه‌بندی MRI آموزش و ارزیابی شده است.
            </Text>

            <View
              style={{
                backgroundColor: colors.surface,
                borderColor: colors.neon,
                borderWidth: 1.5,
                borderRadius: 14,
                paddingVertical: 14,
                paddingHorizontal: 18,
                marginBottom: 18,
                flexDirection: 'row',
                alignItems: 'center',
                justifyContent: 'center',
                gap: 16,
              }}
            >
              <View style={{ backgroundColor: '#ffffff', borderRadius: 12, padding: 6, borderWidth: 2, borderColor: colors.neon }}>
                <Image source={{ uri: './logo.png' }} style={{ width: 52, height: 52 }} resizeMode="contain" />
              </View>
              <View>
                <Text style={{ color: colors.accent, fontWeight: '800', fontSize: 14.5 }}>
                  طراحی و توسعه داده شده توسط حمیدرضا نباتی حسن کیاده
                </Text>
                <Text style={{ color: colors.subtext, fontSize: 12, marginTop: 3 }}>
                  RESIDENT TRACE GAME STUDIO  •  دانشگاه آزاد اسلامی واحد رشت  •  استاد مربوطه: دکتر محمد مهدی دلیری
                </Text>
              </View>
            </View>

            <View style={[styles.tableBox, { borderColor: colors.border }]}>
              <View style={[styles.tableRow, { backgroundColor: colors.surface, borderBottomColor: colors.border }]}>
                <Text style={[styles.th, { flex: 2.2, color: colors.accent }]}>معماری مدل</Text>
                <Text style={[styles.th, { flex: 1, color: colors.accent }]}>پارامترها</Text>
                <Text style={[styles.th, { flex: 1, color: colors.accent }]}>Figshare Dice</Text>
                <Text style={[styles.th, { flex: 1, color: colors.accent }]}>دقت کلاس‌بندی</Text>
                <Text style={[styles.th, { flex: 1, color: colors.accent }]}>TCGA Median</Text>
                <Text style={[styles.th, { flex: 1, color: colors.accent }]}>IXI سالم</Text>
                <Text style={[styles.th, { flex: 1, color: colors.accent }]}>میانگین کل</Text>
              </View>
              {BENCHMARK_TABLE.map((row) => (
                <View
                  key={row.name}
                  style={[
                    styles.tableRow,
                    {
                      backgroundColor: row.highlight ? colors.cardElevated : 'transparent',
                      borderBottomColor: colors.borderSoft,
                    },
                  ]}
                >
                  <Text style={[styles.td, { flex: 2.2, color: colors.text, fontWeight: row.highlight ? '700' : '400' }]}>
                    {row.name}
                  </Text>
                  <Text style={[styles.td, { flex: 1, color: colors.subtext }]}>{row.paramsM}</Text>
                  <Text style={[styles.td, { flex: 1, color: colors.text }]}>{row.figshareDice}</Text>
                  <Text style={[styles.td, { flex: 1, color: colors.text }]}>{row.figshareClsAcc}</Text>
                  <Text style={[styles.td, { flex: 1, color: colors.text }]}>{row.tcgaMedianDice}</Text>
                  <Text style={[styles.td, { flex: 1, color: '#10b981', fontWeight: '700' }]}>{row.ixiSpec}</Text>
                  <Text style={[styles.td, { flex: 1, color: colors.accent, fontWeight: '700' }]}>
                    {row.combinedDice}
                  </Text>
                </View>
              ))}
            </View>
          </View>
        )}
      </ScrollView>

      {/* Footer */}
      <View style={[styles.footer, { backgroundColor: colors.warnBg, borderTopColor: colors.border }]}>
        <Text style={{ color: colors.warnText, fontSize: 11.5, textAlign: 'center' }}>
          ⚠️ توجه پزشکی: این نرم‌افزار ابزار کمک‌تشخیصی پژوهشی و دانشگاهی مبتنی بر هوش مصنوعی است و جایگزین تشخیص پزشک متخصص رادیولوژی نمی‌شود.
        </Text>
        <Text style={{ color: colors.accent, fontSize: 11.5, fontWeight: '700', textAlign: 'center', marginTop: 3 }}>
          طراحی و توسعه داده شده توسط حمیدرضا نباتی حسن کیاده  •  RESIDENT TRACE
        </Text>
      </View>
    </div>
  );
}

function KpiCard({
  label,
  value,
  subValue,
  valueColor,
  colors,
}: {
  label: string;
  value: string;
  subValue?: string;
  valueColor: string;
  colors: typeof PALETTES.dark;
}) {
  return (
    <View style={[styles.kpiCard, { backgroundColor: colors.card, borderColor: colors.border }]}>
      <Text style={{ fontSize: 11, color: colors.muted }}>{label}</Text>
      <Text style={{ fontSize: 15, fontWeight: '800', color: valueColor, marginTop: 4 }} numberOfLines={1}>
        {value}
      </Text>
      {subValue ? (
        <Text style={{ fontSize: 10.5, color: colors.subtext, marginTop: 2 }}>{subValue}</Text>
      ) : null}
    </View>
  );
}

function LegendDot({ color, label, colors }: { color: string; label: string; colors: typeof PALETTES.dark }) {
  return (
    <View style={{ flexDirection: 'row', alignItems: 'center', gap: 6 }}>
      <View style={{ width: 10, height: 10, borderRadius: 5, backgroundColor: color }} />
      <Text style={{ fontSize: 11.5, color: colors.subtext }}>{label}</Text>
    </View>
  );
}

function ViewportCard({
  title,
  imageUri,
  placeholder,
  colors,
  height,
  onPress,
}: {
  title: string;
  imageUri: string | null;
  placeholder: string;
  colors: typeof PALETTES.dark;
  height: number;
  onPress?: () => void;
}) {
  return (
    <TouchableOpacity
      activeOpacity={0.9}
      onPress={onPress}
      style={[styles.viewportCard, { backgroundColor: colors.card, borderColor: colors.border }]}
    >
      <Text style={[styles.cardTitle, { color: colors.accent }]}>{title}</Text>
      <View
        style={[
          styles.viewportFrame,
          { height, backgroundColor: colors.viewportBg, borderColor: colors.borderSoft },
        ]}
      >
        {imageUri ? (
          <Image source={{ uri: imageUri }} style={styles.viewportImage} resizeMode="contain" />
        ) : (
          <Text style={{ color: '#6b5a8a', fontSize: 12.5, textAlign: 'center', paddingHorizontal: 16 }}>
            {placeholder}
          </Text>
        )}
      </View>
    </TouchableOpacity>
  );
}

const styles = StyleSheet.create({
  header: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingHorizontal: 20,
    paddingVertical: 11,
    borderBottomWidth: 1,
    gap: 12,
  },
  brandRow: { flexDirection: 'row', alignItems: 'center', gap: 12 },
  logoBadge: {
    width: 50,
    height: 50,
    borderRadius: 13,
    alignItems: 'center',
    justifyContent: 'center',
    overflow: 'hidden',
  },
  verChip: { paddingHorizontal: 7, paddingVertical: 2, borderRadius: 6 },
  appTitle: { fontSize: 17.5, fontWeight: '800' },
  appSub: { fontSize: 11.5, marginTop: 3 },
  navRow: { flexDirection: 'row', flexWrap: 'wrap', alignItems: 'center', gap: 8 },
  navBtn: { paddingHorizontal: 13, paddingVertical: 8, borderRadius: 10, borderWidth: 1 },
  navBtnText: { fontSize: 12.5, fontWeight: '700' },
  themeBtn: { paddingHorizontal: 11, paddingVertical: 8, borderRadius: 10, borderWidth: 1 },
  statusPill: { paddingHorizontal: 12, paddingVertical: 7, borderRadius: 14, borderWidth: 1 },
  mainContainer: { padding: 16, gap: 14 },
  alertBox: { padding: 12, borderRadius: 10, borderWidth: 1 },
  diagnoseGrid: { flexDirection: 'row', flexWrap: 'wrap', gap: 15, alignItems: 'flex-start' },
  sidebar: {
    flexGrow: 1,
    flexBasis: 320,
    minWidth: 280,
    maxWidth: 420,
    borderRadius: 16,
    borderWidth: 1,
    padding: 15,
    gap: 11,
  },
  primaryBtn: { paddingVertical: 13, borderRadius: 11, alignItems: 'center' },
  secondaryBtn: { paddingVertical: 10, borderRadius: 10, alignItems: 'center' },
  btnText: { color: '#ffffff', fontWeight: '700', fontSize: 13 },
  demoRow: { flexDirection: 'row', gap: 8 },
  demoBtn: { flex: 1, paddingVertical: 9, borderRadius: 9, borderWidth: 1, alignItems: 'center' },
  demoBtnText: { fontSize: 12, fontWeight: '700' },
  actionRow: { flexDirection: 'row', gap: 8 },
  innerBox: { borderRadius: 12, borderWidth: 1, padding: 12, gap: 6 },
  miniHeader: { fontSize: 12.5, fontWeight: '800', marginBottom: 4 },
  sliderHeader: { flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center' },
  smallLabel: { fontSize: 12 },
  monoVal: { fontSize: 12, fontWeight: '700' },
  checkboxRow: { flexDirection: 'row', alignItems: 'center', gap: 8, marginTop: 6 },
  loadingBox: { alignItems: 'center', paddingVertical: 20 },
  verdictBadge: { padding: 11, borderRadius: 10, borderWidth: 1, marginVertical: 4 },
  descText: { fontSize: 11.5, lineHeight: 20, marginBottom: 4 },
  barTrack: { height: 7, borderRadius: 4, overflow: 'hidden', marginTop: 3 },
  barFill: { height: '100%', borderRadius: 4 },
  viewportsArea: { flex: 2, flexBasis: 520, minWidth: 280, gap: 12 },
  kpiRow: { flexDirection: 'row', flexWrap: 'wrap', gap: 10 },
  kpiCard: { flex: 1, minWidth: 135, borderRadius: 13, borderWidth: 1, paddingVertical: 11, paddingHorizontal: 13 },
  toolbarBar: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    alignItems: 'center',
    justifyContent: 'space-between',
    paddingVertical: 9,
    paddingHorizontal: 12,
    borderRadius: 11,
    borderWidth: 1,
    gap: 10,
  },
  modeSwitchRow: { flexDirection: 'row', gap: 6, flexWrap: 'wrap' },
  modeBtn: { paddingHorizontal: 10, paddingVertical: 6, borderRadius: 8, borderWidth: 1 },
  cardsRow: { flexDirection: 'row', flexWrap: 'wrap', gap: 12 },
  viewportCard: { flex: 1, minWidth: 230, borderRadius: 15, borderWidth: 1, padding: 11, gap: 9 },
  cardTitle: { fontSize: 13.5, fontWeight: '700', textAlign: 'center' },
  viewportFrame: {
    borderRadius: 11,
    borderWidth: 1,
    alignItems: 'center',
    justifyContent: 'center',
    overflow: 'hidden',
  },
  viewportImage: { width: '100%', height: '100%' },
  legendBar: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    justifyContent: 'space-around',
    paddingVertical: 9,
    paddingHorizontal: 12,
    borderRadius: 10,
    borderWidth: 1,
    gap: 10,
  },
  panelCard: { borderRadius: 15, borderWidth: 1, padding: 20 },
  panelTitle: { fontSize: 16.5, fontWeight: '800', marginBottom: 10 },
  historyGrid: { flexDirection: 'row', flexWrap: 'wrap', gap: 12 },
  historyCard: {
    width: 310,
    flexDirection: 'row',
    alignItems: 'center',
    gap: 12,
    padding: 10,
    borderRadius: 12,
    borderWidth: 1,
  },
  historyThumb: { width: 64, height: 64, borderRadius: 8, backgroundColor: '#000' },
  tableBox: { borderWidth: 1, borderRadius: 10, overflow: 'hidden' },
  tableRow: {
    flexDirection: 'row',
    paddingVertical: 10,
    paddingHorizontal: 12,
    borderBottomWidth: 1,
    alignItems: 'center',
  },
  th: { fontSize: 12, fontWeight: '800', textAlign: 'center' },
  td: { fontSize: 12, textAlign: 'center' },
  footer: { paddingVertical: 8, paddingHorizontal: 16, borderTopWidth: 1 },
});
