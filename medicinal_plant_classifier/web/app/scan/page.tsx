'use client';
import { useCallback, useEffect, useRef, useState } from 'react';
import { useDropzone } from 'react-dropzone';
import { AnimatePresence, motion } from 'framer-motion';
import { Microscope, Eye, Loader2, RotateCcw, Upload, AlertTriangle } from 'lucide-react';
import BioScan from '@/components/BioScan';
import StrategyPicker from '@/components/StrategyPicker';
import ConfidenceBreakdown from '@/components/ConfidenceBreakdown';
import GradCamGrid from '@/components/GradCamGrid';
import MemberVerdicts from '@/components/MemberVerdicts';
import { predictFile, type PredictResponse, type Strategy } from '@/lib/api';
import { PLANT_INFO, prettyClassName } from '@/lib/constants';
import { useLocalHistory } from '@/lib/useLocalHistory';

type Phase = 'idle' | 'scanning' | 'inferring' | 'done' | 'error';

function fileToDataURI(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(r.result as string);
    r.onerror = reject;
    r.readAsDataURL(file);
  });
}

export default function ScanPage() {
  const [file, setFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [strategy, setStrategy] = useState<Strategy>('soft');
  const [showGradcam, setShowGradcam] = useState(false);
  const [phase, setPhase] = useState<Phase>('idle');
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const abortRef = useRef<AbortController | null>(null);
  const history = useLocalHistory();

  const reset = useCallback(() => {
    abortRef.current?.abort();
    setFile(null);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(null);
    setResult(null);
    setError(null);
    setPhase('idle');
  }, [previewUrl]);

  useEffect(() => {
    return () => {
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      abortRef.current?.abort();
    };
  }, [previewUrl]);

  const runPrediction = useCallback(
    async (f: File) => {
      abortRef.current?.abort();
      const ctrl = new AbortController();
      abortRef.current = ctrl;
      let timedOut = false;
      const timeoutId = window.setTimeout(() => {
        timedOut = true;
        ctrl.abort();
      }, 45000);
      setError(null);
      setResult(null);
      setPhase('scanning');

      // Wait for the scan-bar visual sweep to finish (~2.4s) before flipping
      // to inferring; in parallel we kick off the actual fetch so total
      // wait ≈ max(scan, model) instead of scan + model.
      const inferPromise = predictFile(f, strategy, showGradcam, ctrl.signal);
      window.setTimeout(() => {
        if (!ctrl.signal.aborted) setPhase((p) => (p === 'scanning' ? 'inferring' : p));
      }, 2400);

      try {
        const res = await inferPromise;
        window.clearTimeout(timeoutId);
        if (ctrl.signal.aborted) return;
        setResult(res);
        setPhase('done');
        try {
          const thumb = await fileToDataURI(f);
          history.add({
            plantName: res.final_class,
            scientific: PLANT_INFO[res.final_class]?.scientific,
            confidence: res.final_confidence,
            strategy: res.strategy,
            thumbnail: thumb,
            members: res.members.length,
          });
        } catch {
          /* ignore — history is best-effort */
        }
      } catch (err: unknown) {
        window.clearTimeout(timeoutId);
        if (ctrl.signal.aborted && !timedOut) return;
        const msg =
          timedOut
            ? 'Prediction took too long. The backend may still be loading models; try again in a moment.'
            :
          err instanceof Error
            ? err.message
            : 'Prediction failed. Is the Flask server running on port 5000?';
        setError(msg);
        setPhase('error');
      }
    },
    [strategy, showGradcam, history],
  );

  const onDrop = useCallback(
    async (accepted: File[]) => {
      const f = accepted[0];
      if (!f) return;
      if (previewUrl) URL.revokeObjectURL(previewUrl);
      const url = URL.createObjectURL(f);
      setFile(f);
      setPreviewUrl(url);
      runPrediction(f);
    },
    [previewUrl, runPrediction],
  );

  const { getRootProps, getInputProps, isDragActive, open } = useDropzone({
    onDrop,
    accept: { 'image/*': [] },
    maxFiles: 1,
    multiple: false,
    noClick: true,
    noKeyboard: true,
  });

  const rerun = useCallback(() => {
    if (file) runPrediction(file);
  }, [file, runPrediction]);

  const info = result ? PLANT_INFO[result.final_class] : null;
  const isWorking = phase === 'scanning' || phase === 'inferring';

  return (
    <section className="mx-auto max-w-7xl px-6 py-12 md:px-8">
      <header className="mb-10 flex flex-col gap-3">
        <span className="label inline-flex items-center gap-2">
          <Microscope size={12} />
          specimen scanner
        </span>
        <h1 className="font-display text-4xl font-semibold tracking-tight text-white md:text-5xl">
          Drop a leaf. Get a verdict.
        </h1>
        <p className="max-w-2xl text-forest-300">
          Six models infer in parallel. The ensemble combines them under the
          strategy you select. Toggle Grad-CAM to see where each model looked.
        </p>
      </header>

      <div className="grid gap-6 lg:grid-cols-12">
        {/* LEFT — scan zone */}
        <div className="lg:col-span-7">
          <div
            {...getRootProps({
              className: `glass-card relative aspect-[16/11] overflow-hidden transition ${
                isDragActive ? 'ring-2 ring-scan/70' : ''
              }`,
            })}
          >
            <input {...getInputProps()} />

            {/* Inner dashed frame */}
            <div className="pointer-events-none absolute inset-3 rounded-xl border border-dashed border-forest-700/60" />

            {/* Corner brackets */}
            <span className="scan-corner tl" />
            <span className="scan-corner tr" />
            <span className="scan-corner bl" />
            <span className="scan-corner br" />

            {/* Specimen ID label */}
            <div className="pointer-events-none absolute left-6 top-6 z-10 flex items-center gap-2">
              <span className="h-1.5 w-1.5 rounded-full bg-scan animate-pulse shadow-[0_0_6px_#00ff88]" />
              <span className="font-mono text-[11px] uppercase tracking-[0.22em] text-forest-300">
                specimen · {file ? '0001' : '----'}
              </span>
            </div>
            <div className="pointer-events-none absolute right-6 top-6 z-10 font-mono text-[11px] tracking-widest text-forest-500">
              {phase === 'scanning' && 'scanning…'}
              {phase === 'inferring' && 'inferring…'}
              {phase === 'done' && 'verdict ready'}
              {phase === 'idle' && 'awaiting specimen'}
              {phase === 'error' && 'error'}
            </div>

            <BioScan active={phase === 'scanning'} duration={1.2} onComplete={() => {}} />

            {/* Drop area / preview */}
            {previewUrl ? (
              <div className="absolute inset-0">
                {/* eslint-disable-next-line @next/next/no-img-element */}
                <img
                  src={previewUrl}
                  alt="Specimen"
                  className="h-full w-full object-cover"
                />
                {/* Tint */}
                <div className="absolute inset-0 bg-gradient-to-t from-forest-900/70 via-transparent to-forest-900/30" />
              </div>
            ) : (
              <div className="absolute inset-0 flex flex-col items-center justify-center gap-4 px-8 text-center">
                <div className="grid h-16 w-16 place-items-center rounded-2xl bg-forest-800/60 ring-1 ring-forest-600/40">
                  <Microscope className="h-8 w-8 text-forest-300" strokeWidth={1.4} />
                </div>
                <div>
                  <p className="font-display text-2xl font-semibold text-white">
                    Drop a leaf specimen here
                  </p>
                  <p className="mt-1 text-sm text-forest-400">
                    or{' '}
                    <button
                      type="button"
                      onClick={open}
                      className="underline decoration-forest-500 decoration-dotted underline-offset-4 hover:text-forest-200"
                    >
                      browse files
                    </button>
                    {' · jpg, png, webp · single leaf, well lit'}
                  </p>
                </div>
                {isDragActive && (
                  <div className="mt-2 rounded-full border border-scan/60 bg-scan/10 px-3 py-1 font-mono text-[11px] uppercase tracking-widest text-scan">
                    release to scan
                  </div>
                )}
              </div>
            )}

            {/* Working overlay */}
            {isWorking && (
              <div className="pointer-events-none absolute inset-0 z-10 flex items-end justify-between bg-forest-900/10 p-5">
                <div className="rounded-full border border-forest-600/50 bg-forest-900/80 px-3 py-1.5 font-mono text-[11px] tracking-widest text-forest-200 backdrop-blur">
                  {phase === 'scanning' ? 'scanning specimen' : 'six models inferring'}
                </div>
                <Loader2 className="h-5 w-5 animate-spin text-scan" />
              </div>
            )}
          </div>

          {/* Controls */}
          <div className="mt-5 flex flex-col gap-4 md:flex-row md:items-end md:justify-between">
            <StrategyPicker value={strategy} onChange={setStrategy} disabled={isWorking} />

            <div className="flex flex-wrap gap-3">
              <button
                onClick={() => setShowGradcam((g) => !g)}
                className={`ghost-btn !py-2.5 text-xs ${
                  showGradcam
                    ? '!border-scan/60 !bg-scan/10 !text-scan hover:!bg-scan/20'
                    : ''
                }`}
              >
                <Eye size={14} />
                Grad-CAM {showGradcam ? 'on' : 'off'}
              </button>
              <button
                onClick={file ? open : open}
                className="ghost-btn !py-2.5 text-xs"
              >
                <Upload size={14} />
                {file ? 'Replace' : 'Browse'}
              </button>
              {file && (
                <>
                  <button onClick={rerun} disabled={isWorking} className="ghost-btn !py-2.5 text-xs">
                    <RotateCcw size={14} />
                    Re-run
                  </button>
                  <button onClick={reset} className="ghost-btn !py-2.5 text-xs !text-forest-400">
                    Clear
                  </button>
                </>
              )}
            </div>
          </div>

          <p className="mt-4 font-mono text-[11px] text-forest-600">
            Heads up - scans use fast mode for quick results. The backend
            warms the model after startup, so the first scan may still take a
            moment.
          </p>
        </div>

        {/* RIGHT — results */}
        <aside className="lg:col-span-5">
          <div className="glass-card relative flex h-full flex-col gap-6 p-6 md:p-7">
            {phase === 'idle' && <PlaceholderState />}

            {(phase === 'scanning' || phase === 'inferring') && (
              <PlaceholderState working />
            )}

            {phase === 'error' && (
              <div className="flex flex-col gap-3 text-sm">
                <div className="inline-flex items-center gap-2 rounded-full border border-red-700/40 bg-red-900/20 px-3 py-1 text-xs text-red-200">
                  <AlertTriangle size={12} />
                  prediction failed
                </div>
                <p className="text-forest-300">{error}</p>
                <p className="font-mono text-[11px] text-forest-500">
                  start the backend with{' '}
                  <code className="rounded border border-forest-700/60 bg-forest-900/60 px-1 py-0.5">
                    python server.py
                  </code>
                </p>
              </div>
            )}

            {phase === 'done' && result && (
              <AnimatePresence mode="wait">
                <motion.div
                  key={result.final_class + result.strategy}
                  initial={{ opacity: 0 }}
                  animate={{ opacity: 1 }}
                  className="flex flex-col gap-6"
                >
                  {/* Verdict */}
                  <div className="flex flex-col gap-2.5">
                    <div className="inline-flex items-center gap-2 self-start rounded-full border border-forest-500/40 bg-forest-900/70 px-3 py-1">
                      <span className="h-1.5 w-1.5 animate-pulse rounded-full bg-scan shadow-[0_0_6px_#00ff88]" />
                      <span className="font-mono text-[10px] uppercase tracking-widest text-forest-200">
                        ensemble consensus · {result.strategy}
                      </span>
                    </div>
                    <motion.h2
                      initial={{ opacity: 0, scale: 0.92 }}
                      animate={{ opacity: 1, scale: 1 }}
                      transition={{ duration: 0.45, ease: [0.22, 1, 0.36, 1] }}
                      className="font-display text-4xl font-semibold leading-tight tracking-tight text-white md:text-5xl"
                    >
                      {prettyClassName(result.final_class)}
                    </motion.h2>
                    {info?.scientific ? (
                      <p className="font-display italic text-forest-400">
                        {info.scientific}
                        {info.family && (
                          <span className="ml-2 font-mono text-[11px] not-italic uppercase tracking-widest text-forest-600">
                            · {info.family}
                          </span>
                        )}
                      </p>
                    ) : (
                      <p className="font-display italic text-forest-500">—</p>
                    )}
                    {info?.uses && (
                      <p className="text-sm text-forest-300">{info.uses}</p>
                    )}

                    <div className="mt-2 grid grid-cols-3 gap-px overflow-hidden rounded-xl border border-forest-800/60 bg-forest-800/40">
                      <Stat
                        label="confidence"
                        value={`${(result.final_confidence * 100).toFixed(2)}%`}
                      />
                      <Stat
                        label={result.mode === 'fast' ? 'mode' : 'members'}
                        value={result.mode === 'fast' ? 'fast' : `${result.members.length}/6`}
                      />
                      <Stat label="classes" value={`${result.num_classes}`} />
                    </div>
                  </div>

                  <ConfidenceBreakdown items={result.top_k} />

                  <MemberVerdicts members={result.members} finalClass={result.final_class} />

                  {showGradcam && <GradCamGrid members={result.members} />}
                </motion.div>
              </AnimatePresence>
            )}
          </div>
        </aside>
      </div>
    </section>
  );
}

function Stat({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex flex-col gap-1 bg-surface-card px-3 py-3">
      <span className="font-mono text-[10px] uppercase tracking-widest text-forest-500">
        {label}
      </span>
      <span className="font-mono text-base tabular-nums text-white">{value}</span>
    </div>
  );
}

function PlaceholderState({ working = false }: { working?: boolean }) {
  return (
    <div className="flex flex-col gap-5">
      <div className="flex items-center gap-2">
        <span className="h-1.5 w-1.5 rounded-full bg-forest-600" />
        <span className="font-mono text-[10px] uppercase tracking-widest text-forest-600">
          {working ? 'preparing verdict' : 'awaiting specimen'}
        </span>
      </div>
      <div className={`h-12 w-3/5 rounded-lg ${working ? 'shimmer' : 'bg-forest-800/30'}`} />
      <div className={`h-4 w-2/5 rounded-md ${working ? 'shimmer' : 'bg-forest-800/30'}`} />
      <div className="flex flex-col gap-3 pt-2">
        {[0, 1, 2].map((i) => (
          <div key={i} className="flex flex-col gap-2">
            <div className="flex justify-between">
              <div className={`h-3 w-1/3 rounded-md ${working ? 'shimmer' : 'bg-forest-800/30'}`} />
              <div className={`h-3 w-12 rounded-md ${working ? 'shimmer' : 'bg-forest-800/30'}`} />
            </div>
            <div className={`h-1.5 w-full rounded-full ${working ? 'shimmer' : 'bg-forest-800/30'}`} />
          </div>
        ))}
      </div>
      <p className="mt-2 max-w-xs font-mono text-[11px] leading-relaxed text-forest-600">
        Drop a leaf into the slide to begin. Soft, weighted, and hard-vote
        strategies are all available.
      </p>
    </div>
  );
}
