'use client';
import { useState } from 'react';
import { motion } from 'framer-motion';
import { TrendingUp, Grid3x3 } from 'lucide-react';
import PageHeader from '@/components/PageHeader';
import Gallery from '@/components/Gallery';
import AccuracyBars from '@/components/AccuracyBars';
import { ENSEMBLE_ACCURACY, MODELS } from '@/lib/constants';

type Strategy = 'soft' | 'weighted' | 'hard';

const CONFUSION = {
  soft: '/outputs/ensemble_confusion_matrix_soft.png',
  weighted: '/outputs/ensemble_confusion_matrix_weighted.png',
  hard: '/outputs/ensemble_confusion_matrix_hard.png',
};

export default function EvaluationPage() {
  const [strategy, setStrategy] = useState<Strategy>('soft');

  return (
    <section className="mx-auto max-w-7xl px-6 py-16 md:px-8">
      <PageHeader
        eyebrow="model performance"
        title={
          <>
            How <span className="italic font-light text-forest-200">well</span>{' '}
            does the ensemble work?
          </>
        }
        description="Test-set evaluation, soft strategy. The ensemble exceeds every individual member by at least 0.7 percentage points."
        side={
          <div className="flex flex-col items-end gap-2">
            <span className="label">soft ensemble · test set</span>
            <span className="font-mono text-5xl font-semibold tabular-nums text-white">
              {(ENSEMBLE_ACCURACY * 100).toFixed(2)}
              <span className="text-forest-400">%</span>
            </span>
          </div>
        }
      />

      {/* Per-member bar chart */}
      <div className="mt-16">
        <div className="flex items-center gap-3">
          <TrendingUp size={16} className="text-forest-300" />
          <span className="label">per-member accuracy</span>
        </div>
        <h2 className="mt-3 font-display text-3xl font-semibold tracking-tight text-white md:text-4xl">
          Six members, ranked
        </h2>
        <p className="mt-2 max-w-2xl text-forest-300">
          Sorted by individual test accuracy. The ensemble (top, lit) outperforms
          all of them.
        </p>

        <div className="mt-8 glass-card p-6 md:p-8">
          <AccuracyBars showEnsemble />
        </div>
      </div>

      {/* Confusion matrix with strategy switcher */}
      <div className="mt-20">
        <div className="flex flex-wrap items-end justify-between gap-4">
          <div>
            <div className="flex items-center gap-3">
              <Grid3x3 size={16} className="text-forest-300" />
              <span className="label">confusion matrix</span>
            </div>
            <h2 className="mt-3 font-display text-3xl font-semibold tracking-tight text-white md:text-4xl">
              Where do mistakes cluster?
            </h2>
          </div>
          <div className="inline-flex overflow-hidden rounded-xl border border-forest-700/60 bg-forest-900/50 backdrop-blur-md">
            {(['soft', 'weighted', 'hard'] as Strategy[]).map((s) => (
              <button
                key={s}
                onClick={() => setStrategy(s)}
                className={`px-4 py-2 text-xs font-medium transition ${
                  strategy === s
                    ? 'bg-gradient-to-b from-forest-500/40 to-forest-700/60 text-white'
                    : 'text-forest-300 hover:bg-forest-800/40 hover:text-white'
                }`}
              >
                {s}
              </button>
            ))}
          </div>
        </div>

        <motion.div
          key={strategy}
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ duration: 0.6 }}
          className="mt-6"
        >
          <Gallery
            src={CONFUSION[strategy]}
            alt={`Ensemble confusion matrix · ${strategy}`}
            badge={`${strategy} ensemble · 29 classes`}
            caption={
              <span>
                Diagonal = correct predictions. Off-diagonal = confusions —
                visually inspect for class clusters that may need extra
                augmentation or training data.
              </span>
            }
            width={1600}
            height={1300}
          />
        </motion.div>
      </div>

      {/* Training history galleries */}
      <div className="mt-20">
        <span className="label">training history</span>
        <h2 className="mt-3 font-display text-3xl font-semibold tracking-tight text-white md:text-4xl">
          Phase 1 accuracy curves
        </h2>
        <p className="mt-2 max-w-2xl text-forest-300">
          Validation accuracy converges within ~12 epochs across the deeper
          backbones; smaller models plateau earlier and benefit from the
          ensemble averaging.
        </p>

        <div className="mt-8 grid gap-6 md:grid-cols-2">
          <Gallery
            src="/outputs/historical_phase1_accuracy.png"
            alt="Phase 1 training accuracy curves"
            badge="phase 1 · accuracy"
            caption="Per-member training and validation accuracy across phase 1 epochs."
          />
          <Gallery
            src="/outputs/historical_sample_images.png"
            alt="Sample images from the dataset"
            badge="dataset preview"
            caption="A representative grid of leaf samples drawn from the 29 training classes."
          />
        </div>
      </div>

      {/* Metrics table */}
      <div className="mt-20">
        <span className="label">per-member detail</span>
        <h2 className="mt-3 font-display text-3xl font-semibold tracking-tight text-white md:text-4xl">
          Notes per member
        </h2>

        <div className="mt-6 overflow-hidden rounded-2xl border border-forest-800/60 bg-surface-card backdrop-blur-md">
          <div className="grid grid-cols-12 gap-3 border-b border-forest-800/60 px-5 py-3 font-mono text-[10px] uppercase tracking-widest text-forest-500">
            <span className="col-span-3">member</span>
            <span className="col-span-2">input</span>
            <span className="col-span-2">accuracy</span>
            <span className="col-span-5">notes</span>
          </div>
          {MODELS.map((m, i) => (
            <div
              key={m.key}
              className="grid grid-cols-12 items-center gap-3 border-b border-forest-800/40 px-5 py-4 last:border-b-0 hover:bg-forest-800/20"
            >
              <div className="col-span-3 flex flex-col">
                <span className="font-display text-sm font-semibold text-white">
                  {m.displayName}
                </span>
                <span className="font-mono text-[11px] text-forest-500">
                  {m.backbone}
                </span>
              </div>
              <span className="col-span-2 font-mono text-sm text-forest-200">
                {m.inputSize}px
              </span>
              <div className="col-span-2 flex items-center gap-2">
                <span className="font-mono text-sm tabular-nums text-white">
                  {(m.accuracy * 100).toFixed(2)}%
                </span>
                {i === 0 && (
                  <span className="rounded-full border border-forest-500/40 bg-forest-700/30 px-1.5 py-0.5 font-mono text-[9px] uppercase tracking-widest text-forest-200">
                    top
                  </span>
                )}
              </div>
              <span className="col-span-5 text-sm text-forest-300">
                {m.notes}
              </span>
            </div>
          ))}
        </div>
      </div>
    </section>
  );
}
