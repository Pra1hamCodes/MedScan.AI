'use client';
import { motion } from 'framer-motion';
import { Leaf, FolderOpen, ChevronRight, ImageDown, Layers, Wand2, Cpu } from 'lucide-react';
import PageHeader from '@/components/PageHeader';
import LeafRain from '@/components/LeafRain';
import { useLeafRain } from '@/lib/useLeafRain';
import { CLASS_NAMES, PLANT_INFO, prettyClassName } from '@/lib/constants';

const SPLITS = [
  { name: 'train', share: 70, hint: 'augmented' },
  { name: 'validation', share: 15, hint: 'rescaled only' },
  { name: 'test', share: 15, hint: 'untouched' },
];

const PIPELINE = [
  { icon: ImageDown, label: 'Raw image' },
  { icon: Layers, label: 'Augmentation' },
  { icon: Wand2, label: 'Rescale [0,1]' },
  { icon: Cpu, label: 'Model input' },
];

function ClassPill({ name, idx }: { name: string; idx: number }) {
  const info = PLANT_INFO[name];
  const rain = useLeafRain();
  return (
    <motion.div
      initial={{ opacity: 0, y: 10 }}
      whileInView={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.45, delay: idx * 0.012 }}
      viewport={{ once: true }}
      onMouseEnter={() => rain.spawn(6)}
      onMouseLeave={() => rain.clear()}
      className="group relative flex flex-col gap-0.5 overflow-hidden rounded-xl border border-forest-700/40 bg-forest-900/55 px-3.5 py-3 backdrop-blur-md transition hover:-translate-y-0.5 hover:border-forest-500/60 hover:bg-forest-800/60 hover:shadow-glow"
    >
      <LeafRain particles={rain.particles} />
      <div className="flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-2">
          <Leaf size={11} className="text-forest-500" />
          <span className="text-sm font-medium text-forest-100">
            {prettyClassName(name)}
          </span>
        </span>
        <span className="font-mono text-[10px] text-forest-600">
          #{(idx + 1).toString().padStart(2, '0')}
        </span>
      </div>
      {info?.scientific && (
        <span className="font-display text-[11px] italic text-forest-500">
          {info.scientific}
        </span>
      )}
    </motion.div>
  );
}

export default function DatasetPage() {
  return (
    <section className="mx-auto max-w-7xl px-6 py-16 md:px-8">
      <PageHeader
        eyebrow="the dataset"
        title={
          <>
            Twenty-nine medicinal{' '}
            <span className="italic font-light text-forest-200">species</span>
          </>
        }
        description="Pre-split into train / validation / test, with inverse-frequency class weights handling imbalance during training."
      />

      {/* Hero stats */}
      <div className="mt-12 grid gap-4 md:grid-cols-4">
        {[
          { v: '29', l: 'classes', s: '/dataset/<class>/' },
          { v: '3', l: 'splits', s: 'train · val · test' },
          { v: '224 / 128', l: 'input sizes', s: 'per-spec' },
          { v: '∝ 1/n', l: 'class weights', s: 'inverse-frequency' },
        ].map((s) => (
          <div
            key={s.l}
            className="glass-card flex flex-col gap-1 p-5"
          >
            <span className="font-display text-3xl font-semibold tracking-tight text-white">
              {s.v}
            </span>
            <span className="label">{s.l}</span>
            <span className="font-mono text-[11px] text-forest-500">{s.s}</span>
          </div>
        ))}
      </div>

      {/* Splits */}
      <div className="mt-20">
        <span className="label">splits</span>
        <h2 className="mt-3 font-display text-3xl font-semibold tracking-tight text-white md:text-4xl">
          Pre-split, reproducible
        </h2>
        <div className="mt-6 grid gap-4 md:grid-cols-3">
          {SPLITS.map((s) => (
            <div key={s.name} className="glass-card p-5">
              <div className="flex items-center justify-between">
                <FolderOpen className="h-5 w-5 text-forest-300" strokeWidth={1.6} />
                <span className="font-mono text-xs uppercase tracking-widest text-forest-500">
                  ~{s.share}%
                </span>
              </div>
              <p className="mt-3 font-display text-xl font-semibold text-white">
                dataset/{s.name}
              </p>
              <p className="font-mono text-[11px] text-forest-500">29 classes · {s.hint}</p>
              <div className="mt-4 h-1 overflow-hidden rounded-full bg-forest-800/60">
                <motion.div
                  initial={{ width: 0 }}
                  whileInView={{ width: `${s.share}%` }}
                  transition={{ duration: 1.2 }}
                  viewport={{ once: true }}
                  className="bar-fill h-full"
                />
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* Pipeline */}
      <div className="mt-20">
        <span className="label">data pipeline</span>
        <h2 className="mt-3 font-display text-3xl font-semibold tracking-tight text-white md:text-4xl">
          From folder to tensor
        </h2>
        <div className="mt-6 flex flex-col items-stretch gap-3 rounded-2xl border border-forest-800/60 bg-surface-card p-5 backdrop-blur-md md:flex-row md:items-center md:justify-between md:p-6">
          {PIPELINE.map((p, i) => (
            <div key={p.label} className="flex items-center gap-3">
              <div className="flex flex-col items-center gap-2 px-2">
                <span className="grid h-12 w-12 place-items-center rounded-xl bg-forest-800/70 ring-1 ring-forest-700/60">
                  <p.icon className="h-5 w-5 text-forest-300" strokeWidth={1.6} />
                </span>
                <span className="font-mono text-[11px] uppercase tracking-widest text-forest-300">
                  {p.label}
                </span>
              </div>
              {i < PIPELINE.length - 1 && (
                <ChevronRight className="h-4 w-4 text-forest-600 md:mx-3" />
              )}
            </div>
          ))}
        </div>
      </div>

      {/* Class grid */}
      <div className="mt-20">
        <div className="flex flex-wrap items-end justify-between gap-3">
          <div>
            <span className="label">all classes</span>
            <h2 className="mt-3 font-display text-3xl font-semibold tracking-tight text-white md:text-4xl">
              Browse the species
            </h2>
          </div>
          <p className="font-mono text-[11px] text-forest-500">
            from <code className="rounded bg-forest-900/60 px-1.5 py-0.5">dataset/train/&lt;class&gt;/</code>
          </p>
        </div>

        <div className="mt-6 grid grid-cols-2 gap-2.5 sm:grid-cols-3 md:grid-cols-4 lg:grid-cols-5">
          {CLASS_NAMES.map((name, i) => (
            <ClassPill key={name} name={name} idx={i} />
          ))}
        </div>
      </div>
    </section>
  );
}
