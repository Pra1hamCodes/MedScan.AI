'use client';
import { motion } from 'framer-motion';
import { Upload, Cpu, Network, FileCheck2 } from 'lucide-react';
import { fadeUp, staggerContainer } from '@/lib/animations';

const STEPS = [
  {
    icon: Upload,
    title: 'Capture',
    body: 'Drop a clear image of a single leaf. Any phone camera works.',
    code: 'POST /api/predict',
  },
  {
    icon: Cpu,
    title: 'Six models infer',
    body: 'Each member preprocesses to its own resolution (224 px or 128 px) and emits a probability vector.',
    code: 'softmax × 6',
  },
  {
    icon: Network,
    title: 'Ensemble combines',
    body: 'Soft, weighted, or hard-vote — three strategies, one consensus.',
    code: 'mean(probs) → argmax',
  },
  {
    icon: FileCheck2,
    title: 'Verdict + Grad-CAM',
    body: 'Top class, confidence, and per-model heatmaps showing where each model looked.',
    code: 'gradcam=on',
  },
];

export default function HowItWorks() {
  return (
    <motion.section
      variants={staggerContainer}
      initial="hidden"
      whileInView="visible"
      viewport={{ once: true, margin: '-80px' }}
      className="relative mx-auto max-w-7xl px-6 py-20 md:px-8"
    >
      <motion.div variants={fadeUp} className="mb-12 max-w-3xl">
        <p className="label">how it works</p>
        <h2 className="mt-3 font-display text-4xl font-semibold tracking-tight text-white md:text-5xl">
          From <span className="italic text-forest-300">photograph</span> to{' '}
          <span className="italic text-forest-300">phylogeny</span> in four
          steps.
        </h2>
      </motion.div>

      <div className="grid gap-px overflow-hidden rounded-2xl border border-forest-800/60 bg-forest-800/40 backdrop-blur-md md:grid-cols-4">
        {STEPS.map((s, i) => (
          <motion.div
            key={s.title}
            variants={fadeUp}
            custom={i}
            className="group relative flex flex-col gap-4 bg-surface-card p-7 transition hover:bg-forest-800/40"
          >
            <span className="font-mono text-[11px] tracking-widest text-forest-500">
              0{i + 1}
            </span>
            <s.icon className="h-7 w-7 text-forest-300" strokeWidth={1.6} />
            <h3 className="font-display text-xl font-semibold text-white">
              {s.title}
            </h3>
            <p className="text-sm leading-relaxed text-forest-300">{s.body}</p>
            <code className="mt-auto inline-block rounded-md border border-forest-700/50 bg-forest-900/60 px-2 py-1 font-mono text-[11px] text-forest-300">
              {s.code}
            </code>
          </motion.div>
        ))}
      </div>
    </motion.section>
  );
}
