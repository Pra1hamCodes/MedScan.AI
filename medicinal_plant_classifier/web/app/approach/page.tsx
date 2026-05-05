'use client';
import { motion } from 'framer-motion';
import {
  Lock,
  Unlock,
  Vote,
  Weight,
  BarChart2,
  Cpu,
  Layers,
  Camera,
  ScanSearch,
  Network,
  ShieldCheck,
} from 'lucide-react';
import PageHeader from '@/components/PageHeader';
import { MODELS } from '@/lib/constants';
import { fadeUp, staggerContainer } from '@/lib/animations';

const AUGMENTATIONS = [
  'Rotation',
  'Width / Height shift',
  'Shear',
  'Zoom',
  'Horizontal flip',
  'Vertical flip',
  'Brightness',
];

const STRATEGIES = [
  {
    icon: Vote,
    name: 'Soft',
    badge: 'default',
    formula: 'mean(probs)',
    body: 'Average each member\'s probability vector and take the argmax. Smoother than voting; preserves member confidence.',
  },
  {
    icon: Weight,
    name: 'Weighted',
    badge: null,
    formula: 'sum(wi * probsi) / sum(wi)',
    body: 'Same as soft, but each probability vector is scaled by its registry-defined ensemble weight before averaging.',
  },
  {
    icon: BarChart2,
    name: 'Hard',
    badge: null,
    formula: 'majority(argmax)',
    body: 'Each member casts one vote. Robust to single-model overconfidence; collapses to argmax when ties.',
  },
];

const COMPONENTS = [
  {
    icon: Camera,
    title: 'Input capture',
    body: 'The user uploads a single leaf image. The frontend keeps the specimen visible while the API prepares the image for each model size used by the ensemble.',
  },
  {
    icon: ScanSearch,
    title: 'Leaf signal extraction',
    body: 'Images are normalized and resized, then passed through CNN backbones that learn edges, venation, color texture, margins, and shape cues.',
  },
  {
    icon: Network,
    title: 'Parallel inference',
    body: 'Six trained members inspect the same specimen independently. Each member returns a probability distribution across all 29 medicinal plant classes.',
  },
  {
    icon: ShieldCheck,
    title: 'Decision consolidation',
    body: 'The selected ensemble strategy combines member outputs into one ranked verdict, making the final class less dependent on any single model.',
  },
];

const IDENTIFICATION_STEPS = [
  'Receive the uploaded leaf image and preserve the original specimen for visual review.',
  'Create model-ready tensors by resizing to each member input size and scaling pixel values.',
  'Run MobileNetV2, EfficientNetB0, VGG-style, and custom CNN members in the ensemble.',
  'Convert each output layer into class probabilities for the 29 known medicinal species.',
  'Combine the probability vectors using soft, weighted, or hard voting.',
  'Return the top plant label, confidence distribution, member verdicts, and optional attention heatmaps.',
];

export default function ApproachPage() {
  return (
    <section className="mx-auto max-w-7xl px-6 py-16 md:px-8">
      <PageHeader
        eyebrow="the approach"
        title={
          <>
            The <span className="italic font-light text-forest-200">architecture</span>
          </>
        }
        description="A leaf image moves through preprocessing, parallel CNN inference, ensemble voting, and evidence review. Every choice is registered in models/registry.py and reproducible end-to-end."
      />

      {/* Approach components */}
      <motion.div
        variants={staggerContainer}
        initial="hidden"
        whileInView="visible"
        viewport={{ once: true, margin: '-60px' }}
        className="mt-16 grid gap-5 md:grid-cols-2 xl:grid-cols-4"
      >
        {COMPONENTS.map((item, i) => (
          <motion.div
            variants={fadeUp}
            custom={i}
            key={item.title}
            className="glass-card flex h-full flex-col gap-4 p-6"
          >
            <span className="grid h-11 w-11 place-items-center rounded-xl bg-forest-800/70 ring-1 ring-forest-700/60">
              <item.icon className="h-5 w-5 text-forest-300" />
            </span>
            <h2 className="font-display text-xl font-semibold text-white">
              {item.title}
            </h2>
            <p className="text-sm leading-relaxed text-forest-300">
              {item.body}
            </p>
          </motion.div>
        ))}
      </motion.div>

      {/* Identification flow */}
      <div className="mt-20 grid gap-8 lg:grid-cols-[0.9fr_1.1fr]">
        <div>
          <span className="label">classification flow</span>
          <h2 className="mt-3 font-display text-3xl font-semibold tracking-tight text-white md:text-4xl">
            How a specimen becomes a plant label
          </h2>
          <p className="mt-4 text-forest-300">
            The system treats identification as evidence aggregation rather
            than a single prediction. Each model reads the same leaf through a
            slightly different architecture, then the ensemble merges those
            independent opinions into a stable final verdict.
          </p>
        </div>

        <div className="overflow-hidden rounded-2xl border border-forest-800/60 bg-surface-card backdrop-blur-md">
          {IDENTIFICATION_STEPS.map((step, i) => (
            <div
              key={step}
              className="grid grid-cols-[64px_1fr] gap-4 border-b border-forest-800/40 px-5 py-4 last:border-b-0"
            >
              <span className="font-mono text-sm text-forest-500">
                {(i + 1).toString().padStart(2, '0')}
              </span>
              <p className="text-sm leading-relaxed text-forest-200">{step}</p>
            </div>
          ))}
        </div>
      </div>

      {/* Two-phase timeline */}
      <div className="mt-20 grid gap-8 md:grid-cols-12">
        <div className="md:col-span-12">
          <h2 className="font-display text-2xl font-semibold text-white">
            Two-phase transfer learning
          </h2>
          <p className="mt-2 max-w-2xl text-forest-300">
            Phase 1 trains only the dense head while the backbone is frozen.
            Phase 2 unfreezes the last 30 backbone layers and fine-tunes at a
            lower learning rate.
          </p>
        </div>

        <div className="relative md:col-span-12">
          <div className="timeline-line hidden md:block" />
          <span className="timeline-dot hidden md:block" />

          <div className="grid gap-10 md:grid-cols-2 md:gap-x-16">
            <PhaseCard
              icon={<Lock className="h-5 w-5 text-forest-300" />}
              phase="01"
              title="Backbone frozen"
              align="right"
              bullets={[
                'MobileNetV2 / EfficientNetB0 weights frozen',
                'Train only the new dense head + dropout',
                'EarlyStopping on validation loss',
                'Larger LR (≈ 1e-3, Adam)',
              ]}
            />
            <span className="hidden md:block" />
            <span className="hidden md:block" />
            <PhaseCard
              icon={<Unlock className="h-5 w-5 text-forest-300" />}
              phase="02"
              title="Fine-tuning"
              align="left"
              bullets={[
                'Unfreeze last 30 layers of the backbone',
                'Lower LR (≈ 1e-5, Adam) — preserve features',
                'ReduceLROnPlateau on validation score',
                'Per-spec checkpoint to saved_models/',
              ]}
            />
          </div>
        </div>
      </div>

      {/* Model registry table */}
      <div className="mt-24">
        <div className="flex items-end justify-between gap-6">
          <div>
            <span className="label">model registry</span>
            <h2 className="mt-3 font-display text-3xl font-semibold tracking-tight text-white md:text-4xl">
              Six members, three sizes
            </h2>
          </div>
          <span className="hidden font-mono text-[11px] uppercase tracking-widest text-forest-500 md:inline">
            see <code className="rounded bg-forest-900/60 px-1.5 py-0.5">models/registry.py</code>
          </span>
        </div>

        <motion.div
          variants={staggerContainer}
          initial="hidden"
          whileInView="visible"
          viewport={{ once: true, margin: '-60px' }}
          className="mt-6 overflow-hidden rounded-2xl border border-forest-800/60 bg-surface-card backdrop-blur-md"
        >
          <div className="grid grid-cols-12 gap-3 border-b border-forest-800/60 px-5 py-3 font-mono text-[10px] uppercase tracking-widest text-forest-500">
            <span className="col-span-3">model</span>
            <span className="col-span-2">input</span>
            <span className="col-span-3">backbone</span>
            <span className="col-span-3">ensemble role</span>
            <span className="col-span-1 text-right">weight</span>
          </div>
          {MODELS.map((m, i) => {
            const isTop = i === 0;
            return (
              <motion.div
                variants={fadeUp}
                custom={i}
                key={m.key}
                className={`relative grid grid-cols-12 items-center gap-3 border-b border-forest-800/40 px-5 py-4 last:border-b-0 ${
                  isTop ? 'bg-forest-800/40' : ''
                }`}
              >
                {isTop && (
                  <span className="absolute inset-y-0 left-0 w-[3px] bg-gradient-to-b from-scan to-forest-500" />
                )}
                <div className="col-span-3 flex flex-col gap-0.5">
                  <span className="font-display text-base font-semibold text-white">
                    {m.displayName}
                  </span>
                  <span className="font-mono text-[11px] text-forest-500">
                    {m.key}
                  </span>
                </div>
                <span className="col-span-2 font-mono text-sm text-forest-200">
                  {m.inputSize}px
                </span>
                <span className="col-span-3 truncate text-sm text-forest-300">
                  {m.backbone}
                </span>
                <span className="col-span-3 text-sm leading-relaxed text-forest-300">
                  {m.notes}
                </span>
                <span className="col-span-1 text-right font-mono text-sm tabular-nums text-forest-300">
                  {m.ensembleWeight.toFixed(1)}
                </span>
              </motion.div>
            );
          })}
        </motion.div>
      </div>

      {/* Augmentation pills */}
      <div className="mt-24">
        <span className="label">augmentation recipe</span>
        <h2 className="mt-3 font-display text-3xl font-semibold tracking-tight text-white md:text-4xl">
          Train hard, test clean
        </h2>
        <p className="mt-3 max-w-2xl text-forest-300">
          Combined recipe applied to the training split only — validation and
          test images are simply rescaled to <code className="font-mono text-forest-200">[0,1]</code>.
        </p>
        <div className="mt-6 flex flex-wrap gap-2">
          {AUGMENTATIONS.map((a) => (
            <span
              key={a}
              className="inline-flex items-center gap-2 rounded-full border border-forest-700/70 bg-forest-900/50 px-4 py-1.5 text-xs text-forest-200 backdrop-blur"
            >
              <Layers size={11} className="text-forest-500" />
              {a}
            </span>
          ))}
          <span className="inline-flex items-center gap-2 rounded-full border border-forest-500/40 bg-forest-800/50 px-4 py-1.5 text-xs text-forest-200 backdrop-blur">
            <Cpu size={11} className="text-forest-400" />
            Inverse-frequency class weights
          </span>
        </div>
      </div>

      {/* Ensemble strategies */}
      <div className="mt-24">
        <span className="label">ensemble strategies</span>
        <h2 className="mt-3 font-display text-3xl font-semibold tracking-tight text-white md:text-4xl">
          Three ways to combine
        </h2>

        <motion.div
          variants={staggerContainer}
          initial="hidden"
          whileInView="visible"
          viewport={{ once: true, margin: '-60px' }}
          className="mt-8 grid gap-5 md:grid-cols-3"
        >
          {STRATEGIES.map((s, i) => (
            <motion.div
              variants={fadeUp}
              custom={i}
              key={s.name}
              className="glass-card relative flex h-full flex-col gap-4 p-7"
            >
              {s.badge && (
                <span className="absolute right-4 top-4 rounded-full border border-forest-500/40 bg-forest-700/40 px-2 py-0.5 font-mono text-[10px] uppercase tracking-widest text-forest-100">
                  {s.badge}
                </span>
              )}
              <span className="grid h-11 w-11 place-items-center rounded-xl bg-forest-800/70 ring-1 ring-forest-700/60">
                <s.icon className="h-5 w-5 text-forest-300" />
              </span>
              <h3 className="font-display text-xl font-semibold text-white">
                {s.name}
              </h3>
              <code className="self-start rounded border border-forest-700/60 bg-forest-900/60 px-2 py-1 font-mono text-[12px] text-forest-200">
                {s.formula}
              </code>
              <p className="text-sm leading-relaxed text-forest-300">{s.body}</p>
            </motion.div>
          ))}
        </motion.div>
      </div>
    </section>
  );
}

function PhaseCard({
  icon,
  phase,
  title,
  bullets,
  align,
}: {
  icon: React.ReactNode;
  phase: string;
  title: string;
  bullets: string[];
  align: 'left' | 'right';
}) {
  return (
    <motion.div
      initial={{ opacity: 0, y: 30 }}
      whileInView={{ opacity: 1, y: 0 }}
      transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1] }}
      viewport={{ once: true, margin: '-60px' }}
      className={`glass-card flex flex-col gap-4 p-7 ${
        align === 'left' ? 'md:translate-y-12' : ''
      }`}
    >
      <div className="flex items-center justify-between">
        <span className="grid h-11 w-11 place-items-center rounded-xl bg-forest-800/70 ring-1 ring-forest-700/60">
          {icon}
        </span>
        <span className="font-mono text-[11px] uppercase tracking-widest text-forest-500">
          phase {phase}
        </span>
      </div>
      <h3 className="font-display text-2xl font-semibold tracking-tight text-white">
        {title}
      </h3>
      <ul className="flex flex-col gap-2 text-sm text-forest-300">
        {bullets.map((b) => (
          <li key={b} className="flex items-start gap-3">
            <span className="mt-2 h-1 w-1 flex-shrink-0 rounded-full bg-forest-400" />
            {b}
          </li>
        ))}
      </ul>
    </motion.div>
  );
}
