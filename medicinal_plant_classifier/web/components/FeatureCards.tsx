'use client';
import Link from 'next/link';
import { motion } from 'framer-motion';
import { Brain, BarChart3, Leaf, ArrowUpRight } from 'lucide-react';
import { fadeUp, staggerContainer } from '@/lib/animations';
import LeafRain from './LeafRain';
import { useLeafRain } from '@/lib/useLeafRain';

interface CardProps {
  href: string;
  index: number;
  icon: React.ReactNode;
  title: string;
  body: React.ReactNode;
  accent?: React.ReactNode;
  bottom?: React.ReactNode;
  onEnter?: () => void;
  onLeave?: () => void;
  children?: React.ReactNode;
}

function Card({
  href,
  index,
  icon,
  title,
  body,
  accent,
  bottom,
  onEnter,
  onLeave,
  children,
}: CardProps) {
  return (
    <motion.div variants={fadeUp} custom={index}>
      <Link
        href={href}
        onMouseEnter={onEnter}
        onMouseLeave={onLeave}
        className="group relative flex h-full flex-col overflow-hidden rounded-2xl border border-forest-800/50 bg-surface-card p-7 shadow-card backdrop-blur-md transition-all duration-300 hover:-translate-y-1.5 hover:border-forest-500/60 hover:shadow-cardHover"
      >
        {children}
        <div className="relative z-10">
          <div className="mb-5 flex items-center justify-between">
            <span className="grid h-11 w-11 place-items-center rounded-xl bg-forest-800/70 ring-1 ring-forest-700/60 transition group-hover:bg-forest-700/70 group-hover:ring-forest-400/60">
              {icon}
            </span>
            <ArrowUpRight
              size={18}
              className="text-forest-600 transition group-hover:translate-x-0.5 group-hover:-translate-y-0.5 group-hover:text-forest-300"
            />
          </div>
          <h3 className="font-display text-2xl font-semibold leading-tight tracking-tight text-white">
            {title}
          </h3>
          <p className="mt-3 text-[15px] leading-relaxed text-forest-300">
            {body}
          </p>
          {accent && <div className="mt-5">{accent}</div>}
          {bottom && (
            <div className="mt-5 border-t border-forest-800/60 pt-4 font-mono text-[11px] uppercase tracking-widest text-forest-500">
              {bottom}
            </div>
          )}
        </div>
      </Link>
    </motion.div>
  );
}

export default function FeatureCards() {
  const rain = useLeafRain();

  return (
    <motion.section
      variants={staggerContainer}
      initial="hidden"
      whileInView="visible"
      viewport={{ once: true, margin: '-80px' }}
      className="mx-auto grid max-w-7xl gap-6 px-6 py-20 md:grid-cols-3 md:px-8"
    >
      <Card
        index={0}
        href="/approach"
        icon={<Brain className="h-5 w-5 text-forest-300" />}
        title="Two-phase transfer learning"
        body={
          <>
            Phase 1 freezes the backbone and trains the head. Phase 2 unfreezes
            the last 30 layers and fine-tunes at a lower learning rate.
          </>
        }
        bottom="MobileNetV2 · EfficientNetB0 · Custom CNN"
      />

      <Card
        index={1}
        href="/evaluation"
        icon={<BarChart3 className="h-5 w-5 text-forest-300" />}
        title="Evidence-led evaluation"
        body="Six members, three voting strategies, confusion matrices, training curves, and per-member notes in one focused evaluation view."
      />

      <Card
        index={2}
        href="/dataset"
        icon={<Leaf className="h-5 w-5 text-forest-300" />}
        title="Twenty-nine species"
        body="Pre-split train / validation / test with inverse-frequency class weighting to handle real-world imbalance."
        bottom="29 classes · 3 splits · 224 px & 128 px inputs"
        onEnter={() => rain.spawn(16)}
        onLeave={() => rain.clear()}
      >
        <LeafRain particles={rain.particles} />
      </Card>
    </motion.section>
  );
}
