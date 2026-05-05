'use client';
import Link from 'next/link';
import { motion, useScroll, useTransform } from 'framer-motion';
import { useRef } from 'react';
import { ScanLine, BookText } from 'lucide-react';
import { wordReveal } from '@/lib/animations';

const HEADLINE = ['Identify', 'any', 'medicinal', 'leaf', 'instantly.'];

function FloatingLeaf({
  className,
  yRange,
  rotate = 0,
}: {
  className?: string;
  yRange: number;
  rotate?: number;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const { scrollYProgress } = useScroll({ target: ref, offset: ['start end', 'end start'] });
  const y = useTransform(scrollYProgress, [0, 1], [0, yRange]);
  return (
    <motion.div ref={ref} style={{ y, rotate }} className={`hero-leaf ${className ?? ''}`}>
      <svg width="180" height="220" viewBox="0 0 180 220" fill="none" xmlns="http://www.w3.org/2000/svg">
        <path
          d="M90 8 C 30 36 8 88 14 144 C 18 188 50 212 86 212 C 130 212 170 168 170 100 C 170 60 144 26 90 8 Z"
          fill="url(#g)"
          stroke="#22b96d"
          strokeOpacity="0.7"
          strokeWidth="1.5"
        />
        <path d="M90 14 L 90 210" stroke="#65d197" strokeOpacity="0.6" strokeWidth="1" />
        <path
          d="M90 40 Q 60 50 32 78 M90 70 Q 56 80 26 110 M90 102 Q 56 116 24 144 M90 134 Q 60 150 36 178 M90 40 Q 120 50 148 78 M90 70 Q 124 80 154 110 M90 102 Q 124 116 156 144 M90 134 Q 120 150 144 178"
          stroke="#65d197"
          strokeOpacity="0.45"
          strokeWidth="0.9"
          fill="none"
        />
        <defs>
          <linearGradient id="g" x1="0" y1="0" x2="180" y2="220" gradientUnits="userSpaceOnUse">
            <stop stopColor="#0a4428" stopOpacity="0.85" />
            <stop offset="1" stopColor="#16894e" stopOpacity="0.55" />
          </linearGradient>
        </defs>
      </svg>
    </motion.div>
  );
}

export default function Hero() {
  return (
    <section className="relative isolate flex min-h-[92vh] flex-col items-start justify-center overflow-hidden px-6 md:px-8">
      <FloatingLeaf className="left-[-60px] top-[10%] hidden md:block" yRange={140} rotate={-18} />
      <FloatingLeaf className="right-[-40px] top-[18%] hidden md:block" yRange={-110} rotate={28} />
      <FloatingLeaf className="bottom-[-40px] left-[35%] hidden lg:block" yRange={70} rotate={6} />

      <div className="relative mx-auto w-full max-w-7xl pb-10 pt-24 md:pt-32">
        {/* Eyebrow */}
        <motion.div
          initial={{ opacity: 0, y: 20 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.7, ease: [0.22, 1, 0.36, 1] }}
          className="inline-flex items-center gap-3 rounded-full border border-forest-700/60 bg-forest-900/60 px-3 py-1.5 backdrop-blur-md"
        >
          <span className="h-2 w-2 animate-pulse rounded-full bg-scan shadow-[0_0_8px_#00ff88]" />
          <span className="font-mono text-[11px] uppercase tracking-[0.22em] text-forest-200">
            ensemble · 6 models · 29 classes
          </span>
          <span className="h-3 w-px bg-forest-700" />
          <span className="font-mono text-[11px] text-forest-400">
            v1.0 · {new Date().getFullYear()}
          </span>
        </motion.div>

        {/* Headline */}
        <h1 className="mt-7 font-display text-[12vw] font-semibold leading-[0.98] tracking-[-0.035em] text-white md:text-[88px] lg:text-[112px]">
          <span className="flex flex-wrap gap-x-[0.28em] gap-y-2">
            {HEADLINE.map((w, i) => (
              <motion.span
                key={i}
                custom={i}
                variants={wordReveal}
                initial="hidden"
                animate="visible"
                className={`inline-block ${
                  w.startsWith('any')
                    ? 'italic font-light text-forest-200'
                    : ''
                } ${w.startsWith('instantly') ? 'text-forest-300' : ''}`}
              >
                {w}
              </motion.span>
            ))}
          </span>
        </h1>

        {/* Sub */}
        <motion.p
          initial={{ opacity: 0, y: 18 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8, delay: 0.7, ease: [0.22, 1, 0.36, 1] }}
          className="mt-7 max-w-2xl text-lg leading-relaxed text-forest-200 md:text-xl"
        >
          A six-model deep-learning ensemble trained on twenty-nine medicinal
          plant species. Drop a leaf, compare the model evidence, and get a
          clear species verdict.
        </motion.p>

        {/* CTAs */}
        <motion.div
          initial={{ opacity: 0, y: 16 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.8, delay: 0.95, ease: [0.22, 1, 0.36, 1] }}
          className="mt-10 flex flex-wrap items-center gap-4"
        >
          <Link href="/scan" className="primary-btn !px-6 !py-3 text-sm">
            <ScanLine size={16} />
            Start scanning
          </Link>
          <Link href="/evaluation" className="ghost-btn !px-5 !py-3 text-sm">
            <BookText size={16} />
            View research
          </Link>
        </motion.div>

        {/* Specimen marker — scientific feel */}
        <motion.div
          initial={{ opacity: 0 }}
          animate={{ opacity: 1 }}
          transition={{ delay: 1.4, duration: 1 }}
          className="mt-16 flex items-center gap-4 font-mono text-[11px] uppercase tracking-[0.28em] text-forest-500 md:mt-20"
        >
          <span className="block h-px w-12 bg-forest-700" />
          specimen 001 · scroll to inspect
          <span className="block h-px w-24 bg-gradient-to-r from-forest-700 to-transparent" />
        </motion.div>
      </div>
    </section>
  );
}
