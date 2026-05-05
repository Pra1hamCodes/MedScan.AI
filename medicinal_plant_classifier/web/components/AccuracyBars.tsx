'use client';
import { motion, useInView } from 'framer-motion';
import { useRef } from 'react';
import { MODELS, ENSEMBLE_ACCURACY } from '@/lib/constants';

const MAX = 1.0;

export default function AccuracyBars({
  showEnsemble = false,
  compact = false,
}: {
  showEnsemble?: boolean;
  compact?: boolean;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const inView = useInView(ref, { once: true, margin: '-60px' });

  const rows = [
    ...(showEnsemble
      ? [
          {
            key: 'ensemble',
            displayName: 'ENSEMBLE (soft)',
            backbone: 'mean of all member probabilities',
            accuracy: ENSEMBLE_ACCURACY,
            isEnsemble: true,
          },
        ]
      : []),
    ...MODELS.map((m) => ({ ...m, isEnsemble: false })),
  ];

  return (
    <div ref={ref} className={`flex flex-col ${compact ? 'gap-2' : 'gap-4'}`}>
      {rows.map((row, i) => {
        const pct = (row.accuracy / MAX) * 100;
        return (
          <div key={row.key} className="grid grid-cols-12 items-center gap-3">
            <div
              className={`col-span-5 truncate ${
                compact
                  ? 'text-[11px]'
                  : 'text-xs md:text-sm'
              } ${row.isEnsemble ? 'text-forest-200' : 'text-forest-300'}`}
            >
              <span
                className={`font-mono ${
                  row.isEnsemble ? 'font-semibold tracking-wide text-white' : ''
                }`}
              >
                {row.displayName}
              </span>
              {!compact && !row.isEnsemble && (
                <span className="ml-2 hidden font-mono text-[10px] uppercase tracking-widest text-forest-600 lg:inline">
                  {(row as { backbone: string }).backbone}
                </span>
              )}
            </div>
            <div className="col-span-5 md:col-span-6">
              <div
                className={`relative w-full overflow-hidden rounded-full bg-forest-800/60 ${
                  compact ? 'h-1' : row.isEnsemble ? 'h-2.5' : 'h-1.5'
                }`}
              >
                <motion.div
                  initial={{ width: 0 }}
                  animate={inView ? { width: `${pct}%` } : { width: 0 }}
                  transition={{
                    duration: 1.2,
                    delay: i * 0.08,
                    ease: [0.22, 1, 0.36, 1],
                  }}
                  className={`h-full rounded-full ${
                    row.isEnsemble
                      ? 'bg-gradient-to-r from-forest-300 via-forest-400 to-scan shadow-[0_0_12px_rgba(34,185,109,0.6)]'
                      : 'bar-fill'
                  }`}
                />
              </div>
            </div>
            <div
              className={`col-span-2 text-right font-mono tabular-nums ${
                compact ? 'text-[11px]' : 'text-xs md:text-sm'
              } ${row.isEnsemble ? 'font-semibold text-white' : 'text-forest-200'}`}
            >
              {(row.accuracy * 100).toFixed(2)}
              <span className="text-forest-500">%</span>
            </div>
          </div>
        );
      })}
    </div>
  );
}
