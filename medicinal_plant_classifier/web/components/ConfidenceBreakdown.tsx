'use client';
import { motion } from 'framer-motion';
import type { TopK } from '@/lib/api';
import { prettyClassName } from '@/lib/constants';

export default function ConfidenceBreakdown({ items }: { items: TopK[] }) {
  const top3 = items.slice(0, 3);
  const max = top3[0]?.score ?? 1;
  return (
    <div className="flex flex-col gap-3">
      <span className="label">top predictions</span>
      <div className="flex flex-col gap-3">
        {top3.map((t, i) => {
          const pct = (t.score / max) * 100;
          return (
            <div key={t.class} className="flex flex-col gap-1.5">
              <div className="flex items-baseline justify-between gap-3">
                <span
                  className={`font-mono text-sm ${
                    i === 0 ? 'text-white' : 'text-forest-200'
                  }`}
                >
                  {prettyClassName(t.class)}
                </span>
                <span
                  className={`font-mono tabular-nums text-xs ${
                    i === 0 ? 'text-white' : 'text-forest-400'
                  }`}
                >
                  {(t.score * 100).toFixed(2)}
                  <span className="text-forest-600">%</span>
                </span>
              </div>
              <div className="relative h-1.5 overflow-hidden rounded-full bg-forest-800/60">
                <motion.div
                  initial={{ width: 0 }}
                  animate={{ width: `${pct}%` }}
                  transition={{
                    duration: 0.9,
                    delay: 0.1 + i * 0.1,
                    ease: [0.22, 1, 0.36, 1],
                  }}
                  className={
                    i === 0
                      ? 'h-full bg-gradient-to-r from-forest-400 to-scan shadow-[0_0_10px_rgba(0,255,136,0.4)]'
                      : 'h-full bar-fill'
                  }
                />
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
