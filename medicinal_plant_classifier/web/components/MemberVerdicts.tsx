'use client';
import { motion } from 'framer-motion';
import type { MemberPrediction } from '@/lib/api';
import { prettyClassName } from '@/lib/constants';

export default function MemberVerdicts({
  members,
  finalClass,
}: {
  members: MemberPrediction[];
  finalClass: string;
}) {
  return (
    <div className="flex flex-col gap-2.5">
      <span className="label">individual member verdicts</span>
      <div className="overflow-hidden rounded-xl border border-forest-800/60 bg-forest-900/40">
        {members.map((m, i) => {
          const agrees = m.predicted_class === finalClass;
          return (
            <motion.div
              key={m.key}
              initial={{ opacity: 0, x: -12 }}
              animate={{ opacity: 1, x: 0 }}
              transition={{ duration: 0.45, delay: 0.05 + i * 0.06 }}
              className={`grid grid-cols-12 items-center gap-2 border-b border-forest-800/40 px-3 py-2.5 text-[12px] last:border-b-0 ${
                agrees ? 'bg-forest-700/10' : ''
              }`}
            >
              <div className="col-span-1 flex items-center justify-center">
                <span
                  className={`block h-1.5 w-1.5 rounded-full ${
                    agrees ? 'bg-scan shadow-[0_0_6px_#00ff88]' : 'bg-forest-600'
                  }`}
                />
              </div>
              <span className="col-span-5 truncate font-mono text-forest-200">
                {m.key.replace(/^project\d_/, '')}
              </span>
              <span
                className={`col-span-4 truncate ${
                  agrees ? 'text-white' : 'text-forest-400'
                }`}
              >
                {prettyClassName(m.predicted_class)}
              </span>
              <span className="col-span-2 text-right font-mono tabular-nums text-forest-300">
                {(m.confidence * 100).toFixed(1)}%
              </span>
            </motion.div>
          );
        })}
      </div>
    </div>
  );
}
