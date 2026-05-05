'use client';
import { motion } from 'framer-motion';
import { Eye } from 'lucide-react';
import type { MemberPrediction } from '@/lib/api';

export default function GradCamGrid({ members }: { members: MemberPrediction[] }) {
  const withCam = members.filter((m) => m.gradcam);
  if (!withCam.length) {
    return (
      <div className="rounded-xl border border-dashed border-forest-700/40 bg-forest-900/40 p-6 text-center font-mono text-xs text-forest-500">
        No Grad-CAM data returned.
      </div>
    );
  }
  return (
    <div className="flex flex-col gap-4">
      <div className="flex items-center justify-between gap-4">
        <span className="label inline-flex items-center gap-2">
          <Eye size={12} />
          per-model attention
        </span>
        {/* Legend strip */}
        <div className="flex items-center gap-2">
          <span className="font-mono text-[10px] uppercase tracking-widest text-forest-600">
            low
          </span>
          <span
            className="h-2 w-32 rounded-full"
            style={{
              background:
                'linear-gradient(90deg, #1e3a8a, #16894e, #fde047, #dc2626)',
            }}
          />
          <span className="font-mono text-[10px] uppercase tracking-widest text-forest-300">
            high
          </span>
        </div>
      </div>

      <div className="grid grid-cols-2 gap-3 md:grid-cols-3">
        {withCam.map((m, i) => (
          <motion.figure
            key={m.key}
            initial={{ opacity: 0, scale: 0.96 }}
            animate={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.5, delay: i * 0.06 }}
            className="overflow-hidden rounded-xl border border-forest-800/60 bg-forest-900/60"
          >
            <div className="relative aspect-square">
              {/* eslint-disable-next-line @next/next/no-img-element */}
              <img
                src={m.gradcam!.data_uri}
                alt={`Grad-CAM for ${m.key}`}
                className="h-full w-full object-cover"
              />
            </div>
            <figcaption className="flex items-center justify-between gap-2 border-t border-forest-800/50 bg-forest-900/80 px-3 py-2">
              <span className="font-mono text-[11px] text-forest-200">
                {m.key.replace(/^project\d_/, '')}
              </span>
              <span className="font-mono text-[10px] text-forest-500">
                {m.image_size}px
              </span>
            </figcaption>
          </motion.figure>
        ))}
      </div>

      <p className="rounded-xl border border-forest-800/50 bg-forest-900/40 p-3 text-[12px] leading-relaxed text-forest-400">
        Each heatmap shows which leaf regions — veins, edges, surface texture —
        each model weighted most heavily when reaching its verdict. Compare
        across models to see whether they agree on the salient features.
      </p>
    </div>
  );
}
