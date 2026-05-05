'use client';
import { Vote, Weight, BarChart2, type LucideIcon } from 'lucide-react';
import type { Strategy } from '@/lib/api';

const OPTIONS: { value: Strategy; label: string; icon: LucideIcon; hint: string }[] = [
  { value: 'soft', label: 'Soft', icon: Vote, hint: 'mean of probabilities · default' },
  { value: 'weighted', label: 'Weighted', icon: Weight, hint: 'mean weighted by member' },
  { value: 'hard', label: 'Hard', icon: BarChart2, hint: 'majority vote on argmax' },
];

export default function StrategyPicker({
  value,
  onChange,
  disabled,
}: {
  value: Strategy;
  onChange: (s: Strategy) => void;
  disabled?: boolean;
}) {
  return (
    <div className="flex flex-col gap-2">
      <span className="label">strategy</span>
      <div
        className={`inline-flex w-full overflow-hidden rounded-xl border border-forest-700/60 bg-forest-900/50 backdrop-blur-md transition ${
          disabled ? 'opacity-60' : ''
        }`}
        role="radiogroup"
      >
        {OPTIONS.map((o) => {
          const active = value === o.value;
          return (
            <button
              key={o.value}
              role="radio"
              aria-checked={active}
              disabled={disabled}
              onClick={() => onChange(o.value)}
              className={`group relative flex flex-1 items-center justify-center gap-2 px-4 py-3 text-sm transition ${
                active
                  ? 'bg-gradient-to-b from-forest-500/40 to-forest-700/60 text-white shadow-[inset_0_-2px_0_#22b96d]'
                  : 'text-forest-300 hover:bg-forest-800/40 hover:text-white'
              } ${disabled ? 'cursor-not-allowed' : 'cursor-pointer'}`}
              title={o.hint}
            >
              <o.icon size={14} className={active ? 'text-scan' : 'text-forest-500'} />
              <span className="font-medium">{o.label}</span>
              {o.value === 'soft' && (
                <span className="ml-1 hidden rounded-full bg-forest-700/60 px-1.5 py-0.5 font-mono text-[9px] uppercase tracking-widest text-forest-300 lg:inline">
                  default
                </span>
              )}
            </button>
          );
        })}
      </div>
    </div>
  );
}
