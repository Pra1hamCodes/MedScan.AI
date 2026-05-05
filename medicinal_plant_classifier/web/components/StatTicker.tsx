'use client';
import { useEffect, useRef, useState } from 'react';
import { useInView } from 'framer-motion';

interface Item {
  value: number;
  suffix?: string;
  precision?: number;
  label: string;
  hint?: string;
}

const ITEMS: Item[] = [
  { value: 6, label: 'Models', hint: 'in the ensemble' },
  { value: 29, label: 'Classes', hint: 'medicinal species' },
  { value: 3, label: 'Strategies', hint: 'soft, weighted, hard' },
];

function CountUp({ to, precision = 0 }: { to: number; precision?: number }) {
  const [val, setVal] = useState(0);
  const ref = useRef<HTMLSpanElement>(null);
  const inView = useInView(ref, { once: true, margin: '-80px' });

  useEffect(() => {
    if (!inView) return;
    const start = performance.now();
    const dur = 1400;
    let raf = 0;
    const tick = (t: number) => {
      const p = Math.min(1, (t - start) / dur);
      const eased = 1 - Math.pow(1 - p, 3);
      setVal(to * eased);
      if (p < 1) raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [inView, to]);

  return (
    <span ref={ref} className="data tabular-nums">
      {val.toFixed(precision)}
    </span>
  );
}

export default function StatTicker() {
  return (
    <section className="relative z-20 border-y border-forest-800/40 bg-forest-900/55 backdrop-blur-md">
      <div className="mx-auto grid max-w-7xl grid-cols-1 divide-y divide-forest-800/50 px-6 sm:grid-cols-3 sm:divide-x sm:divide-y-0 md:px-8">
        {ITEMS.map((it) => (
          <div
            key={it.label}
            className="flex flex-col gap-1 px-2 py-7"
          >
            <span className="font-display text-3xl font-semibold tracking-tight text-white md:text-4xl">
              <CountUp to={it.value} precision={it.precision} />
              {it.suffix && (
                <span className="ml-0.5 text-forest-300">{it.suffix}</span>
              )}
            </span>
            <span className="label">{it.label}</span>
            {it.hint && (
              <span className="font-mono text-[11px] text-forest-500">
                {it.hint}
              </span>
            )}
          </div>
        ))}
      </div>
    </section>
  );
}
