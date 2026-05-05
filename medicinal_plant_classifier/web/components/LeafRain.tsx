'use client';
import type { LeafParticle } from '@/lib/useLeafRain';

export default function LeafRain({ particles }: { particles: LeafParticle[] }) {
  if (!particles.length) return null;
  return (
    <div className="pointer-events-none absolute inset-0 overflow-hidden">
      {particles.map((p) => (
        <span
          key={p.id}
          className="leaf-particle"
          style={
            {
              left: `${p.left}%`,
              fontSize: `${p.size}px`,
              ['--dur' as any]: `${p.duration}s`,
              ['--delay' as any]: `${p.delay}s`,
              ['--rot' as any]: `${p.rotation}deg`,
            } as React.CSSProperties
          }
        >
          {p.glyph}
        </span>
      ))}
    </div>
  );
}
