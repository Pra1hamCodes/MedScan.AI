'use client';
import { useEffect, useMemo, useRef, useState } from 'react';

interface Firefly {
  id: number;
  top: number;
  left: number;
  delay: number;
  duration: number;
  size: number;
}

export default function ForestBackground() {
  const [videoOk, setVideoOk] = useState(true);
  const ref = useRef<HTMLVideoElement>(null);

  const fireflies = useMemo<Firefly[]>(
    () =>
      Array.from({ length: 14 }, (_, i) => ({
        id: i,
        top: Math.random() * 100,
        left: Math.random() * 100,
        delay: Math.random() * 5,
        duration: 3 + Math.random() * 4,
        size: 2 + Math.random() * 3,
      })),
    [],
  );

  useEffect(() => {
    const v = ref.current;
    if (!v) return;
    const onErr = () => setVideoOk(false);
    v.addEventListener('error', onErr);
    return () => v.removeEventListener('error', onErr);
  }, []);

  return (
    <div className="fixed inset-0 z-0 overflow-hidden bg-forest-900">
      {videoOk && (
        <video
          ref={ref}
          autoPlay
          muted
          loop
          playsInline
          preload="auto"
          poster="/images/forest-poster.jpg"
          className="absolute inset-0 h-full w-full object-cover opacity-[0.95]"
        >
          {/* User-provided 4K forest canopy footage. */}
          <source src="/videos/forest-loop.mp4" type="video/mp4" />
        </video>
      )}

      {/* Radial-gradient fallback under the video so an unloaded video still looks intentional */}
      <div
        aria-hidden
        className="absolute inset-0"
        style={{
          background:
            'radial-gradient(120% 80% at 70% 0%, rgba(34,185,109,0.08) 0%, transparent 60%), radial-gradient(140% 80% at 0% 100%, rgba(15,99,56,0.5) 0%, rgba(4,15,9,0.95) 70%)',
        }}
      />

      {/* Forest tint overlay — dominant green wash with vignette */}
      <div
        aria-hidden
        className="absolute inset-0"
        style={{
          background:
            'linear-gradient(180deg, rgba(4,15,9,0.48) 0%, rgba(7,46,27,0.34) 35%, rgba(7,46,27,0.42) 70%, rgba(4,15,9,0.57) 100%)',
        }}
      />

      {/* Subtle vertical scan lines — adds the research-instrument feel */}
      <div
        aria-hidden
        className="absolute inset-0 opacity-[0.07] mix-blend-soft-light"
        style={{
          backgroundImage:
            'repeating-linear-gradient(90deg, rgba(168,232,191,0.25) 0px, rgba(168,232,191,0.25) 1px, transparent 1px, transparent 4px)',
        }}
      />

      {/* Fireflies */}
      {fireflies.map((f) => (
        <span
          key={f.id}
          className="firefly"
          style={{
            top: `${f.top}%`,
            left: `${f.left}%`,
            width: `${f.size}px`,
            height: `${f.size}px`,
            animation: `firefly ${f.duration}s ease-in-out ${f.delay}s infinite`,
          }}
        />
      ))}

      {/* Grain */}
      <div
        aria-hidden
        className="absolute inset-0 opacity-[0.04] mix-blend-overlay"
        style={{
          backgroundImage:
            "url(\"data:image/svg+xml;utf8,<svg xmlns='http://www.w3.org/2000/svg' width='200' height='200'><filter id='n'><feTurbulence type='fractalNoise' baseFrequency='0.9' numOctaves='2' stitchTiles='stitch'/></filter><rect width='100%' height='100%' filter='url(%23n)'/></svg>\")",
        }}
      />
    </div>
  );
}
