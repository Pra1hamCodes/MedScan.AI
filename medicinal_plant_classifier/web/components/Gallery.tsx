'use client';
import Image from 'next/image';
import { useEffect, useRef, useState } from 'react';

export default function Gallery({
  src,
  alt,
  caption,
  badge,
  width = 1280,
  height = 720,
}: {
  src: string;
  alt: string;
  caption?: React.ReactNode;
  badge?: string;
  width?: number;
  height?: number;
}) {
  const ref = useRef<HTMLDivElement>(null);
  const [seen, setSeen] = useState(false);

  useEffect(() => {
    const el = ref.current;
    if (!el) return;
    const obs = new IntersectionObserver(
      (entries) => {
        entries.forEach((e) => {
          if (e.isIntersecting) setSeen(true);
        });
      },
      { threshold: 0.18 },
    );
    obs.observe(el);
    return () => obs.disconnect();
  }, []);

  return (
    <figure
      ref={ref}
      className="glass-card relative overflow-hidden"
    >
      {badge && (
        <span className="absolute left-4 top-4 z-10 rounded-full border border-forest-600/40 bg-forest-900/80 px-3 py-1 font-mono text-[10px] uppercase tracking-widest text-forest-200 backdrop-blur">
          {badge}
        </span>
      )}
      <div
        className={`clip-on-view ${seen ? 'in-view' : ''} relative bg-forest-900/40`}
      >
        <Image
          src={src}
          alt={alt}
          width={width}
          height={height}
          className="h-auto w-full"
          unoptimized
        />
      </div>
      {caption && (
        <figcaption className="border-t border-forest-800/50 bg-forest-900/40 px-5 py-3 text-xs text-forest-400">
          {caption}
        </figcaption>
      )}
    </figure>
  );
}
