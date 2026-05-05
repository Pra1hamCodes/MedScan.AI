'use client';
import { useCallback, useEffect, useRef, useState } from 'react';

export interface LeafParticle {
  id: number;
  left: number;
  duration: number;
  delay: number;
  rotation: number;
  size: number;
  glyph: string;
}

const GLYPHS = ['🌿', '🍃', '🌱'];

function rand(min: number, max: number) {
  return min + Math.random() * (max - min);
}

export function useLeafRain() {
  const [particles, setParticles] = useState<LeafParticle[]>([]);
  const idRef = useRef(0);
  const timerRef = useRef<ReturnType<typeof setTimeout> | null>(null);

  const spawn = useCallback((count = 14) => {
    const newOnes: LeafParticle[] = Array.from({ length: count }, () => ({
      id: idRef.current++,
      left: rand(-4, 104),
      duration: rand(0.9, 1.6),
      delay: rand(0, 0.4),
      rotation: rand(-540, 540),
      size: rand(10, 18),
      glyph: GLYPHS[Math.floor(Math.random() * GLYPHS.length)],
    }));
    setParticles(newOnes);
    if (timerRef.current) clearTimeout(timerRef.current);
    const longest = Math.max(...newOnes.map((p) => p.duration + p.delay));
    timerRef.current = setTimeout(() => setParticles([]), longest * 1000 + 250);
  }, []);

  const clear = useCallback(() => {
    if (timerRef.current) clearTimeout(timerRef.current);
    setParticles([]);
  }, []);

  useEffect(() => {
    return () => {
      if (timerRef.current) clearTimeout(timerRef.current);
    };
  }, []);

  return { particles, spawn, clear };
}
