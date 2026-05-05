'use client';
import { useEffect, useRef } from 'react';
import gsap from 'gsap';

export default function BioScan({
  active,
  onComplete,
  duration = 2.4,
}: {
  active: boolean;
  onComplete?: () => void;
  duration?: number;
}) {
  const barRef = useRef<HTMLDivElement>(null);
  const tlRef = useRef<gsap.core.Timeline | null>(null);

  useEffect(() => {
    const bar = barRef.current;
    if (!bar) return;
    if (!active) {
      tlRef.current?.kill();
      tlRef.current = null;
      gsap.set(bar, { opacity: 0, top: '0%' });
      return;
    }
    const tl = gsap.timeline({
      onComplete: () => {
        gsap.to(bar, { opacity: 0, duration: 0.3 });
        onComplete?.();
      },
    });
    tlRef.current = tl;
    tl.set(bar, { opacity: 1, top: '0%' })
      .to(bar, {
        top: '100%',
        duration,
        ease: 'power1.inOut',
      })
      .to(bar, { top: '0%', duration: duration * 0.85, ease: 'power1.inOut' }, '+=0');

    return () => {
      tl.kill();
    };
  }, [active, duration, onComplete]);

  return <div ref={barRef} className="scan-bar" style={{ opacity: 0 }} />;
}
