import Link from 'next/link';
import { Github, Linkedin, Leaf } from 'lucide-react';
import { CONTRIBUTORS } from '@/lib/constants';
import Logo from './Logo';

export default function Footer() {
  return (
    <footer className="relative z-20 mt-24 border-t border-forest-800/60 bg-forest-900/85 backdrop-blur-md">
      <div className="mx-auto grid max-w-7xl gap-12 px-6 py-14 md:grid-cols-12 md:px-8">
        <div className="md:col-span-5">
          <Logo />
          <p className="mt-4 max-w-md text-sm leading-relaxed text-forest-300">
            Ensemble deep learning for medicinal plant identification. Six
            architectures, twenty-nine species, one verdict.
          </p>
          <div className="mt-5 inline-flex items-center gap-3 rounded-full border border-forest-700/60 bg-forest-800/40 py-1.5 pl-1.5 pr-4">
            <span className="grid h-7 w-7 place-items-center rounded-full bg-forest-400/15 ring-1 ring-forest-400/40">
              <span className="h-2 w-2 animate-pulse rounded-full bg-scan shadow-[0_0_8px_#00ff88]" />
            </span>
            <span className="font-mono text-sm text-forest-100">six-model ensemble</span>
            <span className="label !text-[10px]">research build</span>
          </div>
        </div>

        <div className="md:col-span-4">
          <p className="label">Creator</p>
          <ul className="mt-4 space-y-2">
            {CONTRIBUTORS.map((c) => (
              <li
                key={c.name}
                className="flex items-baseline justify-between gap-3 border-b border-forest-800/50 pb-2 text-sm"
              >
                <span className="text-forest-100">
                  {c.name}
                </span>
                <span className="font-mono text-[11px] uppercase tracking-widest text-forest-500">
                  {c.role}
                </span>
              </li>
            ))}
          </ul>
        </div>

        <div className="md:col-span-3">
          <p className="label">Connect</p>
          <div className="mt-4 flex flex-col gap-3">
            <Link
              href="https://github.com/Pra1hamCodes"
              target="_blank"
              rel="noreferrer"
              className="ghost-btn group justify-between"
            >
              <span className="inline-flex items-center gap-2">
                <Github size={14} />
                GitHub
              </span>
              <span className="font-mono text-[10px] text-forest-500 transition group-hover:text-forest-300">
                ↗
              </span>
            </Link>
            <Link
              href="https://www.linkedin.com/in/prathmesh-pandey1103"
              target="_blank"
              rel="noreferrer"
              className="ghost-btn group justify-between"
            >
              <span className="inline-flex items-center gap-2">
                <Linkedin size={14} />
                Connect
              </span>
              <span className="font-mono text-[10px] text-forest-500 transition group-hover:text-forest-300">
                ↗
              </span>
            </Link>
          </div>
        </div>
      </div>

      <div className="border-t border-forest-800/60 bg-forest-900/80">
        <div className="mx-auto flex max-w-7xl flex-col items-start justify-between gap-3 px-6 py-5 text-xs text-forest-500 md:flex-row md:items-center md:px-8">
          <p className="font-mono">
            built with TensorFlow · MobileNetV2 · EfficientNetB0 · Flask · Next.js
          </p>
          <p className="inline-flex items-center gap-2">
            <Leaf size={12} className="text-forest-600" />
            <span>© 2025 MedScan · Prathmesh Pandey</span>
          </p>
        </div>
      </div>
    </footer>
  );
}
