import Link from 'next/link';

export default function Logo({ size = 28 }: { size?: number }) {
  return (
    <Link
      href="/"
      className="group inline-flex items-center gap-2.5 leading-none"
    >
      <span
        className="relative inline-flex items-center justify-center rounded-lg bg-forest-800/60 ring-1 ring-forest-600/40 transition-all group-hover:ring-forest-400/70 group-hover:bg-forest-700/70"
        style={{ width: size + 8, height: size + 8 }}
      >
        <svg
          width={size}
          height={size}
          viewBox="0 0 32 32"
          fill="none"
          className="drop-shadow-[0_0_6px_rgba(34,185,109,0.55)]"
        >
          <path
            d="M16 3 C 8 9 4 16 4 22 C 4 26 7 28 11 28 C 18 28 26 21 28 7 C 22 8 18 9 14 12"
            stroke="#22b96d"
            strokeWidth="1.6"
            strokeLinejoin="round"
            strokeLinecap="round"
          />
          <path
            d="M16 4 C 14 12 12 18 8 26"
            stroke="#65d197"
            strokeWidth="1"
            strokeLinecap="round"
            opacity="0.85"
          />
          <circle cx="11" cy="22" r="1.4" fill="#a8e8bf" />
        </svg>
      </span>
      <span className="font-display text-[19px] font-semibold tracking-tight text-white">
        med<span className="italic font-medium text-forest-300">scan</span>
        <span className="ml-0.5 font-mono text-[12px] font-medium text-forest-400">
          .ai
        </span>
      </span>
    </Link>
  );
}
