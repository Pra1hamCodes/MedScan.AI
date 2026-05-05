import type { Config } from 'tailwindcss';

const config: Config = {
  content: [
    './app/**/*.{ts,tsx}',
    './components/**/*.{ts,tsx}',
    './lib/**/*.{ts,tsx}',
  ],
  theme: {
    extend: {
      colors: {
        forest: {
          50: '#f0faf4',
          100: '#d6f5e3',
          200: '#a8e8bf',
          300: '#65d197',
          400: '#22b96d',
          500: '#16894e',
          600: '#0f6338',
          700: '#0a4428',
          800: '#072e1b',
          900: '#040f09',
        },
        leaf: {
          light: '#a8e8bf',
          mid: '#22b96d',
          dark: '#0a4428',
        },
        scan: '#00ff88',
        surface: {
          glass: 'rgba(7, 46, 27, 0.55)',
          card: 'rgba(4, 15, 9, 0.72)',
          overlay: 'rgba(0, 0, 0, 0.48)',
        },
      },
      fontFamily: {
        display: ['var(--font-display)', 'system-ui', 'sans-serif'],
        body: ['var(--font-body)', 'system-ui', 'sans-serif'],
        mono: ['var(--font-mono)', 'ui-monospace', 'monospace'],
      },
      boxShadow: {
        card: '0 8px 32px rgba(0, 0, 0, 0.5)',
        cardHover: '0 20px 48px rgba(0, 0, 0, 0.7)',
        glow: '0 0 12px rgba(34, 185, 109, 0.3)',
        scanGlow: '0 0 20px #00ff88, 0 0 40px rgba(0, 255, 136, 0.4)',
      },
      animation: {
        'pulse-slow': 'pulseSlow 3s ease-in-out infinite',
        'firefly': 'firefly 5s ease-in-out infinite',
        'leaf-fall': 'leafFall 1.4s ease-in forwards',
        'travel-down': 'travelDown 4s linear infinite',
        'shimmer': 'shimmer 2s linear infinite',
        'clip-reveal': 'clipReveal 1.4s cubic-bezier(0.22, 1, 0.36, 1) forwards',
      },
      keyframes: {
        pulseSlow: {
          '0%,100%': { transform: 'scale(1)', opacity: '1' },
          '50%': { transform: 'scale(1.04)', opacity: '0.9' },
        },
        firefly: {
          '0%, 100%': { opacity: '0', transform: 'translateY(0)' },
          '50%': { opacity: '0.65', transform: 'translateY(-8px)' },
        },
        leafFall: {
          '0%': { transform: 'translateY(-20px) rotate(0deg)', opacity: '1' },
          '100%': { transform: 'translateY(220px) rotate(var(--rot, 360deg))', opacity: '0' },
        },
        travelDown: {
          '0%': { top: '0%' },
          '100%': { top: '100%' },
        },
        shimmer: {
          '0%': { backgroundPosition: '-200% 0' },
          '100%': { backgroundPosition: '200% 0' },
        },
        clipReveal: {
          '0%': { clipPath: 'inset(0 100% 0 0)' },
          '100%': { clipPath: 'inset(0 0% 0 0)' },
        },
      },
      backgroundImage: {
        'shimmer-gradient':
          'linear-gradient(110deg, transparent 30%, rgba(34,185,109,0.18) 50%, transparent 70%)',
      },
    },
  },
  plugins: [],
};

export default config;
