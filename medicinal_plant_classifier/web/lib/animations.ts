import type { Variants } from 'framer-motion';

export const fadeUp: Variants = {
  hidden: { opacity: 0, y: 36 },
  visible: (i: number = 0) => ({
    opacity: 1,
    y: 0,
    transition: {
      duration: 0.65,
      delay: i * 0.08,
      ease: [0.22, 1, 0.36, 1],
    },
  }),
};

export const fadeIn: Variants = {
  hidden: { opacity: 0 },
  visible: { opacity: 1, transition: { duration: 0.6 } },
};

export const staggerContainer: Variants = {
  hidden: {},
  visible: {
    transition: { staggerChildren: 0.12, delayChildren: 0.1 },
  },
};

export const cardHover: Variants = {
  rest: { y: 0, boxShadow: '0 8px 32px rgba(0,0,0,0.5)' },
  hover: {
    y: -6,
    boxShadow: '0 22px 48px rgba(0,0,0,0.7), 0 0 16px rgba(34,185,109,0.18)',
    transition: { duration: 0.3, ease: [0.22, 1, 0.36, 1] },
  },
};

export const wordReveal: Variants = {
  hidden: { y: 60, opacity: 0, filter: 'blur(8px)' },
  visible: (i: number = 0) => ({
    y: 0,
    opacity: 1,
    filter: 'blur(0px)',
    transition: {
      duration: 0.85,
      delay: 0.1 + i * 0.08,
      ease: [0.22, 1, 0.36, 1],
    },
  }),
};
