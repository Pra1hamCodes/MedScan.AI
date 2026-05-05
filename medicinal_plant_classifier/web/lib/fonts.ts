import { Fraunces, Manrope, JetBrains_Mono } from 'next/font/google';

// Display: Fraunces — refined editorial serif with optical-size variation, gives the
// research-paper / botanical-monograph feeling without the generic Space Grotesk look.
export const display = Fraunces({
  subsets: ['latin'],
  variable: '--font-display',
  weight: ['500', '600', '700', '900'],
  style: ['normal', 'italic'],
  display: 'swap',
});

// Body: Manrope — geometric humanist sans, more characterful than Inter,
// pairs well with Fraunces.
export const body = Manrope({
  subsets: ['latin'],
  variable: '--font-body',
  weight: ['400', '500', '600', '700'],
  display: 'swap',
});

// Data readouts: JetBrains Mono.
export const mono = JetBrains_Mono({
  subsets: ['latin'],
  variable: '--font-mono',
  weight: ['400', '500', '600'],
  display: 'swap',
});
