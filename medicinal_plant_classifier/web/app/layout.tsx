import type { Metadata, Viewport } from 'next';
import { display, body, mono } from '@/lib/fonts';
import ForestBackground from '@/components/ForestBackground';
import Navbar from '@/components/Navbar';
import Footer from '@/components/Footer';
import './globals.css';

export const metadata: Metadata = {
  title: 'MedScan.AI · Medicinal Plant Identification',
  description:
    'Six-model deep-learning ensemble for identifying 29 medicinal plant species from leaf images.',
};

export const viewport: Viewport = {
  themeColor: '#040f09',
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html
      lang="en"
      className={`${display.variable} ${body.variable} ${mono.variable}`}
    >
      <body className="font-body text-forest-100 antialiased">
        <ForestBackground />
        <div className="relative z-20 flex min-h-screen flex-col">
          <Navbar />
          <main className="flex-1 pt-16">{children}</main>
          <Footer />
        </div>
      </body>
    </html>
  );
}
