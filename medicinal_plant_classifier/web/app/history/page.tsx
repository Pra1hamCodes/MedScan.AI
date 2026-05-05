'use client';
import Link from 'next/link';
import { useState } from 'react';
import { motion, AnimatePresence } from 'framer-motion';
import { Microscope, X, Trash2, ScanLine } from 'lucide-react';
import { formatDistanceToNow } from 'date-fns';
import PageHeader from '@/components/PageHeader';
import { useLocalHistory } from '@/lib/useLocalHistory';
import { prettyClassName } from '@/lib/constants';

export default function HistoryPage() {
  const { entries, hydrated, remove, clear } = useLocalHistory();
  const [confirmClear, setConfirmClear] = useState(false);

  return (
    <section className="mx-auto max-w-7xl px-6 py-16 md:px-8">
      <PageHeader
        eyebrow="scan history"
        title={
          <>
            Recently <span className="italic font-light text-forest-200">identified</span>
          </>
        }
        description="Every scan you've run lives here, persisted to your browser. Re-open a result, or wipe the lot."
        side={
          entries.length > 0 ? (
            <button
              onClick={() => setConfirmClear(true)}
              className="ghost-btn !py-2 text-xs !text-forest-400 hover:!text-red-300"
            >
              <Trash2 size={13} />
              Clear all
            </button>
          ) : null
        }
      />

      {hydrated && entries.length === 0 && (
        <div className="mt-16 flex flex-col items-center justify-center gap-5 rounded-2xl border border-dashed border-forest-700/50 bg-forest-900/30 px-6 py-20 text-center backdrop-blur">
          <Microscope className="h-12 w-12 text-forest-700" strokeWidth={1.4} />
          <div>
            <p className="font-display text-2xl font-semibold text-white">
              No scans yet
            </p>
            <p className="mt-1 text-sm text-forest-400">
              Drop a leaf into the scanner to populate this dashboard.
            </p>
          </div>
          <Link href="/scan" className="primary-btn">
            <ScanLine size={14} />
            Start scanning
          </Link>
        </div>
      )}

      {hydrated && entries.length > 0 && (
        <motion.div
          layout
          className="mt-12 grid grid-cols-2 gap-4 md:grid-cols-3 lg:grid-cols-4"
        >
          <AnimatePresence>
            {entries.map((e) => (
              <motion.div
                layout
                key={e.id}
                initial={{ opacity: 0, scale: 0.9 }}
                animate={{ opacity: 1, scale: 1 }}
                exit={{ opacity: 0, scale: 0.9 }}
                transition={{ duration: 0.3, ease: [0.22, 1, 0.36, 1] }}
                className="group relative overflow-hidden rounded-2xl border border-forest-800/50 bg-surface-card backdrop-blur-md transition hover:-translate-y-1 hover:border-forest-500/60 hover:shadow-cardHover"
              >
                <button
                  onClick={() => remove(e.id)}
                  className="absolute right-2 top-2 z-10 grid h-7 w-7 place-items-center rounded-full border border-forest-700/60 bg-forest-900/80 text-forest-300 opacity-0 backdrop-blur transition hover:bg-red-900/40 hover:text-red-200 group-hover:opacity-100"
                  aria-label="remove"
                >
                  <X size={12} />
                </button>
                <div className="relative aspect-square overflow-hidden">
                  {/* eslint-disable-next-line @next/next/no-img-element */}
                  <img
                    src={e.thumbnail}
                    alt={e.plantName}
                    className="h-full w-full object-cover"
                  />
                  <div className="absolute inset-0 bg-gradient-to-t from-forest-900/85 via-transparent to-transparent" />
                  <div className="absolute bottom-2 left-3 right-3 flex items-center justify-between">
                    <span className="rounded-full border border-forest-600/60 bg-forest-900/80 px-2 py-0.5 font-mono text-[10px] uppercase tracking-widest text-forest-200">
                      {e.strategy}
                    </span>
                    <span className="font-mono text-[10px] text-forest-300">
                      {e.members}/6
                    </span>
                  </div>
                </div>
                <div className="flex flex-col gap-1.5 p-4">
                  <p className="font-display text-lg font-semibold leading-tight text-white">
                    {prettyClassName(e.plantName)}
                  </p>
                  {e.scientific && (
                    <p className="font-display text-[11px] italic text-forest-500">
                      {e.scientific}
                    </p>
                  )}
                  <div className="flex items-baseline justify-between pt-1">
                    <span className="font-mono text-sm tabular-nums text-forest-200">
                      {(e.confidence * 100).toFixed(2)}
                      <span className="text-forest-600">%</span>
                    </span>
                    <span className="font-mono text-[10px] text-forest-600">
                      {formatDistanceToNow(e.timestamp, { addSuffix: true })}
                    </span>
                  </div>
                </div>
              </motion.div>
            ))}
          </AnimatePresence>
        </motion.div>
      )}

      <AnimatePresence>
        {confirmClear && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-50 flex items-center justify-center bg-forest-900/70 backdrop-blur-sm"
            onClick={() => setConfirmClear(false)}
          >
            <motion.div
              initial={{ scale: 0.92, opacity: 0 }}
              animate={{ scale: 1, opacity: 1 }}
              exit={{ scale: 0.92, opacity: 0 }}
              onClick={(e) => e.stopPropagation()}
              className="glass-card flex max-w-sm flex-col gap-4 p-6"
            >
              <h3 className="font-display text-xl font-semibold text-white">
                Clear all history?
              </h3>
              <p className="text-sm text-forest-300">
                This deletes the {entries.length} scan
                {entries.length === 1 ? '' : 's'} from your browser. It cannot be
                undone.
              </p>
              <div className="flex justify-end gap-3 pt-2">
                <button
                  onClick={() => setConfirmClear(false)}
                  className="ghost-btn !py-2 text-xs"
                >
                  Cancel
                </button>
                <button
                  onClick={() => {
                    clear();
                    setConfirmClear(false);
                  }}
                  className="rounded-lg border border-red-700/60 bg-red-900/40 px-4 py-2 text-xs font-medium text-red-100 transition hover:bg-red-800/50"
                >
                  Clear all
                </button>
              </div>
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>
    </section>
  );
}
