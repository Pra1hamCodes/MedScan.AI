'use client';
import { useCallback, useEffect, useState } from 'react';

export interface HistoryEntry {
  id: string;
  plantName: string;
  scientific?: string;
  confidence: number;
  strategy: string;
  thumbnail: string; // data URI
  timestamp: number;
  members: number;
}

const KEY = 'medscan-history';
const MAX = 60;

function load(): HistoryEntry[] {
  if (typeof window === 'undefined') return [];
  try {
    const raw = window.localStorage.getItem(KEY);
    if (!raw) return [];
    const arr = JSON.parse(raw);
    return Array.isArray(arr) ? arr : [];
  } catch {
    return [];
  }
}

function save(entries: HistoryEntry[]) {
  if (typeof window === 'undefined') return;
  try {
    window.localStorage.setItem(KEY, JSON.stringify(entries.slice(0, MAX)));
  } catch {
    /* quota exceeded — drop oldest until it fits */
    let trimmed = entries.slice(0, MAX);
    while (trimmed.length > 0) {
      try {
        window.localStorage.setItem(KEY, JSON.stringify(trimmed));
        return;
      } catch {
        trimmed = trimmed.slice(0, Math.floor(trimmed.length * 0.7));
      }
    }
  }
}

export function useLocalHistory() {
  const [entries, setEntries] = useState<HistoryEntry[]>([]);
  const [hydrated, setHydrated] = useState(false);

  useEffect(() => {
    setEntries(load());
    setHydrated(true);
  }, []);

  const add = useCallback((entry: Omit<HistoryEntry, 'id' | 'timestamp'>) => {
    const next: HistoryEntry = {
      ...entry,
      id: `${Date.now()}-${Math.random().toString(36).slice(2, 8)}`,
      timestamp: Date.now(),
    };
    setEntries((prev) => {
      const merged = [next, ...prev].slice(0, MAX);
      save(merged);
      return merged;
    });
  }, []);

  const remove = useCallback((id: string) => {
    setEntries((prev) => {
      const next = prev.filter((e) => e.id !== id);
      save(next);
      return next;
    });
  }, []);

  const clear = useCallback(() => {
    setEntries([]);
    save([]);
  }, []);

  return { entries, hydrated, add, remove, clear };
}
