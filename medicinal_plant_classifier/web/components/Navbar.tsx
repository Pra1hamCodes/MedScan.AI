'use client';
import Link from 'next/link';
import { usePathname } from 'next/navigation';
import type { FormEvent } from 'react';
import { useEffect, useState } from 'react';
import { Menu, X, ScanLine, History } from 'lucide-react';
import { AnimatePresence, motion } from 'framer-motion';
import Logo from './Logo';

const LINKS = [
  { href: '/scan', label: 'Scan' },
  { href: '/approach', label: 'Approach' },
  { href: '/evaluation', label: 'Evaluation' },
  { href: '/dataset', label: 'Dataset' },
  { href: '/history', label: 'History' },
];

const SESSION_KEY = 'medscan-user';

interface SessionUser {
  name: string;
  email: string;
}

function initials(name: string) {
  return name
    .trim()
    .split(/\s+/)
    .slice(0, 2)
    .map((part) => part[0]?.toUpperCase())
    .join('') || 'MS';
}

export default function Navbar() {
  const pathname = usePathname();
  const [open, setOpen] = useState(false);
  const [loginOpen, setLoginOpen] = useState(false);
  const [user, setUser] = useState<SessionUser | null>(null);
  const [name, setName] = useState('Prathmesh Pandey');
  const [email, setEmail] = useState('');
  const [scrolled, setScrolled] = useState(false);

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 12);
    onScroll();
    window.addEventListener('scroll', onScroll, { passive: true });
    return () => window.removeEventListener('scroll', onScroll);
  }, []);

  useEffect(() => {
    const saved = window.localStorage.getItem(SESSION_KEY);
    if (!saved) return;
    try {
      const parsed = JSON.parse(saved) as SessionUser;
      if (parsed.name && parsed.email) {
        setUser(parsed);
        setName(parsed.name);
        setEmail(parsed.email);
      }
    } catch {
      window.localStorage.removeItem(SESSION_KEY);
    }
  }, []);

  // close mobile drawer on nav
  useEffect(() => {
    setOpen(false);
  }, [pathname]);

  function handleLogin(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const nextUser = {
      name: name.trim() || 'MedScan User',
      email: email.trim(),
    };
    if (!nextUser.email) return;
    window.localStorage.setItem(SESSION_KEY, JSON.stringify(nextUser));
    setUser(nextUser);
    setLoginOpen(false);
  }

  function handleLogout() {
    window.localStorage.removeItem(SESSION_KEY);
    setUser(null);
  }

  return (
    <header
      className={`fixed inset-x-0 top-0 z-50 transition-all ${
        scrolled
          ? 'backdrop-blur-xl bg-forest-900/65 border-b border-forest-800/60 shadow-[0_8px_24px_rgba(0,0,0,0.35)]'
          : 'bg-transparent'
      }`}
    >
      <nav className="mx-auto flex h-16 max-w-7xl items-center justify-between px-5 md:px-8">
        <Logo />

        <div className="hidden items-center gap-7 md:flex">
          {LINKS.map((l) => (
            <Link
              key={l.href}
              href={l.href}
              className={`nav-link ${pathname === l.href ? 'active text-white' : ''}`}
            >
              {l.label}
            </Link>
          ))}
        </div>

        <div className="hidden items-center gap-3 md:flex">
          {user ? (
            <button
              onClick={handleLogout}
              title={`${user.name} - sign out`}
              className="flex items-center gap-2 rounded-full border border-forest-600/60 bg-forest-800/60 pl-1 pr-3 py-1 text-xs text-forest-100 transition hover:border-forest-400/80 hover:bg-forest-700/70"
            >
              <span className="grid h-7 w-7 place-items-center rounded-full bg-gradient-to-br from-forest-400 to-forest-600 font-display text-[12px] font-bold text-forest-900">
                {initials(user.name)}
              </span>
              <span className="hidden max-w-[110px] truncate font-medium lg:inline">
                {user.name.split(' ')[0]}
              </span>
            </button>
          ) : (
            <>
              <button
                onClick={() => setLoginOpen(true)}
                className="ghost-btn !py-1.5 !px-3 text-xs"
              >
                Sign in
              </button>
              <Link
                href="/scan"
                className="primary-btn !py-2 !px-4 text-xs"
              >
                <ScanLine className="h-3.5 w-3.5" />
                Start scanning
              </Link>
            </>
          )}
        </div>

        <button
          onClick={() => setOpen((o) => !o)}
          className="grid h-10 w-10 place-items-center rounded-lg border border-forest-700/50 bg-forest-900/60 text-forest-100 md:hidden"
          aria-label={open ? 'Close menu' : 'Open menu'}
        >
          {open ? <X size={18} /> : <Menu size={18} />}
        </button>
      </nav>

      <AnimatePresence>
        {open && (
          <motion.div
            initial={{ height: 0, opacity: 0 }}
            animate={{ height: 'auto', opacity: 1 }}
            exit={{ height: 0, opacity: 0 }}
            transition={{ duration: 0.32, ease: [0.22, 1, 0.36, 1] }}
            className="overflow-hidden border-t border-forest-800/60 bg-forest-900/95 backdrop-blur-xl md:hidden"
          >
            <div className="flex flex-col gap-1 px-5 py-4">
              {LINKS.map((l) => (
                <Link
                  key={l.href}
                  href={l.href}
                  className={`flex items-center justify-between rounded-lg px-3 py-3 text-sm font-medium transition ${
                    pathname === l.href
                      ? 'bg-forest-700/40 text-white'
                      : 'text-forest-200 hover:bg-forest-800/50'
                  }`}
                >
                  {l.label}
                  {l.href === '/history' && <History size={14} />}
                </Link>
              ))}
              <Link href="/scan" className="primary-btn mt-2 justify-center">
                <ScanLine size={14} /> Start scanning
              </Link>
              {user ? (
                <button
                  onClick={handleLogout}
                  className="ghost-btn mt-2 justify-center"
                >
                  Sign out {user.name.split(' ')[0]}
                </button>
              ) : (
                <button
                  onClick={() => {
                    setOpen(false);
                    setLoginOpen(true);
                  }}
                  className="ghost-btn mt-2 justify-center"
                >
                  Sign in
                </button>
              )}
            </div>
          </motion.div>
        )}
      </AnimatePresence>

      <AnimatePresence>
        {loginOpen && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-[60] grid place-items-center bg-forest-900/70 px-5 backdrop-blur-sm"
            onMouseDown={() => setLoginOpen(false)}
          >
            <motion.form
              initial={{ opacity: 0, y: 18, scale: 0.98 }}
              animate={{ opacity: 1, y: 0, scale: 1 }}
              exit={{ opacity: 0, y: 12, scale: 0.98 }}
              transition={{ duration: 0.24 }}
              onSubmit={handleLogin}
              onMouseDown={(event) => event.stopPropagation()}
              className="w-full max-w-sm rounded-2xl border border-forest-700/70 bg-forest-900/95 p-6 shadow-card backdrop-blur-xl"
            >
              <div className="flex items-start justify-between gap-4">
                <div>
                  <p className="label">MedScan account</p>
                  <h2 className="mt-2 font-display text-2xl font-semibold text-white">
                    Login
                  </h2>
                </div>
                <button
                  type="button"
                  onClick={() => setLoginOpen(false)}
                  className="grid h-9 w-9 place-items-center rounded-lg border border-forest-800/80 text-forest-300 transition hover:border-forest-500 hover:text-white"
                  aria-label="Close login"
                >
                  <X size={16} />
                </button>
              </div>

              <label className="mt-6 block text-xs font-medium uppercase tracking-widest text-forest-400">
                Name
                <input
                  value={name}
                  onChange={(event) => setName(event.target.value)}
                  className="mt-2 w-full rounded-xl border border-forest-700/70 bg-forest-900/70 px-3 py-2.5 font-body text-sm normal-case tracking-normal text-white outline-none transition placeholder:text-forest-600 focus:border-forest-400"
                  placeholder="Your name"
                />
              </label>

              <label className="mt-4 block text-xs font-medium uppercase tracking-widest text-forest-400">
                Email
                <input
                  type="email"
                  required
                  value={email}
                  onChange={(event) => setEmail(event.target.value)}
                  className="mt-2 w-full rounded-xl border border-forest-700/70 bg-forest-900/70 px-3 py-2.5 font-body text-sm normal-case tracking-normal text-white outline-none transition placeholder:text-forest-600 focus:border-forest-400"
                  placeholder="name@example.com"
                />
              </label>

              <button type="submit" className="primary-btn mt-6 w-full justify-center">
                Login
              </button>
            </motion.form>
          </motion.div>
        )}
      </AnimatePresence>
    </header>
  );
}
