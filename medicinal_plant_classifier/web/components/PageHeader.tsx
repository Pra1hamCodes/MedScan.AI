export default function PageHeader({
  eyebrow,
  title,
  description,
  side,
}: {
  eyebrow: string;
  title: React.ReactNode;
  description?: React.ReactNode;
  side?: React.ReactNode;
}) {
  return (
    <header className="flex flex-col gap-6 md:flex-row md:items-end md:justify-between">
      <div className="flex max-w-3xl flex-col gap-3">
        <span className="label">{eyebrow}</span>
        <h1 className="font-display text-4xl font-semibold leading-tight tracking-tight text-white md:text-6xl">
          {title}
        </h1>
        {description && (
          <p className="text-base leading-relaxed text-forest-300 md:text-lg">
            {description}
          </p>
        )}
      </div>
      {side}
    </header>
  );
}
