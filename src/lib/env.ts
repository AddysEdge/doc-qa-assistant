/** Loads `.env` into process.env if the file exists. CI has no .env and sets real env vars. */
export function loadDotEnv(): void {
  try {
    process.loadEnvFile();
  } catch (err) {
    if ((err as NodeJS.ErrnoException).code !== "ENOENT") throw err;
  }
}

/** Returns an env var's value, or throws an error that says how to fix it. */
export function requireEnv(name: string): string {
  const value = process.env[name];
  if (!value) throw new Error(`${name} is not set. Copy .env.example to .env, or set it in CI.`);
  return value;
}
