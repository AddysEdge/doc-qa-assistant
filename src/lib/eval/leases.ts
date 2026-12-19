import type { Pool, PoolClient } from "pg";

// Work ownership for eval runs, so concurrent workers never generate or judge the same item at
// once. Each unit of work is a Postgres session advisory lock (the two-key form, so it can't
// collide with the quota's single-key locks), held on a connection dedicated to one worker. If
// the worker dies, its connection closes and Postgres releases every lock it held, so another
// worker can take the work over.

export const LEASE_CLASS = 50414;

export const answerKey = (runId: string, itemId: string) => `answer:${runId}:${itemId}`;
export const judgeKey = (runId: string, itemId: string, judgeId: string) =>
  `judge:${runId}:${itemId}:${judgeId}`;

export class WorkLeases {
  private constructor(private readonly client: PoolClient) {}

  static async open(pool: Pool): Promise<WorkLeases> {
    return new WorkLeases(await pool.connect());
  }

  /** True if this worker now owns the work; false if another live worker does. */
  async claim(key: string): Promise<boolean> {
    const { rows } = await this.client.query<{ ok: boolean }>(
      "SELECT pg_try_advisory_lock($1, hashtext($2)) AS ok",
      [LEASE_CLASS, key],
    );
    return rows[0]!.ok;
  }

  async release(key: string): Promise<void> {
    await this.client.query("SELECT pg_advisory_unlock($1, hashtext($2))", [LEASE_CLASS, key]);
  }

  /** Releases every lease and returns the connection to the pool. */
  async close(): Promise<void> {
    try {
      await this.client.query("SELECT pg_advisory_unlock_all()");
    } finally {
      this.client.release();
    }
  }

  /** Drops the connection without unlocking, as a crash would. Postgres frees the leases. */
  async abandon(): Promise<void> {
    this.client.release(true);
  }
}
