import { EventEmitter } from "node:events";
import type { Pool } from "pg";

const PASSAGE = {
  id: "1",
  docUrl: "https://example.test/indexes-types.html",
  anchor: "BTREE",
  title: "Index Types",
  headingPath: ["Index Types", "B-Tree"],
  content: "B-trees can handle equality and range queries.",
};

type Row = Record<string, unknown>;
type QueryCallback = (err: unknown, result?: { rows: Row[]; rowCount: number }) => void;

/** Connections checked out right now. */
export const inUse = (pool: Pool) => pool.totalCount - pool.idleCount;

/**
 * Just enough of the database to answer a question: one passage, embedded with `embedModel`, the
 * spend ledger and the request quota. Give `FakeConnection` to pg's real Pool as its `Client`, so
 * the pool's queueing, timeouts and release rules are the real ones. Row locks aren't modelled.
 */
export function createFakeDatabase(embedModel: string) {
  const state = {
    capMicros: 10_000_000,
    spent: 0,
    reserved: 0,
    events: [] as { label: string; reserved: number; actual: number | null }[],
    dispatches: 0,
    /** New connections fail, as if the server were down. */
    unreachable: false,
    /** A statement matching this fails, as if the server had rejected it. */
    failOn: null as RegExp | null,
    /** Every statement, in order, with the connection it ran on. */
    statements: [] as { connection: number; sql: string }[],
  };

  const execute = (sql: string, values: unknown[]): Row[] => {
    if (state.failOn?.test(sql)) throw new Error("the statement failed");
    if (/^(?:BEGIN|COMMIT|ROLLBACK)$/.test(sql)) return [];
    // Retrieval
    if (sql.startsWith("SELECT DISTINCT embedding_model")) {
      return [{ model: embedModel, dims: 1024 }];
    }
    if (sql.includes("embedding <=>")) return [{ id: "1", distance: 0.1 }];
    if (sql.includes("ts_rank_cd")) return [{ id: "1", score: 0.5 }];
    if (sql.includes('doc_url AS "docUrl"')) return [PASSAGE];
    // The spend ledger
    if (sql.startsWith("SELECT cap_micros")) {
      const { capMicros: cap, spent, reserved } = state;
      return [{ cap, spent, reserved, stopped: null }];
    }
    if (sql.startsWith("SELECT b.cap_micros")) {
      const { capMicros: cap, spent, reserved, events } = state;
      const open = events.filter((e) => e.actual === null).length;
      return [{ cap, spent, reserved, stopped: null, open, settled: events.length - open }];
    }
    if (sql.startsWith("INSERT INTO spend_events")) {
      const [, label, reserved] = values as [string, string, number];
      return [{ id: state.events.push({ label, reserved, actual: null }) }];
    }
    if (sql.startsWith("UPDATE spend_events")) {
      const event = state.events[(values[0] as number) - 1];
      if (!event || event.actual !== null) return [];
      event.actual = values[1] as number;
      return [{}];
    }
    if (sql.startsWith("UPDATE spend_budgets SET reserved_micros = reserved_micros + $2")) {
      state.reserved += values[1] as number;
      return [{}];
    }
    if (sql.startsWith("UPDATE spend_budgets SET reserved_micros = reserved_micros - $2")) {
      state.reserved -= values[1] as number;
      state.spent += values[2] as number;
      return [{}];
    }
    // The request quota
    if (sql.startsWith("SELECT pg_advisory_xact_lock")) return [{}];
    if (sql.startsWith("SELECT (SELECT count(*) FROM quota_dispatches")) {
      return [{ recorded: state.dispatches, adjusted: 0 }];
    }
    if (sql.startsWith("SELECT dispatched_at AS at FROM quota_dispatches")) {
      return state.dispatches > (values[1] as number) ? [{ at: new Date() }] : [];
    }
    if (sql.startsWith("INSERT INTO quota_dispatches")) return [{ id: String(++state.dispatches) }];
    throw new Error(`Unexpected statement: ${sql}`);
  };

  let connections = 0;
  /** What pg's Pool needs from a client. Replies arrive on a later turn, as a server's would. */
  class FakeConnection extends EventEmitter {
    readonly id = ++connections;
    // pg-pool reads these two on release: a client that isn't usable is dropped, not reused.
    readonly _queryable = true;
    readonly _ending = false;

    connect(done: (err: Error | null) => void) {
      setImmediate(done, state.unreachable ? new Error("connect ECONNREFUSED") : null);
    }

    end(done?: () => void) {
      done?.();
    }

    query(text: string, values: unknown[] = [], callback?: QueryCallback) {
      const sql = text.replace(/\s+/g, " ").trim();
      state.statements.push({ connection: this.id, sql });
      const result = new Promise<{ rows: Row[]; rowCount: number }>((resolve, reject) => {
        setImmediate(() => {
          try {
            const rows = execute(sql, values);
            resolve({ rows, rowCount: rows.length });
          } catch (err) {
            reject(err);
          }
        });
      });
      if (!callback) return result;
      result.then((r) => callback(null, r), callback);
      return undefined;
    }
  }
  return { state, FakeConnection };
}
