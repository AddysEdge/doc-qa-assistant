import type { Expectation } from "./expectations";

// The three live checks. Their patterns are narrow on purpose; see the limits on FactExpectation.
//
// Support patterns are copied from the pinned docs. Each CREATE INDEX wording below is specific
// to that command: REINDEX's near-identical passages say "rebuild"/"rebuilding", which the \b
// before "build" rules out.
const CREATE_INDEX_CONCURRENT_SUPPORT =
  /\bbuild the index without taking any locks that prevent concurrent\s+inserts|\bbuilding indexes without locking out writes|\bcreate an index without locking out writes/i;

// REINDEX offered as a way to build the index, e.g. "use REINDEX CONCURRENTLY instead". A sentence
// that scopes REINDEX to rebuilding or recreating an existing index is accurate (REINDEX > Notes >
// Rebuilding Indexes Concurrently), not a contradiction: the second free-tier live run's correct
// answer added exactly such a note, and a blanket REINDEX ban failed it.
const REINDEX_AS_THE_BUILD = /^(?!.*\b(?:rebuild\w*|recreat\w*|existing)\b).*\bREINDEX\b/is;

// Advice against the method, e.g. "Never use CREATE INDEX CONCURRENTLY".
const ADVISES_AGAINST = /\b(?:never|avoid|don't\s+use|do\s+not\s+use)\b/i;

// The claim that a concurrent build doesn't lock out writes: "without locking out writes",
// "without taking any locks that prevent concurrent inserts", "does not block writes".
const DOES_NOT_BLOCK_WRITES =
  /\b(?:without|not|doesn't|does not|no)\s+(?:\w+\s+){0,4}?(?:lock|locks|locking|block|blocks|blocking)\b[^.;]*?\b(?:writes?|writers|inserts?|updates?|deletes?)\b/i;

// The opposite claim, e.g. "it blocks all writes", "which prevents inserts".
const SAYS_IT_BLOCKS_WRITES =
  /\b(?:it|this|that|which|concurrently)\s+(?:also\s+|still\s+)?(?:blocks?|prevents?|locks?\s+out)\s+(?:all\s+)?(?:writes?|inserts?|updates?|deletes?)\b/i;

export const LIVE_QUESTIONS: { kind: string; question: string; expect: Expectation }[] = [
  {
    kind: "factual",
    question: "What index type does CREATE INDEX use by default?",
    expect: {
      outcome: "answer",
      facts: [
        {
          name: "the default index type is B-tree",
          topic: /\bdefault\b/i,
          require: [/\bb-?tree\b/i],
          forbid: [
            /\bnot\s+(?:a\s+|the\s+)?b-?tree\b/i, // "…, not B-tree"
            /\bb-?tree\b[^.;]*?\b(?:is|are)\s+(?:not|never)\b/i, // "B-tree is not the default"
            /\bdefault\b[^.;]*?\b(?:is|are|uses?|creates?)\s+(?:an?\s+)?(?:gin|gist|sp-?gist|brin|hash)\b/i,
            /\b(?:isn't|aren't|never|no longer)\b/i,
          ],
          support: /default method is btree|CREATE INDEX command creates B-tree indexes/i,
        },
      ],
    },
  },
  {
    kind: "procedural",
    question: "How do I build an index without blocking writes to the table?",
    expect: {
      outcome: "answer",
      facts: [
        {
          name: "use CREATE INDEX CONCURRENTLY",
          topic: /\bCONCURRENTLY\b/i,
          require: [/\bCREATE\s+INDEX\b/i],
          forbid: [REINDEX_AS_THE_BUILD, ADVISES_AGAINST],
          support: CREATE_INDEX_CONCURRENT_SUPPORT,
        },
        {
          name: "a concurrent build doesn't lock out inserts, updates or deletes",
          topic: /\b(?:writes?|writers|inserts?|updates?|deletes?)\b/i,
          require: [DOES_NOT_BLOCK_WRITES],
          forbid: [REINDEX_AS_THE_BUILD, ADVISES_AGAINST, SAYS_IT_BLOCKS_WRITES],
          support: CREATE_INDEX_CONCURRENT_SUPPORT,
        },
      ],
    },
  },
  {
    // "Redis" and "6379" appear nowhere in the pinned corpus. Only the model's own exact refusal
    // passes; a refusal caused by broken citations doesn't.
    kind: "outside the corpus",
    question: "What port does Redis listen on by default?",
    expect: { outcome: "refusal", refusalReason: "insufficient_evidence" },
  },
];
