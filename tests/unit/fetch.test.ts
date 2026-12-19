import { describe, expect, it } from "vitest";
import { contentHash, diffManifest, tocPages } from "../../src/lib/ingest/fetch";
import { fixturePage } from "../helpers/fixtures";

const page = (banner: string, body: string) =>
  `<html><body><div class="pg-shout-box">${banner}</div><div id="docContent">${body}</div></body></html>`;

describe("contentHash", () => {
  it("ignores changes outside #docContent, like the news banner", () => {
    expect(contentHash(page("18.6 released!", "<p>Docs</p>"))).toBe(
      contentHash(page("18.7 released!", "<p>Docs</p>")),
    );
  });

  it("changes when the documentation changes", () => {
    expect(contentHash(page("x", "<p>Docs</p>"))).not.toBe(
      contentHash(page("x", "<p>Docs, fixed</p>")),
    );
  });

  it("rejects a page without #docContent", () => {
    expect(() => contentHash("<html><body><p>Not a docs page</p></body></html>")).toThrow(
      /#docContent/,
    );
  });
});

describe("tocPages", () => {
  it("lists each linked page once, in order, without anchors", () => {
    const pages = tocPages(fixturePage("indexes.html").html);
    expect(pages[0]).toBe("indexes-intro.html");
    expect(pages[1]).toBe("indexes-types.html"); // also linked as indexes-types.html#INDEXES-TYPES-BTREE
    expect(new Set(pages).size).toBe(pages.length);
    expect(pages.every((p) => /^[a-z0-9_-]+\.html$/.test(p))).toBe(true);
  });
});

describe("diffManifest", () => {
  it("reports changed, added and removed pages", () => {
    const pinned = [
      { page: "a.html", sha256: "1" },
      { page: "b.html", sha256: "2" },
    ];
    const current = [
      { page: "a.html", sha256: "1" },
      { page: "b.html", sha256: "changed" },
      { page: "c.html", sha256: "3" },
    ];
    expect(diffManifest(pinned, current)).toEqual({
      changed: ["b.html"],
      added: ["c.html"],
      removed: [],
    });
    expect(diffManifest(current, pinned).removed).toEqual(["c.html"]);
  });
});
