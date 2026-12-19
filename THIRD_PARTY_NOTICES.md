# Third-party notices

The MIT License in [`LICENSE`](LICENSE) covers this project's own code. The material below keeps
its own license.

## PostgreSQL documentation

These files contain or derive from the PostgreSQL 18 documentation and are distributed under the
PostgreSQL License:

- `tests/fixtures/pgdocs-18/*.html`: excerpts of three documentation pages, with the full notice
  in [`tests/fixtures/pgdocs-18/NOTICE`](tests/fixtures/pgdocs-18/NOTICE).
- `src/lib/citations/pg18-keywords.ts`: the key word list generated from the
  [SQL key words appendix](https://www.postgresql.org/docs/18/sql-keywords-appendix.html).

`corpus/manifest.json` lists documentation URLs and checksums only. `npm run corpus:fetch`
downloads the pages into the ignored `data/` folder; they are not part of this repository.

> PostgreSQL Database Management System (also known as Postgres, formerly known as Postgres95)
>
> Portions Copyright © 1996-2026, PostgreSQL Global Development Group
>
> Portions Copyright © 1994, The Regents of the University of California
>
> Permission to use, copy, modify, and distribute this software and its documentation for any
> purpose, without fee, and without a written agreement is hereby granted, provided that the above
> copyright notice and this paragraph and the following two paragraphs appear in all copies.
>
> IN NO EVENT SHALL THE UNIVERSITY OF CALIFORNIA BE LIABLE TO ANY PARTY FOR DIRECT, INDIRECT,
> SPECIAL, INCIDENTAL, OR CONSEQUENTIAL DAMAGES, INCLUDING LOST PROFITS, ARISING OUT OF THE USE OF
> THIS SOFTWARE AND ITS DOCUMENTATION, EVEN IF THE UNIVERSITY OF CALIFORNIA HAS BEEN ADVISED OF THE
> POSSIBILITY OF SUCH DAMAGE.
>
> THE UNIVERSITY OF CALIFORNIA SPECIFICALLY DISCLAIMS ANY WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
> THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE. THE SOFTWARE
> PROVIDED HEREUNDER IS ON AN "AS-IS" BASIS, AND THE UNIVERSITY OF CALIFORNIA HAS NO OBLIGATIONS TO
> PROVIDE MAINTENANCE, SUPPORT, UPDATES, ENHANCEMENTS, OR MODIFICATIONS.

## npm packages

No package is vendored in this repository. `npm ci` installs the versions pinned in
`package-lock.json`, each under the license recorded there. Most are MIT, ISC, BSD or Apache-2.0.
The exceptions:

- `@img/sharp-*` and `@img/sharp-libvips-*` are optional Next.js image dependencies whose
  prebuilt libvips binaries are LGPL-3.0-or-later.
- `caniuse-lite` is CC-BY-4.0.
- Development-only tools include MPL-2.0, BlueOak-1.0.0 and Python-2.0 packages.

## Container images

The `Dockerfile` builds images that bundle Node.js, Debian packages, the production npm
packages above (including the LGPL libvips binaries) and, for `tools`, this repository. The Image
workflow only builds them, and no image is published. Distributing an image would require the
notices and source-availability terms of everything it contains.
