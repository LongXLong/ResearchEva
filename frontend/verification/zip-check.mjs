// Node side validation zip.js：Read/write round trip and top-level wrapper  identified 、code_root candidates and damaged-archive errors.
import { readFile, writeFile } from "node:fs/promises";
import { openZip, readZipEntry, expandArchive, buildZip, detectRoots, commonWrapper, findSpaceRoot, unsafePathReason, canInflate } from "../plan5/zip.js";

const here = new URL(".", import.meta.url);
const file = async (path) => {
  const bytes = await readFile(new URL(path, here));
  return new File([bytes], path.split("/").pop());
};
const results = [];
const check = (name, ok, detail = "") => { results.push({ name, ok, detail }); console.log(`${ok ? "PASS" : "FAIL"} ${name}${detail ? ` — ${detail}` : ""}`); };

check("Browser decompression is available", canInflate());

const repo = await file("fixtures/repo-main.zip");
const expanded = await expandArchive(repo, { prefix: "code" });
check("Extract source archive ZIP Preserve relative directories", expanded.files.some((f) => f.path === "code/demo-repo-main/src/demo/main.py"), expanded.files.map((f) => f.path).join(", "));
const wrapper = commonWrapper(expanded.files.map((f) => f.relative));
check("Recognize repository name-branch-name top-level directory", wrapper === "demo-repo-main", wrapper);
const roots = detectRoots(expanded.files.map((f) => f.path), `code/${wrapper}`);
check("code_root Determine candidates from project markers", roots.some((r) => r.path === "code/demo-repo-main" && r.markers.includes("pyproject.toml")), JSON.stringify(roots));

const flat = await expandArchive(await file("fixtures/flat.zip"), { prefix: "code" });
check("Without wrapper when code_root falls back to the prefix directory", commonWrapper(flat.files.map((f) => f.relative)) === "" && detectRoots(flat.files.map((f) => f.path), "code").some((r) => r.path === "code"));

let corruptMessage = "";
try { await expandArchive(await file("fixtures/corrupt.zip"), { prefix: "code" }); } catch (error) { corruptMessage = error.message; }
check("Damaged archive reports its cause", /corrupt|central directory/i.test(corruptMessage), corruptMessage);

const built = await buildZip([
  { path: "paper/paper.pdf", file: await file("fixtures/paper.pdf"), size: (await file("fixtures/paper.pdf")).size },
  { path: "proposal/proposal.md", file: await file("fixtures/proposal.md"), size: (await file("fixtures/proposal.md")).size },
  ...expanded.files,
]);
check("Deduplicated archive entry count is correct", built.count === 2 + expanded.files.length, `${built.count}  items / ${built.blob.size} B`);
await writeFile(new URL("fixtures/built.zip", here), new Uint8Array(await built.blob.arrayBuffer()));

const roundTrip = await openZip(await file("fixtures/built.zip"));
const main = roundTrip.entries.find((e) => e.path === "code/demo-repo-main/src/demo/main.py");
const content = new TextDecoder().decode(await readZipEntry(roundTrip, main));
check("Round-trip contents and CRC match", content === "def add(a,b):\n    return a+b\n", JSON.stringify(content));
const pdfEntries = roundTrip.entries.filter((e) => e.path.toLowerCase().endsWith(".pdf"));
check("Shared paper appears only once in the archive", pdfEntries.length === 1, pdfEntries.map((e) => e.path).join(","));

const spacePaths = ["space/problem_taxonomy.json", "space/solution_taxonomy.json", "space/contribution_edges.json"];
check("Detect the frozen landscape directory", findSpaceRoot(spacePaths)[0] === "space", JSON.stringify(findSpaceRoot(spacePaths)));

check("Reject paths outside the root", Boolean(unsafePathReason("../evil.py")) && Boolean(unsafePathReason("C:/evil.py")) && Boolean(unsafePathReason("repo/NUL.py")) && Boolean(unsafePathReason("repo/name ")));
check("Accept valid relative paths", !unsafePathReason("code/demo-repo-main/src/main.py") && !unsafePathReason("Paper Paper.pdf"));

const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} passed`);
await writeFile(new URL("zip-check.json", here), JSON.stringify({ results, passed: results.length - failed.length, total: results.length }, null, 2));
process.exit(failed.length ? 1 : 0);