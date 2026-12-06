// Check directory scanning, filtering, size limits, and archive round trips.
// Fixtures cover Unicode paths, nested directories, and duplicate basenames.
// Pass --no-upload for offline checks; otherwise an API on port 8010 is required.
import { mkdtemp, mkdir, writeFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { readCodeFolder, folderSkipReason, buildZip, openZip, detectRoots, commonWrapper, LIMITS } from "../plan5/zip.js";

const results = [];
const check = (name, ok, detail = "") => { results.push({ name, ok, detail }); console.log(`${ok ? "PASS" : "FAIL"} ${name}${detail ? ` — ${detail}` : ""}`); };
const runUpload = !process.argv.includes("--no-upload");

// —— Construct a code folder containing Unicode paths, nesting, duplicate basenames, dependency/and cache directories ——
const root = await mkdtemp(join(tmpdir(), "folder-check-"));
const dir = (p) => mkdir(join(root, p), { recursive: true });
const put = async (p, text = "") => { await dir(p.split("/").slice(0, -1).join("/")); await writeFile(join(root, p), text); };
await put("\u6211\u7684\u9879\u76ee/pyproject.toml", "[project]\nname='demo'\n");
await put("\u6211\u7684\u9879\u76ee/requirements.txt", "numpy\n");
await put("\u6211\u7684\u9879\u76ee/config.json", "{}");
await put("\u6211\u7684\u9879\u76ee/src/demo/main.py", "def add(a,b):\n    return a+b\n");
await put("\u6211\u7684\u9879\u76ee/src/demo/Explanation.py", "# Unicode filename comment\n");
await put("\u6211\u7684\u9879\u76ee/src/utils/helper.py", "def help(): pass\n");
await put("\u6211\u7684\u9879\u76ee/docs/Explanation.md", "# \u6587\u6863\n");
await put("\u6211\u7684\u9879\u76ee/assets/style.css", "body{}");
await put("\u6211\u7684\u9879\u76ee/nested/same-name/data.txt", "A");
await put("\u6211\u7684\u9879\u76ee/nested2/same-name/data.txt", "B");
await put("\u6211\u7684\u9879\u76ee/node_modules/lib/index.js", "module.exports=1");
await put("\u6211\u7684\u9879\u76ee/node_modules/deep/sub/x.js", "1");
await put("\u6211\u7684\u9879\u76ee/.venv/pyvenv.cfg", "x");
await put("\u6211\u7684\u9879\u76ee/.venv/lib/site.py", "x");
await put("\u6211\u7684\u9879\u76ee/venv/lib/keep.py", "x");
await put("\u6211\u7684\u9879\u76ee/__pycache__/main.cpython-312.pyc", "x");
await put("\u6211\u7684\u9879\u76ee/.git/HEAD", "ref: x");
await put("\u6211\u7684\u9879\u76ee/.DS_Store", "x");
await put("\u6211\u7684\u9879\u76ee/node_modules_backup/keep.py", "# Similar name but not a dependency directory\n");

// Browser walk equivalent：relative begins with the selected folder name（webkitRelativePath semantics）。
const walk = async (rel) => {
  const { readdir } = await import("node:fs/promises");
  const entries = await readdir(join(root, rel), { withFileTypes: true });
  const out = [];
  for (const entry of entries) {
    const child = rel ? `${rel}/${entry.name}` : entry.name;
    if (entry.isDirectory()) out.push(...(await walk(child)));
    else {
      const buffer = await readFileBuffer(join(root, child));
      out.push({ file: new File([buffer], entry.name), relative: `\u6211\u7684\u9879\u76ee/${child.replace(/^\u6211\u7684\u9879\u76ee\//, "")}` });
    }
  }
  return out;
};
const { readFile: readFileBuffer } = await import("node:fs/promises");
const items = await walk("\u6211\u7684\u9879\u76ee");
check("fixtures Traverse all files, including ignored）", items.length === 19, `${items.length}  items`);

// —— Filter rules match complete path components ——
check("node_modules ignored，node_modules_backup Retained", folderSkipReason("x/node_modules/a.js") !== "" && folderSkipReason("x/node_modules_backup/a.js") === "");
const result = await readCodeFolder(items, { prefix: "code" });
check("Directory name comes from the selected folder", result.dirName === "\u6211\u7684\u9879\u76ee", result.dirName);
const dirs = new Map(result.ignoredDirs);
check("Dependencies and caches are filtered with correct counts", result.ignored === 8 && dirs.get("node_modules") === 2 && dirs.get(".venv") === 2 && dirs.get("venv") === 1 && dirs.get("__pycache__") === 1 && dirs.get(".git") === 1 && dirs.get("System file .DS_Store") === 1, `ignored=${result.ignored} ${JSON.stringify(result.ignoredDirs)}`);
const paths = result.files.map((f) => f.path);
check("Unicode directory and file names are preserved", paths.includes("code/\u6211\u7684\u9879\u76ee/src/demo/Explanation.py") && paths.includes("code/\u6211\u7684\u9879\u76ee/docs/Explanation.md"));
check("Duplicate basenames in different directories are retained", paths.filter((p) => p.endsWith("/same-name/data.txt")).length === 2);
check("Similarly named source directories are retained", paths.includes("code/\u6211\u7684\u9879\u76ee/node_modules_backup/keep.py"));
check("Source, configuration, and resources are retained", ["code/\u6211\u7684\u9879\u76ee/src/utils/helper.py", "code/\u6211\u7684\u9879\u76ee/config.json", "code/\u6211\u7684\u9879\u76ee/assets/style.css", "code/\u6211\u7684\u9879\u76ee/pyproject.toml"].every((p) => paths.includes(p)));
check("Source file count", result.sourceCount === 4, `${result.sourceCount}`);
check("Code root resolves to the selected folder", commonWrapper(result.files.map((f) => f.relative)) === "\u6211\u7684\u9879\u76ee" && detectRoots(paths, "code/\u6211\u7684\u9879\u76ee").some((r) => r.path === "code/\u6211\u7684\u9879\u76ee" && r.markers.includes("pyproject.toml")));

// —— Check limits before reading contents using synthetic entries ——
const fakeItem = (size) => ({ file: { size, arrayBuffer: async () => new ArrayBuffer(0) }, relative: "x/a.py" });
let msg = "";
try { await readCodeFolder([]); } catch (error) { msg = error.message; }
check("Empty selection gives a specific error", /No files were read/.test(msg), msg);
msg = "";
try { await readCodeFolder(Array.from({ length: LIMITS.entries + 1 }, () => fakeItem(0))); } catch (error) { msg = error.message; }
check("Excess entry count is rejected before reading", /entry limit/.test(msg), msg);
msg = "";
try { await readCodeFolder([fakeItem(LIMITS.expanded + 1)]); } catch (error) { msg = error.message; }
check("Excess total size is rejected before reading", /exceeds.*1 GiB/.test(msg), msg);
msg = "";
try { await readCodeFolder([{ file: new File([new Uint8Array(2)], "a.py"), relative: "../escape/a.py" }]); } catch (error) { msg = error.message; }
check("Reject invalid paths with the filename in the error", /parent-directory|relative/.test(msg), msg);
msg = "";
try { await readCodeFolder([{ file: new File([new Uint8Array(4)], "readme.txt"), relative: "x/readme.txt" }]); } catch (error) { msg = error.message; }
check("Report when no supported source files exist", /No supported source files/.test(msg), msg);
msg = "";
try { await readCodeFolder([{ file: new File([new Uint8Array(4)], "x"), relative: "x/node_modules/only.js" }]); } catch (error) { msg = error.message; }
check("Report when filtering leaves no contents", /All files.*excluded/.test(msg), msg);

// —— Archive round trip preserves structure ——
const built = await buildZip(result.files);
const roundTrip = await openZip(new File([new Uint8Array(await built.blob.arrayBuffer())], "built.zip"));
const rtPaths = roundTrip.entries.map((e) => e.path);
check("Packaged Unicode/nested/and duplicate-basename structure remains intact", ["code/\u6211\u7684\u9879\u76ee/src/demo/Explanation.py", "code/\u6211\u7684\u9879\u76ee/nested/same-name/data.txt", "code/\u6211\u7684\u9879\u76ee/nested2/same-name/data.txt", "code/\u6211\u7684\u9879\u76ee/node_modules_backup/keep.py"].every((p) => rtPaths.includes(p)) && !rtPaths.some((p) => p.includes("node_modules/") || p.includes(".venv/")), `${rtPaths.length}  items`);

// —— Use actual upload + and server scanning to verify code-root detection ——
if (runUpload) {
  const form = new FormData();
  form.append("archive", new File([new Uint8Array(await built.blob.arrayBuffer())], "folder-check.zip", { type: "application/zip" }));
  const upload = await fetch("http://127.0.0.1:8010/api/packages/upload", { method: "POST", body: form });
  const uploaded = await upload.json().catch(() => ({}));
  check("Server accepts the upload", upload.ok && uploaded.package_path, upload.ok ? uploaded.package_path : JSON.stringify(uploaded));
  if (uploaded.package_path) {
    const inspect = await fetch("http://127.0.0.1:8010/api/packages/inspect", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ package_path: uploaded.package_path }) });
    const scan = await inspect.json();
    const candidates = (scan.input_candidates?.code_root_candidates || scan.code_root_candidates || []).map((c) => c.path || c);
    check("Server identifies the Unicode code root", candidates.includes("code/\u6211\u7684\u9879\u76ee"), JSON.stringify(candidates));
  }
} else {
  console.log("SKIP Server upload verification（--no-upload）");
}

await rm(root, { recursive: true, force: true });
const failed = results.filter((r) => !r.ok);
console.log(`\n${results.length - failed.length}/${results.length} passed`);
process.exit(failed.length ? 1 : 0);
