// Read and write in the browser ZIP：The integration layer extracts only the first archive level. Expand source and landscape archives locally before repackaging.
export const CODE_SUFFIXES = new Set([".py", ".js", ".ts", ".tsx", ".jsx", ".java", ".cpp", ".c", ".h", ".cs", ".rs", ".go", ".rb", ".sh", ".m", ".r", ".jl", ".ipynb"]);
export const PROJECT_MARKERS = new Set(["pyproject.toml", "package.json", "setup.py", "setup.cfg", "Cargo.toml", "go.mod", "pom.xml", "build.gradle", "build.gradle.kts", "Gemfile", "composer.json", "CMakeLists.txt"]);
export const SPACE_FILES = ["problem_taxonomy.json", "solution_taxonomy.json", "contribution_edges.json"];
export const LIMITS = { entries: 20000, expanded: 1024 ** 3, compressed: 256 * 1024 ** 2 };

const WINDOWS_DEVICES = new Set(["CON", "PRN", "AUX", "NUL", "COM1", "COM2", "COM3", "COM4", "COM5", "COM6", "COM7", "COM8", "COM9", "LPT1", "LPT2", "LPT3", "LPT4", "LPT5", "LPT6", "LPT7", "LPT8", "LPT9"]);
const CRC_TABLE = (() => {
  const table = new Uint32Array(256);
  for (let index = 0; index < 256; index += 1) {
    let value = index;
    for (let bit = 0; bit < 8; bit += 1) value = value & 1 ? 0xedb88320 ^ (value >>> 1) : value >>> 1;
    table[index] = value >>> 0;
  }
  return table;
})();

export function crc32(bytes) {
  let value = 0xffffffff;
  for (let index = 0; index < bytes.length; index += 1) value = CRC_TABLE[(value ^ bytes[index]) & 0xff] ^ (value >>> 8);
  return (value ^ 0xffffffff) >>> 0;
}

export function formatBytes(size) {
  const value = Number(size) || 0;
  if (value < 1024) return `${value} B`;
  if (value < 1024 ** 2) return `${(value / 1024).toFixed(1)} KB`;
  if (value < 1024 ** 3) return `${(value / 1024 ** 2).toFixed(1)} MB`;
  return `${(value / 1024 ** 3).toFixed(2)} GB`;
}

export function suffixOf(path) {
  const name = String(path).split("/").pop() || "";
  const dot = name.lastIndexOf(".");
  return dot > 0 ? name.slice(dot).toLowerCase() : "";
}

export function pathParts(path) {
  return String(path).replaceAll("\\", "/").split("/").filter((part) => part && part !== ".");
}

// Match the integration-layer  storage.inside / extract  rejection rules to explain problems before upload.
export function unsafePathReason(path) {
  const raw = String(path ?? "");
  if (!raw) return "Empty path";
  if (raw.includes("\0")) return "Path contains a null character";
  if (raw.includes(":")) return "Path contains a drive letter or colon";
  if (raw.startsWith("/") || raw.startsWith("\\")) return "Path is not relative";
  const parts = pathParts(raw);
  if (!parts.length) return "Empty path";
  if (String(raw).replaceAll("\\", "/").split("/").includes("..")) return "Path contains a parent-directory reference";
  for (const part of parts) {
    if (part.endsWith(" ") || part.endsWith(".")) return `Path component ends with a space or period: ${part}`;
    if (WINDOWS_DEVICES.has(part.split(".")[0].toUpperCase())) return `Path contains a  Windows  reserved name: ${part}`;
  }
  return "";
}

export function normalizeEntryPath(path) {
  return pathParts(path).join("/");
}

async function transform(bytes, Stream, format) {
  const stream = new Blob([bytes]).stream().pipeThrough(new Stream(format));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}

export function canInflate() {
  return typeof DecompressionStream === "function";
}

async function inflateRaw(bytes) {
  if (!canInflate()) throw new Error("This browser does not support  DecompressionStream, ; import an already extracted artifact package instead.");
  return transform(bytes, DecompressionStream, "deflate-raw");
}

async function deflateRaw(bytes) {
  if (typeof CompressionStream !== "function") return null;
  try {
    return await transform(bytes, CompressionStream, "deflate-raw");
  } catch {
    return null;
  }
}

function findEndOfCentralDirectory(view) {
  const tail = Math.max(0, view.byteLength - 66_000);
  for (let offset = view.byteLength - 22; offset >= tail; offset -= 1) {
    if (view.getUint32(offset, true) === 0x06054b50) return offset;
  }
  return -1;
}

function readZip64Extra(entry, view, need) {
  let cursor = entry.extraOffset;
  const end = cursor + entry.extraLength;
  while (cursor + 4 <= end) {
    const tag = view.getUint16(cursor, true);
    const size = view.getUint16(cursor + 2, true);
    let field = cursor + 4;
    if (tag === 0x0001) {
      if (need.size && entry.size === 0xffffffff) { entry.size = Number(view.getBigUint64(field, true)); field += 8; }
      if (need.compressed && entry.compressedSize === 0xffffffff) { entry.compressedSize = Number(view.getBigUint64(field, true)); field += 8; }
      if (need.offset && entry.localOffset === 0xffffffff) { entry.localOffset = Number(view.getBigUint64(field, true)); field += 8; }
      return;
    }
    cursor = field + size;
  }
}

// The central directory provides authoritative sizes, allowing entries with  data descriptor  to be read correctly.
export async function openZip(file) {
  const buffer = await file.arrayBuffer();
  const view = new DataView(buffer);
  const end = findEndOfCentralDirectory(view);
  if (end < 0) throw new Error("Invalid ZIP file: central directory missing; the file may be corrupt or not an archive.");
  let count = view.getUint16(end + 10, true);
  let directoryOffset = view.getUint32(end + 16, true);
  if (count === 0xffff || directoryOffset === 0xffffffff) {
    const locator = end - 20;
    if (locator < 0 || view.getUint32(locator, true) !== 0x07064b50) throw new Error("The archive contains an unlocatable  ZIP64  structure.");
    const zip64 = Number(view.getBigUint64(locator + 8, true));
    if (view.getUint32(zip64, true) !== 0x06064b50) throw new Error("Archive  ZIP64  central directory is corrupt.");
    count = Number(view.getBigUint64(zip64 + 32, true));
    directoryOffset = Number(view.getBigUint64(zip64 + 48, true));
  }
  if (count > LIMITS.entries) throw new Error(`Extraction limit: at most  ${LIMITS.entries}  entries; found  ${count}  entries.`);
  const entries = [];
  let cursor = directoryOffset;
  let expanded = 0;
  for (let index = 0; index < count; index += 1) {
    if (cursor + 46 > view.byteLength || view.getUint32(cursor, true) !== 0x02014b50) throw new Error("Corrupt archive central directory: incomplete entry record.");
    const flags = view.getUint16(cursor + 8, true);
    const method = view.getUint16(cursor + 10, true);
    const crc = view.getUint32(cursor + 16, true);
    const compressedSize = view.getUint32(cursor + 20, true);
    const size = view.getUint32(cursor + 24, true);
    const nameLength = view.getUint16(cursor + 28, true);
    const extraLength = view.getUint16(cursor + 30, true);
    const commentLength = view.getUint16(cursor + 32, true);
    const externalAttr = view.getUint32(cursor + 38, true);
    const localOffset = view.getUint32(cursor + 42, true);
    const nameBytes = new Uint8Array(buffer, cursor + 46, nameLength);
    const entry = {
      path: new TextDecoder("utf-8").decode(nameBytes),
      flags, method, crc, compressedSize, size, externalAttr, localOffset,
      extraOffset: cursor + 46 + nameLength, extraLength,
    };
    readZip64Extra(entry, view, { size: true, compressed: true, offset: true });
    cursor += 46 + nameLength + extraLength + commentLength;
    entry.directory = entry.path.endsWith("/");
    entry.symlink = ((externalAttr >>> 16) & 0xf000) === 0xa000;
    if (!entry.directory) expanded += entry.size;
    entries.push(entry);
  }
  if (expanded > LIMITS.expanded) throw new Error(`Extraction limit: expanded size  ${formatBytes(expanded)}  exceeds the  1 GiB.`);
  return { buffer, view, entries, expanded };
}

export async function readZipEntry(zip, entry) {
  const { view, buffer } = zip;
  const offset = entry.localOffset;
  if (offset + 30 > view.byteLength || view.getUint32(offset, true) !== 0x04034b50) throw new Error(`Corrupt archive entry: ${entry.path}`);
  const nameLength = view.getUint16(offset + 26, true);
  const extraLength = view.getUint16(offset + 28, true);
  const start = offset + 30 + nameLength + extraLength;
  if (start + entry.compressedSize > view.byteLength) throw new Error(`Truncated archive entry: ${entry.path}`);
  if (entry.flags & 0x1) throw new Error(`Encrypted archive; decrypt it first: ${entry.path}`);
  const raw = new Uint8Array(buffer, start, entry.compressedSize);
  let data;
  if (entry.method === 0) data = new Uint8Array(raw);
  else if (entry.method === 8) {
    try {
      data = await inflateRaw(raw);
    } catch (error) {
      throw new Error(`Could not extract archive entry: ${entry.path}(${error.message})`);
    }
  } else throw new Error(`Unsupported archive compression method ${entry.method}: ${entry.path}`);
  if (data.length !== entry.size) throw new Error(`Archive entry size mismatch: ${entry.path}`);
  if (crc32(data) !== entry.crc) throw new Error(`Archive checksum failed; the file is corrupt: ${entry.path}`);
  return data;
}

const IGNORED = /(^|\/)(__MACOSX\/|\.DS_Store$|Thumbs\.db$)/;

// 「Select source folder」 exclusion rules match complete directory components.，node_modules_backup
//  similarly named source directories are retained. This is consistent with the server;—— these directories would be redundant after upload.
export const IGNORED_DIR_NAMES = new Set([
  ".git", ".hg", ".svn", ".cvs", ".tox", ".nox", ".eggs",
  "node_modules", ".venv", "venv", "__pycache__",
  ".pytest_cache", ".mypy_cache", ".ruff_cache", ".idea", ".vscode", ".gradle",
]);
export const IGNORED_FILE_NAMES = new Set([".DS_Store", "Thumbs.db", "desktop.ini"]);
export const CODE_DIR_IGNORE_NOTE = ".git, .hg, .svn, node_modules, .venv, venv, __pycache__  dependency and cache directories, and  .DS_Store, Thumbs.db  system files";

// Return an empty string to retain the file; otherwise return a brief exclusion reason.
export function folderSkipReason(relativePath) {
  const parts = pathParts(relativePath);
  if (!parts.length) return "Empty path";
  const name = parts.at(-1);
  if (IGNORED_FILE_NAMES.has(name)) return `System file ${name}`;
  const hit = parts.find((part) => IGNORED_DIR_NAMES.has(part));
  return hit ? `Excluded directory ${hit}` : "";
}

// Read a browser-selected folder （File.webkitRelativePath） into package entries.
// items: [{ file, relative }]，relative  includes the selected folder name. Read sequentially to avoid memory spikes.
// Validate entry count, total size, and paths before reading. Return only after all checks pass; on failure the caller retains previous materials.
export function readCodeFolder(items, options = {}) {
  return readMaterialFolder(items, { ...options, kind: "code" });
}

export function readSpaceFolder(items, options = {}) {
  return readMaterialFolder(items, { prefix: "space", ...options, kind: "space" });
}

async function readMaterialFolder(items, { prefix = "code", onProgress, kind } = {}) {
  if (!items.length) throw new Error("No files were read from the selected folder. Check that it is not empty.");
  if (items.length > LIMITS.entries) throw new Error(`The folder contains ${items.length} files, exceeding the ${LIMITS.entries} entry limit. Select a smaller scope or remove dependency directories first.`);
  const plannedSize = items.reduce((total, item) => total + (item.file.size || 0), 0);
  if (plannedSize > LIMITS.expanded) throw new Error(`Total folder size ${formatBytes(plannedSize)} exceeds the 1 GiB packaging limit. Select a smaller scope.`);
  const files = [];
  const ignoredDirs = new Map();
  let ignored = 0;
  let expanded = 0;
  for (let index = 0; index < items.length; index += 1) {
    const { file, relative } = items[index];
    onProgress?.(index + 1, items.length);
    const skip = kind === "code" ? folderSkipReason(relative) : (IGNORED.test(relative) ? "System file" : "");
    if (skip) {
      ignored += 1;
      const key = skip.startsWith("Excluded directory ") ? skip.slice("Excluded directory ".length) : skip;
      ignoredDirs.set(key, (ignoredDirs.get(key) || 0) + 1);
      continue;
    }
    const path = normalizeEntryPath(relative);
    const reason = unsafePathReason(relative);
    if (reason) throw new Error(`${reason}: ${relative}`);
    const size = file.size || 0;
    if (size > LIMITS.compressed) throw new Error(`File  ${formatBytes(size)}  exceeds the  256 MiB Upload limit: ${path}`);
    const data = new Uint8Array(await file.arrayBuffer());
    expanded += size;
    files.push({ path: `${prefix}/${path}`, relative: path, data, size, lastModified: file.lastModified });
  }
  if (!files.length) throw new Error(`All files in the folder were excluded by the filter (${CODE_DIR_IGNORE_NOTE}); nothing remains to upload.`);
  const sourceCount = files.filter((item) => CODE_SUFFIXES.has(suffixOf(item.path))).length;
  if (kind === "code" && !sourceCount) throw new Error("No supported source files were found (.py, .js, .ts, .go, or other supported extensions). Select the source-code directory.");
  const spaceRoots = kind === "space" ? findSpaceRoot(files.map((item) => item.relative)) : [];
  if (kind === "space" && !spaceRoots.length) throw new Error("Incomplete frozen landscape: the same directory must contain  problem_taxonomy.json, solution_taxonomy.json  and  contribution_edges.json.");
  const dirCounts = new Map();
  for (const item of files) {
    const top = pathParts(item.relative)[0] || "";
    dirCounts.set(top, (dirCounts.get(top) || 0) + 1);
  }
  const dirName = [...dirCounts.entries()].sort((a, b) => b[1] - a[1])[0]?.[0] || "";
  return {
    files, dirName, count: files.length, ignored, sourceCount, expanded, spaceRoots,
    ignoredDirs: [...ignoredDirs.entries()].sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0])),
  };
}

// Expand the selected source or / landscape archive, preserving relative paths; the caller adds the package prefix.
export async function expandArchive(file, { prefix = "", keep = () => true } = {}) {
  const zip = await openZip(file);
  const files = [];
  let skippedLinks = 0;
  let skippedNoise = 0;
  for (const entry of zip.entries) {
    if (entry.directory) continue;
    const path = normalizeEntryPath(entry.path);
    if (!path) continue;
    if (IGNORED.test(path)) { skippedNoise += 1; continue; }
    if (entry.symlink) { skippedLinks += 1; continue; }
    const reason = unsafePathReason(path);
    if (reason) throw new Error(`${reason}(${entry.path})`);
    if (!keep(path)) continue;
    const data = await readZipEntry(zip, entry);
    files.push({ path: prefix ? `${prefix}/${path}` : path, relative: path, data, size: data.length });
  }
  if (!files.length) throw new Error("No usable files in the archive after excluding directories, symbolic links, and system files).");
  return { files, skippedLinks, skippedNoise, expanded: files.reduce((total, item) => total + item.size, 0) };
}

// Use the same criteria as the server  detect_code_roots : project-root markers first, then source distribution, then package-root source files.
export function detectRoots(paths, base = "") {
  const relative = paths.map((path) => (base && path.startsWith(`${base}/`) ? path.slice(base.length + 1) : path)).filter(Boolean);
  const join = (path) => (base ? (path === "." ? base : `${base}/${path}`) : path);
  const codeParents = new Set();
  const markers = new Map();
  let rootLevelCode = false;
  for (const path of relative) {
    const parts = pathParts(path);
    const name = parts.at(-1);
    const parent = parts.slice(0, -1).join("/");
    if (CODE_SUFFIXES.has(suffixOf(name))) {
      if (parent) codeParents.add(parent);
      else rootLevelCode = true;
    }
    if (PROJECT_MARKERS.has(name)) {
      const key = parent || ".";
      markers.set(key, [...(markers.get(key) || []), name]);
    }
  }
  const candidates = [];
  for (const [path, names] of markers) {
    const inside = [...codeParents].some((parent) => path === "." || parent === path || parent.startsWith(`${path}/`));
    if (inside) candidates.push({ path: join(path), markers: names.sort(), reason: "Project-root marker" });
  }
  if (!candidates.length) {
    for (const parent of [...codeParents].sort()) candidates.push({ path: join(parent), markers: [], reason: "Source overview" });
  }
  if (rootLevelCode && !candidates.some((item) => item.path === join("."))) candidates.push({ path: join("."), markers: [], reason: "Source files at package root" });
  const seen = new Set();
  return candidates.filter((item) => !seen.has(item.path) && seen.add(item.path)).sort((a, b) => a.path.localeCompare(b.path));
}

// Typical  GitHub  download archives add a repository-name/-branch-name directory; detect it and use it as  code_root。
export function commonWrapper(relativePaths) {
  const first = new Set();
  let nested = 0;
  for (const path of relativePaths) {
    const parts = pathParts(path);
    first.add(parts[0]);
    if (parts.length > 1) nested += 1;
  }
  if (first.size === 1 && nested === relativePaths.length) return [...first][0];
  return "";
}

export function findSpaceRoot(paths) {
  const directories = new Map();
  for (const path of paths) {
    const parts = pathParts(path);
    const parent = parts.slice(0, -1).join("/");
    directories.set(parent, [...(directories.get(parent) || []), parts.at(-1)]);
  }
  const matches = [...directories.entries()]
    .filter(([, names]) => SPACE_FILES.every((name) => names.includes(name)))
    .map(([parent]) => parent)
    .sort((a, b) => pathParts(a).length - pathParts(b).length || a.localeCompare(b));
  return matches;
}

export async function entryBytes(entry) {
  if (entry.data) return entry.data;
  if (entry.file) return new Uint8Array(await entry.file.arrayBuffer());
  throw new Error(`Material content is unreadable: ${entry.path}`);
}

function dosDateTime(value) {
  const date = new Date(value || Date.now());
  const year = Math.min(2107, Math.max(1980, date.getFullYear()));
  return {
    time: (date.getHours() << 11) | (date.getMinutes() << 5) | (date.getSeconds() >> 1),
    date: ((year - 1980) << 9) | ((date.getMonth() + 1) << 5) | date.getDate(),
  };
}

// Create the single-level  /packages/upload  archive accepted by the integration-layer  ZIP；. Shared materials such as the paper are included only once.
export async function buildZip(entries, { onProgress } = {}) {
  const unique = new Map();
  let expanded = 0;
  for (const entry of entries) {
    const path = normalizeEntryPath(entry.path);
    const reason = unsafePathReason(path);
    if (reason) throw new Error(`${reason}(${entry.path})`);
    if (unique.has(path)) continue;
    unique.set(path, { ...entry, path });
    expanded += entry.size ?? entry.data?.length ?? entry.file?.size ?? 0;
  }
  if (!unique.size) throw new Error("No materials to package. Add files first.");
  if (unique.size > LIMITS.entries) throw new Error(`Packaging limit: at most  ${LIMITS.entries}  entries; found  ${unique.size}  entries.`);
  if (expanded > LIMITS.expanded) throw new Error(`Packaging limit: expanded size  ${formatBytes(expanded)}  exceeds the  1 GiB.`);
  const chunks = [];
  const central = [];
  let offset = 0;
  let index = 0;
  for (const entry of unique.values()) {
    const bytes = await entryBytes(entry);
    const name = new TextEncoder().encode(entry.path);
    const crc = crc32(bytes);
    const deflated = bytes.length > 128 ? await deflateRaw(bytes) : null;
    const useDeflate = deflated && deflated.length < bytes.length;
    const payload = useDeflate ? deflated : bytes;
    const method = useDeflate ? 8 : 0;
    const { time, date } = dosDateTime(entry.lastModified);
    const local = new DataView(new ArrayBuffer(30));
    local.setUint32(0, 0x04034b50, true);
    local.setUint16(4, 20, true);
    local.setUint16(6, 0x0800, true);
    local.setUint16(8, method, true);
    local.setUint16(10, time, true);
    local.setUint16(12, date, true);
    local.setUint32(14, crc, true);
    local.setUint32(18, payload.length, true);
    local.setUint32(22, bytes.length, true);
    local.setUint16(26, name.length, true);
    chunks.push(new Uint8Array(local.buffer), name, payload);
    const record = new DataView(new ArrayBuffer(46));
    record.setUint32(0, 0x02014b50, true);
    record.setUint16(4, 20, true);
    record.setUint16(6, 20, true);
    record.setUint16(8, 0x0800, true);
    record.setUint16(10, method, true);
    record.setUint16(12, time, true);
    record.setUint16(14, date, true);
    record.setUint32(16, crc, true);
    record.setUint32(20, payload.length, true);
    record.setUint32(24, bytes.length, true);
    record.setUint16(28, name.length, true);
    record.setUint32(42, offset, true);
    central.push(new Uint8Array(record.buffer), name);
    offset += 30 + name.length + payload.length;
    index += 1;
    onProgress?.(index, unique.size);
  }
  const centralSize = central.reduce((total, part) => total + part.length, 0);
  const end = new DataView(new ArrayBuffer(22));
  end.setUint32(0, 0x06054b50, true);
  end.setUint16(8, unique.size, true);
  end.setUint16(10, unique.size, true);
  end.setUint32(12, centralSize, true);
  end.setUint32(16, offset, true);
  const blob = new Blob([...chunks, ...central, new Uint8Array(end.buffer)], { type: "application/zip" });
  if (blob.size > LIMITS.compressed) throw new Error(`Upload limit: packaged size  ${formatBytes(blob.size)}  exceeds the  256 MiB, . Reduce the source-code scope.`);
  return { blob, count: unique.size, expanded, paths: [...unique.keys()] };
}
