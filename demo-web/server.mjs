import http from 'node:http';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { spawn } from 'node:child_process';

const root = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const publicFiles = new Set(['index.html','demo-web/app.js','demo-web/styles.css','demo-web/index.html','demo-web/assets/favicon.svg']);
const publicFolders = ['01-tim-duong/web/','02-phan-loai-da/web/','03-logic/web/'];
const port = Number(process.env.PORT || 3000);
const types = { '.html': 'text/html; charset=utf-8', '.css': 'text/css; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.json': 'application/json; charset=utf-8', '.png': 'image/png', '.jpg': 'image/jpeg', '.svg': 'image/svg+xml', '.md': 'text/plain; charset=utf-8', '.py': 'text/plain; charset=utf-8', '.csv': 'text/csv; charset=utf-8', '.ico': 'image/x-icon' };
const server = http.createServer((req, res) => {
  let target;
  try { target = path.resolve(root, '.' + decodeURIComponent(new URL(req.url, 'http://localhost').pathname)); }
  catch { res.writeHead(400).end('Bad request'); return; }
  if (target !== root && !target.startsWith(root + path.sep)) { res.writeHead(403).end('Forbidden'); return; }
  if (target === root) target = path.join(root, 'index.html');
  const relative = path.relative(root,target).split(path.sep).join('/');
  if (!publicFiles.has(relative) && !publicFolders.some(dir=>relative.startsWith(dir))) {
    res.writeHead(404).end('Not found'); return;
  }
  if (!fs.existsSync(target) || !fs.statSync(target).isFile()) { res.writeHead(404).end('Not found'); return; }
  res.writeHead(200, { 'Content-Type': types[path.extname(target)] || 'application/octet-stream', 'X-Content-Type-Options': 'nosniff' });
  if (req.method === 'HEAD') { res.end(); return; }
  fs.createReadStream(target).pipe(res);
});
server.on('error', err => {
  if (err.code === 'EADDRINUSE') console.error(`Port ${port} is in use. Open http://localhost:${port} or set PORT to another port.`);
  else console.error(err.message);
  process.exitCode = 1;
});
server.listen(port, '127.0.0.1', () => {
  const url = `http://localhost:${port}`;
  console.log(`CT223H: ${url}\nPress Ctrl+C to stop. No installation or Internet required.`);
  if (process.argv.includes('--open')) {
    if (process.platform === 'win32') spawn('explorer.exe', [url], { windowsHide: true, stdio: 'ignore' }).unref();
  }
});
