import fs from 'node:fs';
import path from 'node:path';
import { spawn, type ChildProcessByStdio } from 'node:child_process';
import type { Readable, Writable } from 'node:stream';
import { fileURLToPath } from 'node:url';
import { encode } from '@msgpack/msgpack';
import type { Diagnostic, HostProbeReport } from './types.js';

const PROTOCOL_MAGIC = 'PRMX';
const PROTOCOL_VERSION = 1;

export class PrismxError extends Error {
  readonly code: string;
  readonly diagnostics: Diagnostic[];

  constructor(code: string, message: string, diagnostics: Diagnostic[] = []) {
    super(
      diagnostics.length > 0
        ? `${code}: ${message}\n${diagnostics.map((d) => `  - [${d.code}] ${d.path}: ${d.message}`).join('\n')}`
        : `${code}: ${message}`,
    );
    this.name = 'PrismxError';
    this.code = code;
    this.diagnostics = diagnostics;
  }
}

function ensureExecutable(filePath: string): void {
  if (process.platform === 'win32') return;
  try {
    const mode = fs.statSync(filePath).mode;
    if ((mode & 0o111) === 0) {
      fs.chmodSync(filePath, mode | 0o755);
    }
  } catch {
    // ignore permission normalization errors
  }
}

/** @internal */
export function _resolveEngineBinary(): string {
  const candidates: string[] = [];
  const envPath = process.env._PRISMX_ENGINE_PATH || process.env.PRISMX_RUNTIME_PATH;
  if (envPath) candidates.push(path.resolve(envPath));

  const here = path.dirname(fileURLToPath(import.meta.url));
  const exe = process.platform === 'win32' ? 'prismx-runtime.exe' : 'prismx-runtime';
  candidates.push(
    path.resolve(here, '../bin', exe),
    path.resolve(here, '../../../target/release', exe),
    path.resolve(here, '../../../target/debug', exe),
  );

  for (const c of candidates) {
    if (fs.existsSync(c)) {
      ensureExecutable(c);
      return c;
    }
  }
  throw new PrismxError(
    'ENGINE_NOT_FOUND',
    'Could not locate bundled prismx native engine binary inside @prismx/sdk.',
  );
}

function encodeEnvelope(command: Record<string, unknown>): Buffer {
  const envelope = {
    magic: PROTOCOL_MAGIC,
    version: PROTOCOL_VERSION,
    sdk_name: '@prismx/sdk',
    sdk_version: '0.1.0',
    command,
  };
  const body = encode(envelope);
  const magicBytes = Buffer.from(PROTOCOL_MAGIC, 'ascii');
  return Buffer.concat([magicBytes, Buffer.from(body.buffer, body.byteOffset, body.byteLength)]);
}

interface PendingRequest {
  resolve: (value: any) => void;
  reject: (err: Error) => void;
}

export class PrismxSession {
  private child: ChildProcessByStdio<Writable, Readable, Readable> | null = null;
  private stdoutBuffer = '';
  private stderrText = '';
  private queue: PendingRequest[] = [];

  private ensureStarted(): ChildProcessByStdio<Writable, Readable, Readable> {
    if (this.child && this.child.exitCode === null && !this.child.killed) {
      return this.child;
    }
    const bin = _resolveEngineBinary();
    const child = spawn(bin, ['--sdk-session'], { stdio: ['pipe', 'pipe', 'pipe'] });
    this.child = child;
    this.stdoutBuffer = '';
    this.stderrText = '';

    child.stderr.on('data', (chunk: Buffer) => {
      this.stderrText += chunk.toString('utf-8');
    });

    child.stdout.on('data', (chunk: Buffer) => {
      this.stdoutBuffer += chunk.toString('utf-8');
      let nlIdx: number;
      while ((nlIdx = this.stdoutBuffer.indexOf('\n')) !== -1) {
        const line = this.stdoutBuffer.slice(0, nlIdx).trim();
        this.stdoutBuffer = this.stdoutBuffer.slice(nlIdx + 1);
        if (!line) continue;
        let msg: any;
        try {
          msg = JSON.parse(line);
        } catch {
          continue;
        }
        const active = this.queue[0];
        if (!active) continue;
        if (msg.event === 'result' && msg.ok) {
          this.queue.shift();
          active.resolve(msg.data);
        } else if (msg.event === 'error') {
          this.queue.shift();
          active.reject(
            new PrismxError(
              msg.code ?? 'ENGINE_ERROR',
              msg.message ?? 'unknown error',
              msg.diagnostics ?? [],
            ),
          );
        }
      }
    });

    child.on('exit', (code) => {
      const pending = this.queue.splice(0, this.queue.length);
      this.child = null;
      if (pending.length > 0) {
        const err = new PrismxError(
          'SESSION_CLOSED',
          `prismx native session exited unexpectedly with code ${code ?? -1}: ${this.stderrText.trim()}`,
        );
        for (const p of pending) p.reject(err);
      }
    });

    return child;
  }

  /** @internal */
  invoke<T = unknown>(command: Record<string, unknown>): Promise<T> {
    const payload = encodeEnvelope(command);
    const lenBuf = Buffer.allocUnsafe(4);
    lenBuf.writeUInt32BE(payload.length, 0);
    const frame = Buffer.concat([lenBuf, payload]);

    return new Promise<T>((resolve, reject) => {
      const child = this.ensureStarted();
      this.queue.push({ resolve, reject });
      child.stdin.write(frame, (err) => {
        if (err) {
          const idx = this.queue.findIndex((p) => p.resolve === resolve);
          if (idx !== -1) this.queue.splice(idx, 1);
          reject(new PrismxError('SESSION_WRITE_ERROR', `failed writing to prismx session: ${err.message}`));
        }
      });
    });
  }

  async probe(): Promise<HostProbeReport> {
    return this.invoke<HostProbeReport>({ op: 'probe' });
  }

  async close(): Promise<void> {
    const child = this.child;
    this.child = null;
    if (!child) return;
    await new Promise<void>((resolve) => {
      let done = false;
      const finish = () => {
        if (done) return;
        done = true;
        resolve();
      };
      child.once('exit', finish);
      try {
        child.stdin.end();
      } catch {
        // ignore
      }
      setTimeout(() => {
        if (!done) {
          try {
            child.kill();
          } catch {
            // ignore
          }
          finish();
        }
      }, 1500);
    });
  }
}

export async function invokeEngine<T = unknown>(
  command: Record<string, unknown>,
  options?: { session?: PrismxSession },
): Promise<T> {
  if (options?.session) {
    return options.session.invoke<T>(command);
  }
  const bin = _resolveEngineBinary();
  const payload = encodeEnvelope(command);

  return new Promise<T>((resolve, reject) => {
    const child = spawn(bin, ['--sdk-ipc'], { stdio: ['pipe', 'pipe', 'pipe'] });
    let stdoutBuf = '';
    let stderrBuf = '';
    let resultData: T | undefined;
    let errorObj: PrismxError | undefined;

    child.stderr.on('data', (chunk: Buffer) => {
      stderrBuf += chunk.toString('utf-8');
    });

    child.stdout.on('data', (chunk: Buffer) => {
      stdoutBuf += chunk.toString('utf-8');
      let nlIdx: number;
      while ((nlIdx = stdoutBuf.indexOf('\n')) !== -1) {
        const line = stdoutBuf.slice(0, nlIdx).trim();
        stdoutBuf = stdoutBuf.slice(nlIdx + 1);
        if (!line) continue;
        try {
          const msg = JSON.parse(line);
          if (msg.event === 'result' && msg.ok) {
            resultData = msg.data as T;
          } else if (msg.event === 'error') {
            errorObj = new PrismxError(
              msg.code ?? 'ENGINE_ERROR',
              msg.message ?? 'unknown error',
              msg.diagnostics ?? [],
            );
          }
        } catch {
          // ignore non-json noise
        }
      }
    });

    child.on('error', (err) => reject(err));
    child.on('exit', (code) => {
      if (errorObj) {
        reject(errorObj);
      } else if (resultData !== undefined) {
        resolve(resultData);
      } else {
        reject(
          new PrismxError(
            'ENGINE_EXIT',
            `prismx native engine exited with code ${code ?? -1}: ${stderrBuf.trim()}`,
          ),
        );
      }
    });

    child.stdin.write(payload);
    child.stdin.end();
  });
}
