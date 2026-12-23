// Python tarafindaki tez.normalize ve app.demo.prepare_code'un cihaz ici karsiligi.
// Telefonda Python ast yok; bu yuzden kod elle yazilmis bir sozcuk tarayicisiyla
// mantiksal satirlara ve deyim agacina ayrilir. Modelin gordugu metin bilgisayardaki
// ile ayni olmalidir; farklar test/parity.ts ile olculur.

export type PrepareResult =
  | { ok: true; code: string; notes: string[] }
  | { ok: false; error: string };

type Stmt = {
  line: number; // 1 tabanli, ast.lineno gibi
  col: number;
  endLine: number;
  words: string[]; // ilk uc kelime
  strings: number; // duz metin sabiti sayisi
  other: boolean; // metin sabiti disinda token var mi
  compound: boolean;
  skipCol: boolean; // case satiri: ast'te deyim degil
  body: Stmt[];
};

type LogicalLine = { indent: number; decorator: boolean; stmts: Stmt[] };

type Lexed = {
  module: Stmt[];
  comments: Map<number, number>; // satir -> yorum sutunu
  invalid: boolean;
};

const COMPOUND = new Set([
  'if', 'elif', 'else', 'for', 'while', 'try', 'except', 'finally', 'with', 'def', 'class',
  'async',
]);
const STRING_PREFIXES = new Set(['r', 'u', 'b', 'f', 'br', 'rb', 'fr', 'rf']);
const SOFT_COMPOUND = new Set(['match', 'case']);

function isIdentStart(c: string): boolean {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c === '_' || c > '\x7f';
}

function isIdentPart(c: string): boolean {
  return isIdentStart(c) || (c >= '0' && c <= '9');
}

function isDigit(c: string): boolean {
  return c >= '0' && c <= '9';
}

function newStmt(line: number, col: number): Stmt {
  return {
    line, col, endLine: line, words: [], strings: 0, other: false, compound: false,
    skipCol: false, body: [],
  };
}

function lex(code: string): Lexed {
  const comments = new Map<number, number>();
  const lines: LogicalLine[] = [];
  let invalid = false;
  const n = code.length;
  let i = 0;
  let line = 1;
  let lineStart = 0;

  const newline = () => {
    line += 1;
    lineStart = i;
  };

  // Metin sabitinin icinde ilerler; i acilis tirnaginin uzerindedir.
  const scanString = (isF: boolean): void => {
    const quote = code[i];
    const triple = code[i + 1] === quote && code[i + 2] === quote;
    i += triple ? 3 : 1;
    while (i < n) {
      const c = code[i];
      if (c === '\\') {
        i += 1;
        if (i < n) {
          const esc = code[i];
          i += 1;
          if (esc === '\n') newline();
        }
        continue;
      }
      if (triple) {
        if (c === quote && code[i + 1] === quote && code[i + 2] === quote) {
          i += 3;
          return;
        }
      } else if (c === quote) {
        i += 1;
        return;
      } else if (c === '\n') {
        invalid = true;
        return;
      }
      if (isF && c === '{') {
        if (code[i + 1] === '{') {
          i += 2;
          continue;
        }
        i += 1;
        scanFExpr(triple);
        continue;
      }
      i += 1;
      if (c === '\n') newline();
    }
    invalid = true;
  };

  // f-string icindeki {ifade}; Python 3.12'de ayni tirnak burada yeniden acilabilir.
  const scanFExpr = (triple: boolean): void => {
    let depth = 1;
    while (i < n && depth > 0) {
      const c = code[i];
      if (c === '{') {
        depth += 1;
      } else if (c === '}') {
        depth -= 1;
      } else if (c === '"' || c === "'") {
        scanString(false);
        continue;
      } else if (c === '\n') {
        if (!triple) return;
        i += 1;
        newline();
        continue;
      }
      i += 1;
    }
  };

  while (i < n) {
    // Mantiksal satir basi: girintiyi oku, bos ve yorum satirlarini gec.
    let col = i - lineStart;
    while (i < n && (code[i] === ' ' || code[i] === '\t' || code[i] === '\f')) {
      i += 1;
      col = code[i - 1] === '\f' ? 0 : col + 1;
    }
    if (i >= n) break;
    if (code[i] === '#') {
      comments.set(line, i - lineStart);
      while (i < n && code[i] !== '\n') i += 1;
    }
    if (i < n && code[i] === '\n') {
      i += 1;
      newline();
      continue;
    }
    if (i >= n) break;

    const logical: LogicalLine = { indent: col, decorator: code[i] === '@', stmts: [] };
    let cur = newStmt(line, i - lineStart);
    logical.stmts.push(cur);
    let started = false; // cur icin token goruldu mu
    let depth = 0;
    let lambdas = 0;
    let colonSeen = false;
    let done = false;

    const beginToken = () => {
      if (!started) {
        cur.line = line;
        cur.col = i - lineStart;
        started = true;
      }
    };
    const nextStmt = () => {
      cur = newStmt(line, i - lineStart);
      logical.stmts.push(cur);
      started = false;
    };

    while (i < n && !done) {
      const c = code[i];
      if (c === ' ' || c === '\t' || c === '\f') {
        i += 1;
      } else if (c === '\n') {
        i += 1;
        if (depth === 0) done = true;
        newline();
      } else if (c === '#') {
        comments.set(line, i - lineStart);
        while (i < n && code[i] !== '\n') i += 1;
      } else if (c === '\\' && code[i + 1] === '\n') {
        i += 2;
        newline();
      } else if (c === '"' || c === "'") {
        beginToken();
        scanString(false);
        cur.strings += 1;
        cur.endLine = line;
      } else if (isIdentStart(c)) {
        beginToken();
        const start = i;
        while (i < n && isIdentPart(code[i])) i += 1;
        const word = code.slice(start, i);
        const lower = word.toLowerCase();
        if ((code[i] === '"' || code[i] === "'") && STRING_PREFIXES.has(lower)) {
          scanString(lower.includes('f'));
          cur.endLine = line;
          if (lower.includes('f') || lower.includes('b')) cur.other = true;
          else cur.strings += 1;
          continue;
        }
        cur.other = true;
        cur.endLine = line;
        if (cur.words.length < 3) cur.words.push(word);
        if (depth === 0 && word === 'lambda') lambdas += 1;
      } else if (isDigit(c)) {
        beginToken();
        while (i < n && (isIdentPart(code[i]) || code[i] === '.')) i += 1;
        cur.other = true;
        cur.endLine = line;
      } else {
        beginToken();
        i += 1;
        cur.endLine = line;
        if (c === '(' || c === '[' || c === '{') {
          depth += 1;
          if (c !== '(') cur.other = true;
        } else if (c === ')' || c === ']' || c === '}') {
          depth -= 1;
          if (depth < 0) {
            invalid = true;
            depth = 0;
          }
          if (c !== ')') cur.other = true;
        } else if (c === ';' && depth === 0) {
          nextStmt();
        } else if (c === ':' && depth === 0) {
          if (code[i] === '=') {
            i += 1;
            cur.other = true;
          } else if (lambdas > 0) {
            lambdas -= 1;
            cur.other = true;
          } else if (!colonSeen && isCompoundHeader(cur)) {
            colonSeen = true;
            cur.compound = true;
            cur.skipCol = cur.words[0] === 'case';
            nextStmt();
          } else {
            cur.other = true;
          }
        } else {
          cur.other = true;
        }
      }
    }
    if (depth > 0) invalid = true;
    // Sondaki ; veya baslik sonrasi bos deyim atilir.
    while (logical.stmts.length > 1) {
      const last = logical.stmts[logical.stmts.length - 1];
      if (last.words.length || last.other || last.strings) break;
      logical.stmts.pop();
    }
    lines.push(logical);
  }

  let idx = 0;
  const parseBlock = (indent: number): Stmt[] => {
    const out: Stmt[] = [];
    while (idx < lines.length) {
      const l = lines[idx];
      if (l.indent < indent) break;
      if (l.indent > indent) invalid = true;
      idx += 1;
      if (l.decorator) continue;
      const head = l.stmts[0];
      if (head.compound) {
        const inline = l.stmts.slice(1);
        if (inline.length) {
          head.body = inline;
        } else if (idx < lines.length && lines[idx].indent > l.indent) {
          head.body = parseBlock(lines[idx].indent);
        } else {
          invalid = true;
        }
        out.push(head);
      } else {
        out.push(...l.stmts);
      }
    }
    return out;
  };
  const module: Stmt[] = [];
  while (idx < lines.length) {
    const before = idx;
    module.push(...parseBlock(0));
    if (idx === before) idx += 1;
  }
  return { module, comments, invalid };
}

function isCompoundHeader(s: Stmt): boolean {
  const first = s.words[0];
  if (first === undefined) return false;
  if (COMPOUND.has(first)) return true;
  // match ve case yumusak anahtar kelime: "match: int" gibi ifadeler disarida kalir.
  return SOFT_COMPOUND.has(first) && (s.words.length > 1 || s.strings > 0 || s.other);
}

function isDef(s: Stmt): boolean {
  return s.words[0] === 'def' || (s.words[0] === 'async' && s.words[1] === 'def');
}

function defName(s: Stmt): string {
  return s.words[0] === 'def' ? (s.words[1] ?? '') : (s.words[2] ?? '');
}

function endLine(s: Stmt): number {
  return s.body.length ? Math.max(s.endLine, endLine(s.body[s.body.length - 1])) : s.endLine;
}

function walk(stmts: Stmt[], visit: (s: Stmt) => void): void {
  for (const s of stmts) {
    visit(s);
    walk(s.body, visit);
  }
}

// Python str.splitlines ile ayni satir sonlari.
function splitLines(text: string): string[] {
  const out: string[] = [];
  let start = 0;
  for (let i = 0; i < text.length; i += 1) {
    const c = text.charCodeAt(i);
    const breaks = c === 10 || c === 13 || c === 11 || c === 12 || (c >= 0x1c && c <= 0x1e)
      || c === 0x85 || c === 0x2028 || c === 0x2029;
    if (!breaks) continue;
    out.push(text.slice(start, i));
    if (c === 13 && text.charCodeAt(i + 1) === 10) i += 1;
    start = i + 1;
  }
  if (start < text.length) out.push(text.slice(start));
  return out;
}

function expandTabs(text: string, size = 4): string {
  if (!text.includes('\t')) return text;
  let out = '';
  let col = 0;
  for (const c of text) {
    if (c === '\t') {
      const pad = size - (col % size);
      out += ' '.repeat(pad);
      col += pad;
    } else {
      out += c;
      col = c === '\n' || c === '\r' ? 0 : col + 1;
    }
  }
  return out;
}

function dedent(text: string): string {
  const lines = text.split('\n').map((l) => (/^[ \t]+$/.test(l) ? '' : l));
  let margin: string | null = null;
  for (const l of lines) {
    if (l === '') continue;
    const m = /^[ \t]*/.exec(l);
    const lead = m ? m[0] : '';
    if (lead.length === l.length) continue;
    if (margin === null) {
      margin = lead;
    } else {
      let k = 0;
      while (k < margin.length && k < lead.length && margin[k] === lead[k]) k += 1;
      margin = margin.slice(0, k);
    }
  }
  if (!margin) return lines.join('\n');
  const cut = margin;
  return lines.map((l) => (l.startsWith(cut) ? l.slice(cut.length) : l)).join('\n');
}

function leadLength(line: string, spacesOnly: boolean): number {
  let k = 0;
  while (k < line.length) {
    const c = line[k];
    if (c === ' ' || (!spacesOnly && /\s/.test(c))) k += 1;
    else break;
  }
  return k;
}

function docstringOf(parent: { body: Stmt[] }): Stmt | null {
  const first = parent.body[0];
  if (!first || first.compound || first.other || first.strings === 0) return null;
  return first;
}

function stripDocstrings(code: string): string {
  const { module } = lex(code);
  const lines = splitLines(code);
  const drop = new Set<number>();
  const toPass = new Map<number, string>();

  const moduleDoc = docstringOf({ body: module });
  if (moduleDoc) {
    for (let k = moduleDoc.line - 1; k <= moduleDoc.endLine - 1; k += 1) drop.add(k);
  }
  walk(module, (node) => {
    if (!isDef(node) && node.words[0] !== 'class') return;
    const doc = docstringOf(node);
    if (!doc || doc.line === node.line) return;
    const start = doc.line - 1;
    const end = doc.endLine - 1;
    if (node.body.length === 1) {
      const text = lines[start] ?? '';
      toPass.set(start, `${text.slice(0, leadLength(text, false))}pass`);
      for (let k = start + 1; k <= end; k += 1) drop.add(k);
    } else {
      for (let k = start; k <= end; k += 1) drop.add(k);
    }
  });

  const out: string[] = [];
  lines.forEach((line, k) => {
    const replaced = toPass.get(k);
    if (replaced !== undefined) out.push(replaced);
    else if (!drop.has(k)) out.push(line);
  });
  return `${out.join('\n')}\n`;
}

function stripComments(code: string): string {
  const { comments } = lex(code);
  const lines = splitLines(code);
  const out: string[] = [];
  lines.forEach((line, k) => {
    const col = comments.get(k + 1);
    if (col === undefined) {
      out.push(line);
      return;
    }
    const kept = line.slice(0, col).replace(/\s+$/, '');
    if (kept) out.push(kept);
  });
  return `${out.join('\n')}\n`;
}

function fixFirstLineIndent(code: string): string {
  const { module } = lex(code);
  if (module.length !== 1 || !isDef(module[0])) return code;
  const fn = module[0];
  if (!fn.body.length) return code;
  const lines = splitLines(code);
  const bodyCol = fn.body[0].col;
  let minCol = Infinity;
  walk(fn.body, (s) => {
    if (!s.skipCol && s.col > bodyCol && s.col < minCol) minCol = s.col;
  });
  const unit = minCol === Infinity ? 4 : minCol - bodyCol;
  const extra = bodyCol - unit;
  if (extra <= 0) return code;
  const out = [lines[0]];
  for (const line of lines.slice(1)) {
    out.push(line.slice(Math.min(extra, leadLength(line, true))));
  }
  const fixed = `${out.join('\n')}\n`;
  return lex(fixed).invalid ? code : fixed;
}

function stripNewlines(text: string): string {
  let a = 0;
  let b = text.length;
  while (a < b && text[a] === '\n') a += 1;
  while (b > a && text[b - 1] === '\n') b -= 1;
  return text.slice(a, b);
}

/** Docstring ve yorumlari temizler; kod ayristirilamiyorsa null doner. */
export function normalizeCode(input: string): string | null {
  let code = dedent(expandTabs(input.replace(/\r\n/g, '\n')));
  if (lex(code).invalid) return null;
  code = fixFirstLineIndent(code);
  code = stripComments(stripDocstrings(code));
  code = `${stripNewlines(code.replace(/\n\s*\n(\s*\n)+/g, '\n\n'))}\n`;
  return lex(code).invalid ? null : code;
}

// ---------------------------------------------------------------------------
// Kanonik bosluklar: tez.normalize.canonical_spacing'in birebir karsiligi.
// OCR virgul/operator cevresindeki bosluklari dusurup ekleyebildigi icin her satir,
// metin sabitlerine ve girintiye dokunmadan PEP8'e yakin tek bir bicime getirilir.
// ---------------------------------------------------------------------------

const KEYWORDS = new Set((
  'and as assert async await break class continue def del elif else except finally '
  + 'for from global if import in is lambda nonlocal not or pass raise return try '
  + 'while with yield').split(' '));
const OPS3 = new Set(['**=', '//=', '>>=', '<<=', '...']);
const OPS2 = new Set(['->', ':=', '**', '//', '<<', '>>', '<=', '>=', '==', '!=', '+=', '-=',
  '*=', '/=', '%=', '&=', '|=', '^=', '@=']);
const OP1 = '+-*/%@&|^~<>=';
const UNARY = new Set(['-', '+', '~', '*', '**']);
// Bu turdeki tokenlardan sonra gelen - + ~ * ** tekli (unary) operatordur.
const UNARY_AFTER = new Set(['open', 'comma', 'semi', 'colon', 'kw', 'op', 'other']);

type Tok = { kind: string; role: string };
type Frame = { br: string; ann: boolean; lambdas: number };

function isSpaceChar(c: string | undefined): boolean {
  return c === ' ' || c === '\t' || c === '\f';
}

// i acilis tirnagindadir; metin sabitinin bittigi konumu dondurur.
function scanStringAt(code: string, start: number, isF: boolean): number {
  const n = code.length;
  const quote = code[start];
  const triple = code[start + 1] === quote && code[start + 2] === quote;
  let i = start + (triple ? 3 : 1);
  while (i < n) {
    const c = code[i];
    if (c === '\\') {
      i += 2;
      continue;
    }
    if (triple) {
      if (c === quote && code[i + 1] === quote && code[i + 2] === quote) return i + 3;
    } else if (c === quote) {
      return i + 1;
    } else if (c === '\n') {
      return i;
    }
    if (isF && c === '{') {
      if (code[i + 1] === '{') {
        i += 2;
        continue;
      }
      i = scanFExprAt(code, i + 1, triple);
      continue;
    }
    i += 1;
  }
  return n;
}

function scanFExprAt(code: string, start: number, triple: boolean): number {
  const n = code.length;
  let depth = 1;
  let i = start;
  while (i < n && depth > 0) {
    const c = code[i];
    if (c === '{') {
      depth += 1;
    } else if (c === '}') {
      depth -= 1;
    } else if (c === '"' || c === "'") {
      i = scanStringAt(code, i, false);
      continue;
    } else if (c === '\n' && !triple) {
      return i;
    }
    i += 1;
  }
  return i;
}

function spaceBetween(a: Tok | null, b: Tok): boolean {
  if (a === null) return false;
  const ak = a.kind;
  const bk = b.kind;
  if (bk === 'close' || bk === 'comma' || bk === 'semi' || bk === 'colon') return false;
  if (ak === 'open' || (ak === 'colon' && a.role === 'slice')) return false;
  if (a.role === 'kwarg' || a.role === 'unary' || b.role === 'kwarg') return false;
  if (ak === 'op' || bk === 'op') return true;
  if (ak === 'dot' || bk === 'dot') return ak === 'kw' || bk === 'kw' || (ak === 'num' && bk === 'dot');
  if (bk === 'open' && b.role === 'call') return ak === 'kw';
  return true;
}

function rstripSpaces(s: string): string {
  let e = s.length;
  while (e > 0 && isSpaceChar(s[e - 1])) e -= 1;
  return s.slice(0, e);
}

/** Satir ici bosluklari kanonik (PEP8'e yakin) bicime getirir; girinti ve metinler korunur. */
export function canonicalSpacing(code: string): string {
  const out: string[] = [];
  const n = code.length;
  let i = 0;
  const stack: Frame[] = [{ br: '', ann: false, lambdas: 0 }];
  let prev: string | null = null;
  let linePrev: Tok | null = null;
  let stmtStart = true;
  let lineStart = true;

  const emit = (kind: string, role: string, text: string): void => {
    if (spaceBetween(linePrev, { kind, role })) out.push(' ');
    out.push(text);
    prev = kind;
    linePrev = { kind, role };
    stmtStart = false;
  };

  while (i < n) {
    const c = code[i];
    if (lineStart) {
      let j = i;
      while (j < n && isSpaceChar(code[j])) j += 1;
      out.push(code.slice(i, j));
      i = j;
      lineStart = false;
      continue;
    }
    if (isSpaceChar(c)) {
      i += 1;
    } else if (c === '\n') {
      if (out.length && rstripSpaces(out[out.length - 1]) === '') out.pop();
      out.push('\n');
      i += 1;
      lineStart = true;
      linePrev = null;
      if (stack.length === 1) {
        prev = null;
        stmtStart = true;
      }
    } else if (c === '\\' && code[i + 1] === '\n') {
      out.push(linePrev !== null ? ' \\\n' : '\\\n');
      i += 2;
      lineStart = true;
      linePrev = null;
    } else if (c === '#') {
      let j = code.indexOf('\n', i);
      if (j < 0) j = n;
      out.push((linePrev !== null ? '  ' : '') + rstripSpaces(code.slice(i, j)));
      i = j;
    } else if (c === '"' || c === "'") {
      const j = scanStringAt(code, i, false);
      emit('str', '', code.slice(i, j));
      i = j;
    } else if (isIdentStart(c)) {
      let j = i;
      while (j < n && isIdentPart(code[j])) j += 1;
      const word = code.slice(i, j);
      const low = word.toLowerCase();
      if (j < n && (code[j] === '"' || code[j] === "'") && STRING_PREFIXES.has(low)) {
        j = scanStringAt(code, j, low.includes('f'));
        emit('str', '', code.slice(i, j));
      } else if (KEYWORDS.has(word)) {
        if (word === 'lambda') stack[stack.length - 1].lambdas += 1;
        emit('kw', '', word);
      } else {
        emit('name', '', word);
      }
      i = j;
    } else if (isDigit(c) || (c === '.' && i + 1 < n && isDigit(code[i + 1]))) {
      let j = i;
      const radix = ['0x', '0o', '0b'].includes(code.slice(i, i + 2).toLowerCase());
      while (j < n && (isIdentPart(code[j]) || code[j] === '.')) {
        j += 1;
        if (!radix && (code[j - 1] === 'e' || code[j - 1] === 'E')
          && (code[j] === '+' || code[j] === '-') && j + 1 < n && isDigit(code[j + 1])) {
          j += 1;
        }
      }
      emit('num', '', code.slice(i, j));
      i = j;
    } else {
      let tok = c;
      if (OPS3.has(code.slice(i, i + 3))) tok = code.slice(i, i + 3);
      else if (OPS2.has(code.slice(i, i + 2))) tok = code.slice(i, i + 2);
      i += tok.length;
      const top = stack[stack.length - 1];
      if (tok === '...') {
        emit('name', '', tok);
      } else if (tok === '(' || tok === '[' || tok === '{') {
        emit('open', tok !== '{' ? 'call' : '', tok);
        stack.push({ br: tok, ann: false, lambdas: 0 });
      } else if (tok === ')' || tok === ']' || tok === '}') {
        if (stack.length > 1) stack.pop();
        emit('close', '', tok);
      } else if (tok === ',') {
        top.ann = false;
        emit('comma', '', tok);
      } else if (tok === ';') {
        emit('semi', '', tok);
        if (stack.length === 1) stmtStart = true;
      } else if (tok === ':') {
        let role = '';
        if (top.lambdas > 0) top.lambdas -= 1;
        else if (top.br === '[') role = 'slice';
        else if (top.br === '(') top.ann = true;
        emit('colon', role, tok);
      } else if (tok === '.') {
        emit('dot', '', tok);
      } else if (tok === '=') {
        const kwarg = (top.br === '(' && !top.ann) || top.lambdas > 0;
        emit('op', kwarg ? 'kwarg' : '', tok);
      } else if (tok === '@' && stmtStart) {
        emit('op', 'unary', tok);
      } else if (UNARY.has(tok) && (prev === null || UNARY_AFTER.has(prev))) {
        emit('op', 'unary', tok);
      } else if (OPS3.has(tok) || OPS2.has(tok) || OP1.includes(tok)) {
        emit('op', '', tok);
      } else {
        emit('other', '', tok);
      }
    }
  }
  return out.join('');
}

function fenceBlocks(text: string): string[] {
  const out: string[] = [];
  const re = /```(?:python|py)?\s*\n([\s\S]*?)```/gi;
  for (let m = re.exec(text); m; m = re.exec(text)) out.push(m[1]);
  return out;
}

/** Metindeki ilk fonksiyonu dekoratorsuz cikarir; yoksa null. */
export function extractFunction(text: string): string | null {
  const blocks = fenceBlocks(text);
  for (const raw of blocks.length ? blocks : [text]) {
    const block = dedent(expandTabs(raw.replace(/\r\n/g, '\n')));
    const { module, invalid } = lex(block);
    if (invalid) continue;
    const funcs = module.filter(isDef);
    for (const cls of module.filter((s) => s.words[0] === 'class')) {
      funcs.push(...cls.body.filter(isDef));
    }
    if (!funcs.length) continue;
    const fn = funcs[0];
    const lines = splitLines(block).slice(fn.line - 1, endLine(fn));
    return `${dedent(lines.join('\n'))}\n`;
  }
  return null;
}

/** Yapistirilan veya OCR'dan gelen metni modele girecek hale getirir. */
export function prepareCode(input: string): PrepareResult {
  if (!input.trim()) {
    return { ok: false, error: 'Lütfen analiz edilecek bir Python fonksiyonu giriniz.' };
  }
  const { module, invalid } = lex(input.replace(/\r\n/g, '\n'));
  if (invalid && extractFunction(input) === null) {
    return { ok: false, error: 'Kod ayrıştırılamadı. Parantez, tırnak ve girintileri kontrol edin.' };
  }
  let hasDef = false;
  walk(module, (s) => {
    if (isDef(s)) hasDef = true;
  });
  if (!hasDef && extractFunction(input) === null) {
    return { ok: false, error: "Fonksiyon tanımı ('def ...') bulunamadı. Lütfen bir Python fonksiyonu giriniz." };
  }

  const notes: string[] = [];
  let code = input;
  const single = module.length === 1 && isDef(module[0]);
  if (!single) {
    const func = extractFunction(code);
    if (func !== null && normalizeCode(func) !== null) {
      const name = defName(lex(func).module[0]);
      notes.push(`Kod birden fazla öğe içeriyor. Modeller tek fonksiyonla eğitildiği için yalnızca ${name} fonksiyonu analiz edildi.`);
      code = func;
    }
  }
  const cleaned = normalizeCode(code);
  if (cleaned === null) {
    return { ok: false, error: 'Kod ayrıştırılamadı. Parantez, tırnak ve girintileri kontrol edin.' };
  }
  // OCR'in dusurdugu/ekledigi bosluklar karari degistirmesin (app.demo.prepare_code ile ayni).
  const norm = canonicalSpacing(cleaned);
  for (let k = 0; k < norm.length; k += 1) {
    if (norm.charCodeAt(k) > 127) {
      notes.push('Kodda İngilizce dışı karakterler var. Modeller İngilizce kodla eğitildiği için bu sonuç daha az güvenilir olabilir.');
      break;
    }
  }
  return { ok: true, code: norm, notes };
}
