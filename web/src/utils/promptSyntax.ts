/**
 * Exact A1111 / sdwebui-ng Prompt Lexer, Syntax Highlighting Span Builder,
 * Non-Intrusive Diagnostics Checker, & Live Cursor Context Inspector.
 *
 * Strictly preserves 1:1 character identity (`spans.map(s => s.text).join("") === text`)
 * so the zero-drift `<pre>` backdrop aligns pixel-for-pixel with the native `<textarea>`.
 */

export type HighlightSpanKind =
  | "plain"
  | "comment"
  | "escape_slash"
  | "escaped_char"
  | "lora_punct"
  | "lora_name"
  | "lora_weight"
  | "keyword_break"
  | "punct_emphasis"
  | "weight_value"
  | "punct_deemphasis"
  | "punct_schedule"
  | "schedule_when";

export type DiagnosticSeverity = "error" | "warning";

export interface PromptHighlightSpan {
  start: number;
  end: number;
  text: string;
  kind: HighlightSpanKind;
  /** Effective cumulative attention weight on `plain` / `escaped_char` tokens (1.0 = neutral). */
  weight: number;
  diagnostic?: DiagnosticSeverity;
  activeBracketMatch?: boolean;
}

export interface PromptDiagnostic {
  id: string;
  severity: DiagnosticSeverity;
  start: number;
  end: number;
  messageZh: string;
  messageEn: string;
  fixKind?: "escape_tag_parens";
  applyFix?: (source: string) => string;
}

export interface PromptSpecialContext {
  kind:
    | "comment"
    | "lora"
    | "break"
    | "alternate"
    | "scheduled"
    | "deemphasis"
    | "emphasis"
    | "escaped";
  badgeZh: string;
  badgeEn: string;
  detailZh?: string;
  detailEn?: string;
  /** Hide attention weight badge when cursor is inside non-weighted constructs (comment, LoRA, BREAK). */
  hideWeight?: boolean;
}

export interface PromptCursorInfo {
  tokenText: string;
  effectiveWeight: number;
  weightFactors: number[];
  specialContext: PromptSpecialContext | null;
}

export interface PromptSyntaxAnalysis {
  spans: PromptHighlightSpan[];
  diagnostics: PromptDiagnostic[];
  cursorInfo: PromptCursorInfo | null;
  unescapedTagParenFixes: Array<{ openIdx: number; closeIdx: number }>;
}

export interface AnalyzePromptOptions {
  knownLoras?: string[];
  steps?: number;
  enableHr?: boolean;
  cursorOffset?: number | null;
}

interface BracketNode {
  kind: "(" | "[";
  openIdx: number;
  closeIdx: number; // inclusive index of closing ')' or ']'
  topPipes: number[];
  topColons: number[];
  topCommas: number[];
  children: BracketNode[];
  role:
    | "emphasis_implicit"
    | "emphasis_explicit"
    | "deemphasis"
    | "alternate"
    | "scheduled";
  multiplier: number;
  /** If `role === "emphasis_explicit"`, start index of `:weight)` (`lastColon`). */
  weightColonIdx?: number;
  /** If `role === "scheduled"`, parsed numeric threshold & whether it contains a decimal point. */
  whenColonIdx?: number;
  whenValue?: number;
  whenIsFloat?: boolean;
}

interface AngleNode {
  start: number;
  end: number; // exclusive
  validLora: boolean;
  loraName?: string;
  loraNameStart?: number;
  loraNameEnd?: number;
  loraWeight?: number;
  loraWeightStart?: number;
  loraWeightEnd?: number;
}

interface CommentRange {
  start: number;
  end: number; // exclusive
}

interface EscapePair {
  slashIdx: number;
  charIdx: number;
}

const VALID_FLOAT_RE = /^\s*([+-]?(?:\d+\.?\d*|\.\d+))\s*$/;
const LOOSE_DOT_NUM_RE = /^\s*[+-]?[.\d]+\s*$/;
const COMMA_DECIMAL_RE = /^\s*[+-]?\d+,\d+\s*$/;

function formatFactorChain(factors: number[]): string {
  if (factors.length === 0) return "1.00×";
  const parts: string[] = [];
  let i = 0;
  while (i < factors.length) {
    const f = factors[i];
    let run = 1;
    while (i + run < factors.length && Math.abs(factors[i + run] - f) < 1e-6) {
      run += 1;
    }
    const label = Math.abs(f - 1 / 1.1) < 1e-4 ? "0.91" : Number(f.toFixed(2)).toString();
    if (run >= 2) {
      const sup =
        run === 2 ? "²" : run === 3 ? "³" : run === 4 ? "⁴" : `^${run}`;
      parts.push(`${label}${sup}`);
    } else {
      parts.push(label);
    }
    i += run;
  }
  return parts.join("×");
}

export function applyAllUnescapedTagParenFixes(
  source: string,
  fixes: Array<{ openIdx: number; closeIdx: number }>
): string {
  if (!fixes.length) return source;
  const indices = new Set<number>();
  for (const f of fixes) {
    indices.add(f.openIdx);
    indices.add(f.closeIdx);
  }
  const sorted = Array.from(indices).sort((a, b) => b - a);
  let out = source;
  for (const idx of sorted) {
    out = out.slice(0, idx) + "\\" + out.slice(idx);
  }
  return out;
}

export function analyzePromptSyntax(
  text: string,
  options?: AnalyzePromptOptions
): PromptSyntaxAnalysis {
  const n = text.length;
  if (n === 0) {
    return {
      spans: [],
      diagnostics: [],
      cursorInfo: null,
      unescapedTagParenFixes: [],
    };
  }

  const knownLorasSet =
    options?.knownLoras !== undefined ? new Set(options.knownLoras) : null;
  const steps = options?.steps && options.steps > 0 ? options.steps : 25;
  const enableHr = Boolean(options?.enableHr);
  const cursor =
    typeof options?.cursorOffset === "number"
      ? Math.max(0, Math.min(n, options.cursorOffset))
      : null;

  const comments: CommentRange[] = [];
  const escapes: EscapePair[] = [];
  const angles: AngleNode[] = [];
  const diagnostics: PromptDiagnostic[] = [];
  const unescapedTagParenFixes: Array<{ openIdx: number; closeIdx: number }> = [];

  interface StackFrame {
    kind: "(" | "[";
    openIdx: number;
    topPipes: number[];
    topColons: number[];
    topCommas: number[];
    children: BracketNode[];
  }

  const stack: StackFrame[] = [];
  const rootBrackets: BracketNode[] = [];
  const allBrackets: BracketNode[] = [];

  const addDiag = (
    severity: DiagnosticSeverity,
    start: number,
    end: number,
    messageZh: string,
    messageEn: string,
    extra?: Pick<PromptDiagnostic, "fixKind" | "applyFix">
  ) => {
    diagnostics.push({
      id: `${severity}-${start}-${end}-${diagnostics.length}`,
      severity,
      start: Math.max(0, Math.min(n, start)),
      end: Math.max(start + 1, Math.min(n, end)),
      messageZh,
      messageEn,
      ...extra,
    });
  };

  // ==================== PASS 1: LEX & MATCH BRACKETS ====================
  let i = 0;
  while (i < n) {
    const ch = text[i];

    // 1. Backslash Escape (not escaping newline)
    if (ch === "\\" && i + 1 < n && text[i + 1] !== "\n" && text[i + 1] !== "\r") {
      escapes.push({ slashIdx: i, charIdx: i + 1 });
      i += 2;
      continue;
    }

    // 2. Line Comment `# ...`
    if (ch === "#") {
      let end = i + 1;
      while (end < n && text[end] !== "\n") end += 1;
      comments.push({ start: i, end });
      i = end;
      continue;
    }

    // 3. Angle Network Tag `<...>`
    if (ch === "<") {
      let scan = i + 1;
      let closeAngle = -1;
      while (scan < n && text[scan] !== "\n" && text[scan] !== "\r") {
        if (text[scan] === "\\" && scan + 1 < n) {
          scan += 2;
          continue;
        }
        if (text[scan] === "#" || text[scan] === "<") {
          break;
        }
        if (text[scan] === ">") {
          closeAngle = scan;
          break;
        }
        scan += 1;
      }

      if (closeAngle === -1) {
        addDiag("error", i, i + 1, '未闭合的 "<"', 'Unclosed "<"');
        i += 1;
        continue;
      }

      const rawTag = text.slice(i, closeAngle + 1);
      const loraMatch = /^<lora:([^:>]+):([^:>]+)(?::([^>]+))?>$/i.exec(rawTag);
      if (loraMatch) {
        const rawName = loraMatch[1];
        const trimmedName = rawName.trim();
        const rawWeight = loraMatch[2];
        const nameStart = i + 6; // "<lora:".length
        const nameEnd = nameStart + rawName.length;
        const weightStart = nameEnd + 1;
        const weightEnd = weightStart + rawWeight.length;
        const numMatch = VALID_FLOAT_RE.exec(rawWeight);

        if (!trimmedName) {
          addDiag("error", i, closeAngle + 1, "LoRA 名称不能为空", "LoRA name is empty");
          angles.push({ start: i, end: closeAngle + 1, validLora: false });
        } else if (!numMatch) {
          addDiag(
            "error",
            weightStart,
            weightEnd,
            `LoRA 权重 "${rawWeight.trim()}" 不是有效数字`,
            `Invalid LoRA weight "${rawWeight.trim()}"`
          );
          angles.push({ start: i, end: closeAngle + 1, validLora: false });
        } else {
          const wVal = parseFloat(numMatch[1]);
          angles.push({
            start: i,
            end: closeAngle + 1,
            validLora: true,
            loraName: trimmedName,
            loraNameStart: nameStart,
            loraNameEnd: nameEnd,
            loraWeight: wVal,
            loraWeightStart: weightStart,
            loraWeightEnd: weightEnd,
          });
          if (knownLorasSet !== null && !knownLorasSet.has(trimmedName)) {
            addDiag(
              "warning",
              nameStart,
              nameEnd,
              `未扫描到名为 "${trimmedName}" 的 LoRA 模型`,
              `LoRA model "${trimmedName}" not found`
            );
          } else if (Math.abs(wVal) > 2.0) {
            addDiag(
              "warning",
              weightStart,
              weightEnd,
              `LoRA 权重 (${wVal}×) 偏高，可能导致画面崩坏`,
              `Extreme LoRA weight (${wVal}×)`
            );
          }
        }
      } else if (/^<lora\b/i.test(rawTag)) {
        addDiag(
          "error",
          i,
          closeAngle + 1,
          "LoRA 语法不完整，格式应为 <lora:名称:权重>",
          "Malformed LoRA tag; expected <lora:name:weight>"
        );
        angles.push({ start: i, end: closeAngle + 1, validLora: false });
      } else {
        addDiag(
          "warning",
          i,
          closeAngle + 1,
          `不支持的尖括号语法 "${rawTag}"（仅支持 <lora:名称:权重>）`,
          `Unsupported tag "${rawTag}" (only <lora:name:weight> is supported)`
        );
        angles.push({ start: i, end: closeAngle + 1, validLora: false });
      }

      i = closeAngle + 1;
      continue;
    }

    if (ch === ">") {
      addDiag("warning", i, i + 1, '多余的 ">"', 'Unmatched ">"');
      i += 1;
      continue;
    }

    // 4. Open Brackets `(` or `[`
    if (ch === "(" || ch === "[") {
      stack.push({
        kind: ch,
        openIdx: i,
        topPipes: [],
        topColons: [],
        topCommas: [],
        children: [],
      });
      i += 1;
      continue;
    }

    // 5. Close Brackets `)` or `]`
    if (ch === ")" || ch === "]") {
      const wantOpen: "(" | "[" = ch === ")" ? "(" : "[";
      let matchPos = -1;
      for (let s = stack.length - 1; s >= 0; s--) {
        if (stack[s].kind === wantOpen) {
          matchPos = s;
          break;
        }
      }

      if (matchPos === -1) {
        addDiag(
          "error",
          i,
          i + 1,
          `多余的右括号 "${ch}"`,
          `Unmatched closing "${ch}"`
        );
        i += 1;
        continue;
      }

      // Recover cleanly if inner brackets of the opposite kind were left unclosed
      while (stack.length - 1 > matchPos) {
        const orphan = stack.pop()!;
        addDiag(
          "error",
          orphan.openIdx,
          orphan.openIdx + 1,
          `未闭合的左括号 "${orphan.kind}"`,
          `Unclosed "${orphan.kind}"`
        );
      }

      const frame = stack.pop()!;
      const node: BracketNode = {
        kind: frame.kind,
        openIdx: frame.openIdx,
        closeIdx: i,
        topPipes: frame.topPipes,
        topColons: frame.topColons,
        topCommas: frame.topCommas,
        children: frame.children,
        role: frame.kind === "(" ? "emphasis_implicit" : "deemphasis",
        multiplier: frame.kind === "(" ? 1.1 : 1 / 1.1,
      };
      allBrackets.push(node);
      if (stack.length > 0) {
        stack[stack.length - 1].children.push(node);
      } else {
        rootBrackets.push(node);
      }
      i += 1;
      continue;
    }

    // 6. Top-level delimiters inside active bracket frame
    if (stack.length > 0) {
      const top = stack[stack.length - 1];
      if (ch === "|") top.topPipes.push(i);
      else if (ch === ":") top.topColons.push(i);
      else if (ch === ",") top.topCommas.push(i);
    }

    i += 1;
  }

  // Remaining unclosed open brackets on stack
  for (const orphan of stack) {
    addDiag(
      "error",
      orphan.openIdx,
      orphan.openIdx + 1,
      `未闭合的左括号 "${orphan.kind}"`,
      `Unclosed "${orphan.kind}"`
    );
  }

  // ==================== PASS 2: CLASSIFY BRACKET SEMANTICS ====================
  const isPosExcluded = (pos: number): boolean => {
    for (const c of comments) {
      if (pos >= c.start && pos < c.end) return true;
    }
    for (const a of angles) {
      if (pos >= a.start && pos < a.end) return true;
    }
    return false;
  };

  for (const node of allBrackets) {
    if (node.kind === "(") {
      if (node.topColons.length > 0) {
        const lastColon = node.topColons[node.topColons.length - 1];
        const hasChildAfterColon = node.children.some((c) => c.openIdx > lastColon);
        const hasCommaAfterColon = node.topCommas.some((c) => c > lastColon);
        const rawSuffix = text.slice(lastColon + 1, node.closeIdx);

        if (!hasChildAfterColon) {
          const validNum = VALID_FLOAT_RE.exec(rawSuffix);
          if (validNum) {
            node.role = "emphasis_explicit";
            node.multiplier = parseFloat(validNum[1]);
            node.weightColonIdx = lastColon;
          } else if (LOOSE_DOT_NUM_RE.test(rawSuffix)) {
            node.role = "emphasis_explicit";
            node.multiplier = 1.0;
            node.weightColonIdx = lastColon;
            addDiag(
              "error",
              lastColon,
              node.closeIdx,
              `无效的权重数值 ":${rawSuffix.trim()}"（小数点格式错误）`,
              `Invalid weight number ":${rawSuffix.trim()}"`
            );
          } else if (rawSuffix.trim() === "") {
            addDiag(
              "warning",
              lastColon,
              node.closeIdx + 1,
              '冒号后缺少权重数字（如 ":1.2"）',
              'Missing weight value after ":" (e.g. ":1.2")'
            );
          } else if (COMMA_DECIMAL_RE.test(rawSuffix)) {
            addDiag(
              "warning",
              lastColon,
              node.closeIdx,
              `权重数字 ":${rawSuffix.trim()}" 疑似把小数点误写成了逗号`,
              `Weight ":${rawSuffix.trim()}" appears to use a comma instead of a decimal point`
            );
          } else if (!hasCommaAfterColon && rawSuffix.trim().length <= 8 && !/\s/.test(rawSuffix.trim())) {
            // Look for typos like `(narrow waist:1.2a)` where user clearly meant a weight after a multi-char tag
            const beforeText = text.slice(node.openIdx + 1, lastColon).trim();
            if (beforeText.includes(" ") || /^[+-]?\d/.test(rawSuffix.trim())) {
              addDiag(
                "warning",
                lastColon,
                node.closeIdx,
                `":${rawSuffix.trim()}" 不是有效权重数值`,
                `":${rawSuffix.trim()}" is not a valid weight number`
              );
            }
          }
        }
      }

      // Check unescaped Danbooru disambiguation tag parentheses e.g. `free_style_(yohan1754)`
      if (
        node.role === "emphasis_implicit" &&
        node.openIdx > 0 &&
        !isPosExcluded(node.openIdx - 1) &&
        /[a-zA-Z0-9_]/.test(text[node.openIdx - 1]) &&
        !(node.openIdx >= 2 && text[node.openIdx - 2] === "\\") &&
        node.children.length === 0 &&
        node.topCommas.length === 0 &&
        node.closeIdx - node.openIdx <= 44
      ) {
        const inner = text.slice(node.openIdx + 1, node.closeIdx);
        if (inner.trim().length > 0 && !/[\n\r]/.test(inner)) {
          let tagStart = node.openIdx - 1;
          while (tagStart > 0 && /[a-zA-Z0-9_-]/.test(text[tagStart - 1])) {
            tagStart -= 1;
          }
          const fullTag = text.slice(tagStart, node.closeIdx + 1);
          const openIdx = node.openIdx;
          const closeIdx = node.closeIdx;
          unescapedTagParenFixes.push({ openIdx, closeIdx });
          addDiag(
            "warning",
            tagStart,
            node.closeIdx + 1,
            `疑似未转义的标签括号 "${fullTag}"（当前会按 1.1× 加权并吞掉括号，需写为 \\(...\\)）`,
            `Unescaped tag parentheses "${fullTag}" will be parsed as 1.1× weight instead of literal parentheses`,
            {
              fixKind: "escape_tag_parens",
              applyFix: (src: string) =>
                src.slice(0, openIdx) +
                "\\(" +
                src.slice(openIdx + 1, closeIdx) +
                "\\)" +
                src.slice(closeIdx + 1),
            }
          );
        }
      }

      // Check accidental massive group wrap e.g. `(shoes, short hair, ..., artist sign:1.3)`
      const effectiveTagCommas =
        node.weightColonIdx !== undefined
          ? node.topCommas.filter((c) => c < node.weightColonIdx!).length
          : node.topCommas.length;
      if (effectiveTagCommas >= 7 && Math.abs(node.multiplier - 1.0) > 1e-3) {
        addDiag(
          "warning",
          node.openIdx,
          node.openIdx + 1,
          `单个圆括号连带包裹了 ${effectiveTagCommas + 1} 个词（×${Number(
            node.multiplier.toFixed(2)
          )}），请确认是否漏写了右括号`,
          `Single weight group spans ${effectiveTagCommas + 1} comma-separated tags (×${Number(
            node.multiplier.toFixed(2)
          )}); check for a missing ")"`
        );
      }
    } else {
      // `node.kind === "["`
      if (node.topPipes.length > 0) {
        node.role = "alternate";
        node.multiplier = 1.0;
      } else if (node.topColons.length === 1 || node.topColons.length === 2) {
        const lastColon = node.topColons[node.topColons.length - 1];
        const hasChildAfterColon = node.children.some((c) => c.openIdx > lastColon);
        const rawWhen = text.slice(lastColon + 1, node.closeIdx);
        const numMatch = !hasChildAfterColon ? VALID_FLOAT_RE.exec(rawWhen) : null;
        if (numMatch) {
          const wVal = parseFloat(numMatch[1]);
          const isFlt = rawWhen.includes(".");
          node.role = "scheduled";
          node.multiplier = 1.0;
          node.whenColonIdx = lastColon;
          node.whenValue = wVal;
          node.whenIsFloat = isFlt;

          if (wVal < 0) {
            addDiag(
              "warning",
              lastColon + 1,
              node.closeIdx,
              `分步切换时机 (${rawWhen.trim()}) 不能为负数`,
              `Schedule threshold (${rawWhen.trim()}) cannot be negative`
            );
          } else if (!isFlt && !enableHr && wVal > steps) {
            addDiag(
              "warning",
              lastColon + 1,
              node.closeIdx,
              `分步切换步数 (${wVal}) 超过当前总步数 (${steps})，后半段不会生效`,
              `Schedule step (${wVal}) exceeds total steps (${steps}); second half will not run`
            );
          } else if (isFlt && wVal > (enableHr ? 2.0 : 1.0)) {
            addDiag(
              "warning",
              lastColon + 1,
              node.closeIdx,
              `分步切换比例 (${rawWhen.trim()}) 超出有效区间，后半段不会生效`,
              `Schedule ratio (${rawWhen.trim()}) exceeds active range`
            );
          }
        } else {
          node.role = "deemphasis";
          node.multiplier = 1 / 1.1;
          addDiag(
            "warning",
            lastColon,
            node.closeIdx + 1,
            "分步语法 [前:后:时机] 末尾不是有效数字，已退化为 0.91× 降权方括号",
            "Schedule [from:to:when] lacks a valid trailing number; falling back to 0.91× de-emphasis"
          );
        }
      } else {
        node.role = "deemphasis";
        node.multiplier = 1 / 1.1;
        if (node.topColons.length >= 3) {
          addDiag(
            "warning",
            node.openIdx,
            node.closeIdx + 1,
            "方括号内冒号超过 2 个，无法按 [前:后:时机] 分步语法解析",
            "More than 2 colons inside [ ]; cannot parse as [from:to:when] schedule"
          );
        }
      }
    }
  }

  // ==================== PASS 3: PER-CHAR ROLES, KEYWORDS & WEIGHTS ====================
  const charKind: HighlightSpanKind[] = new Array(n).fill("plain");
  const charWeight = new Float64Array(n).fill(1.0);
  const charDiag: Array<DiagnosticSeverity | undefined> = new Array(n).fill(undefined);
  const charActiveBracket = new Uint8Array(n);

  for (const c of comments) {
    for (let p = c.start; p < c.end; p++) charKind[p] = "comment";
  }

  for (const esc of escapes) {
    if (charKind[esc.slashIdx] === "plain") {
      charKind[esc.slashIdx] = "escape_slash";
      charKind[esc.charIdx] = "escaped_char";
    }
  }

  for (const a of angles) {
    for (let p = a.start; p < a.end; p++) charKind[p] = "lora_punct";
    if (
      a.validLora &&
      a.loraNameStart !== undefined &&
      a.loraNameEnd !== undefined &&
      a.loraWeightStart !== undefined &&
      a.loraWeightEnd !== undefined
    ) {
      for (let p = a.loraNameStart; p < a.loraNameEnd; p++) charKind[p] = "lora_name";
      for (let p = a.loraWeightStart; p < a.loraWeightEnd; p++) charKind[p] = "lora_weight";
    }
  }

  // Apply bracket punctuation kinds & multiply inner effective weights
  const applyBracketTree = (nodes: BracketNode[], inheritedWeight: number) => {
    for (const b of nodes) {
      const nextWeight = inheritedWeight * b.multiplier;
      if (b.kind === "(") {
        charKind[b.openIdx] = "punct_emphasis";
        charKind[b.closeIdx] = "punct_emphasis";
        const contentEnd = b.weightColonIdx !== undefined ? b.weightColonIdx : b.closeIdx;
        if (b.weightColonIdx !== undefined) {
          charKind[b.weightColonIdx] = "punct_emphasis";
          for (let p = b.weightColonIdx + 1; p < b.closeIdx; p++) {
            charKind[p] = "weight_value";
          }
        }
        for (let p = b.openIdx + 1; p < contentEnd; p++) {
          charWeight[p] = nextWeight;
        }
      } else if (b.role === "alternate") {
        charKind[b.openIdx] = "punct_schedule";
        charKind[b.closeIdx] = "punct_schedule";
        for (const pi of b.topPipes) charKind[pi] = "punct_schedule";
        for (let p = b.openIdx + 1; p < b.closeIdx; p++) {
          charWeight[p] = nextWeight;
        }
      } else if (b.role === "scheduled") {
        charKind[b.openIdx] = "punct_schedule";
        charKind[b.closeIdx] = "punct_schedule";
        for (const ci of b.topColons) charKind[ci] = "punct_schedule";
        const whenStart = (b.whenColonIdx ?? b.closeIdx) + 1;
        for (let p = whenStart; p < b.closeIdx; p++) {
          charKind[p] = "schedule_when";
        }
        for (let p = b.openIdx + 1; p < (b.whenColonIdx ?? b.closeIdx); p++) {
          charWeight[p] = nextWeight;
        }
      } else {
        // deemphasis `[...]`
        charKind[b.openIdx] = "punct_deemphasis";
        charKind[b.closeIdx] = "punct_deemphasis";
        for (let p = b.openIdx + 1; p < b.closeIdx; p++) {
          charWeight[p] = nextWeight;
        }
      }

      if (b.children.length > 0) {
        applyBracketTree(b.children, nextWeight);
      }
    }
  };
  applyBracketTree(rootBrackets, 1.0);

  // Also account for unclosed open brackets multiplying trailing weight in A1111
  for (const orphan of stack) {
    const mult = orphan.kind === "(" ? 1.1 : 1 / 1.1;
    charKind[orphan.openIdx] = orphan.kind === "(" ? "punct_emphasis" : "punct_deemphasis";
    for (let p = orphan.openIdx + 1; p < n; p++) {
      charWeight[p] *= mult;
    }
  }

  // Scan standalone `BREAK` and unsupported uppercase `AND` outside comments/LoRA/weights
  const breakRanges: Array<{ start: number; end: number }> = [];
  const wordRe = /\b(BREAK|AND)\b/g;
  let wm: RegExpExecArray | null;
  while ((wm = wordRe.exec(text)) !== null) {
    const wStart = wm.index;
    const wEnd = wStart + wm[0].length;
    if (charKind[wStart] !== "plain") continue;
    // Skip if preceded by escape slash
    if (wStart > 0 && charKind[wStart - 1] === "escape_slash") continue;

    if (wm[1] === "BREAK") {
      for (let p = wStart; p < wEnd; p++) {
        charKind[p] = "keyword_break";
        charWeight[p] = 1.0;
      }
      breakRanges.push({ start: wStart, end: wEnd });
    } else if (wm[1] === "AND") {
      addDiag(
        "warning",
        wStart,
        wEnd,
        '当前引擎不支持大写 "AND" 多分支混合语法，将作为普通单词处理（交替绘制可用 [A|B]）',
        'Uppercase "AND" composable diffusion is not supported and will be treated as plain word "and"'
      );
    }
  }

  // Flag extreme cumulative weights (> 1.8x) on plain content spans
  let ewStart = -1;
  let ewMax = 1.0;
  for (let p = 0; p <= n; p++) {
    const isOver =
      p < n &&
      (charKind[p] === "plain" || charKind[p] === "escaped_char") &&
      /\S/.test(text[p]) &&
      charWeight[p] > 1.805;
    if (isOver) {
      if (ewStart === -1) {
        ewStart = p;
        ewMax = charWeight[p];
      } else if (charWeight[p] > ewMax) {
        ewMax = charWeight[p];
      }
    } else if (ewStart !== -1) {
      addDiag(
        "warning",
        ewStart,
        p,
        `嵌套后等效权重高达 ${ewMax.toFixed(2)}×（超过 1.8× 极易过曝或结构崩坏）`,
        `Cumulative weight reaches ${ewMax.toFixed(2)}× (> 1.8× often causes severe artifacts)`
      );
      ewStart = -1;
    }
  }

  diagnostics.sort((a, b) => a.start - b.start || (a.severity === "error" ? -1 : 1));

  for (const d of diagnostics) {
    for (let p = d.start; p < d.end; p++) {
      if (charDiag[p] !== "error") {
        charDiag[p] = d.severity;
      }
    }
  }

  // Highlight matching bracket pair adjacent to cursor
  if (cursor !== null) {
    let matchedPair: BracketNode | null = null;
    for (const b of allBrackets) {
      if (
        cursor === b.openIdx ||
        cursor === b.openIdx + 1 ||
        cursor === b.closeIdx ||
        cursor === b.closeIdx + 1
      ) {
        if (
          !matchedPair ||
          b.closeIdx - b.openIdx < matchedPair.closeIdx - matchedPair.openIdx
        ) {
          matchedPair = b;
        }
      }
    }
    if (matchedPair) {
      charActiveBracket[matchedPair.openIdx] = 1;
      charActiveBracket[matchedPair.closeIdx] = 1;
    }
  }

  // ==================== PASS 4: COALESCE ZERO-DRIFT SPANS ====================
  const quantWeightBucket = (k: HighlightSpanKind, w: number): number => {
    if (k !== "plain" && k !== "escaped_char") return 1.0;
    return Math.round(w * 1000) / 1000;
  };

  const spans: PromptHighlightSpan[] = [];
  let sStart = 0;
  for (let p = 1; p <= n; p++) {
    const prevW = quantWeightBucket(charKind[sStart], charWeight[sStart]);
    const curW = p < n ? quantWeightBucket(charKind[p], charWeight[p]) : -1;
    const same =
      p < n &&
      charKind[p] === charKind[sStart] &&
      curW === prevW &&
      charDiag[p] === charDiag[sStart] &&
      charActiveBracket[p] === charActiveBracket[sStart];
    if (!same) {
      spans.push({
        start: sStart,
        end: p,
        text: text.slice(sStart, p),
        kind: charKind[sStart],
        weight: prevW,
        diagnostic: charDiag[sStart],
        activeBracketMatch: charActiveBracket[sStart] === 1,
      });
      sStart = p;
    }
  }

  // ==================== PASS 5: LIVE CURSOR INSPECTOR ====================
  let cursorInfo: PromptCursorInfo | null = null;
  if (cursor !== null) {
    cursorInfo = computeCursorInfo(
      text,
      cursor,
      comments,
      angles,
      escapes,
      breakRanges,
      rootBrackets,
      stack,
      steps
    );
  }

  return {
    spans,
    diagnostics,
    cursorInfo,
    unescapedTagParenFixes,
  };
}

function computeCursorInfo(
  text: string,
  cursor: number,
  comments: CommentRange[],
  angles: AngleNode[],
  escapes: EscapePair[],
  breakRanges: Array<{ start: number; end: number }>,
  rootBrackets: BracketNode[],
  unclosedStack: Array<{ kind: "(" | "["; openIdx: number }>,
  steps: number
): PromptCursorInfo | null {
  const n = text.length;
  if (n === 0) return null;

  const probe = cursor > 0 && (cursor === n || /[,)\]\s]/.test(text[cursor])) ? cursor - 1 : cursor;

  // 1. Inside comment?
  for (const c of comments) {
    if (probe >= c.start && probe < c.end) {
      return {
        tokenText: text.slice(c.start, Math.min(c.end, c.start + 26)).trim(),
        effectiveWeight: 1.0,
        weightFactors: [],
        specialContext: {
          kind: "comment",
          badgeZh: "行注释",
          badgeEn: "Comment",
          detailZh: "生图时自动忽略",
          detailEn: "Ignored during generation",
          hideWeight: true,
        },
      };
    }
  }

  // 2. Inside `<lora:...>` / angle tag?
  for (const a of angles) {
    if (cursor >= a.start && cursor <= a.end) {
      return {
        tokenText: a.loraName || text.slice(a.start, a.end),
        effectiveWeight: a.loraWeight ?? 1.0,
        weightFactors: [],
        specialContext: {
          kind: "lora",
          badgeZh: "LoRA 模型",
          badgeEn: "LoRA Tag",
          detailZh: a.validLora
            ? `${a.loraName} · 权重 ${a.loraWeight}×`
            : "检查 <lora:名称:权重> 格式",
          detailEn: a.validLora
            ? `${a.loraName} · weight ${a.loraWeight}×`
            : "Expected <lora:name:weight>",
          hideWeight: true,
        },
      };
    }
  }

  // 3. On `BREAK`?
  for (const br of breakRanges) {
    if (cursor >= br.start && cursor <= br.end) {
      return {
        tokenText: "BREAK",
        effectiveWeight: 1.0,
        weightFactors: [],
        specialContext: {
          kind: "break",
          badgeZh: "BREAK 分块",
          badgeEn: "BREAK Chunk",
          detailZh: "强制切入下一个 75-Token 分块",
          detailEn: "Forces new 75-token CLIP chunk",
          hideWeight: true,
        },
      };
    }
  }

  // 4. Collect enclosing bracket chain from outer -> inner at `cursor`
  const enclosing: BracketNode[] = [];
  const collectEnclosing = (nodes: BracketNode[]) => {
    for (const b of nodes) {
      // Include cursor right after '(' or right before ')' (and on '(' / ')')
      if (cursor >= b.openIdx && cursor <= b.closeIdx + 1) {
        if (
          (cursor > b.openIdx && cursor <= b.closeIdx) ||
          cursor === b.openIdx ||
          cursor === b.closeIdx + 1
        ) {
          // Prefer exact interior `[openIdx, closeIdx]` so adjacent `)(` doesn't grab previous closed bracket
          if (cursor >= b.openIdx && cursor <= b.closeIdx) {
            enclosing.push(b);
            collectEnclosing(b.children);
          }
        }
      }
    }
  };
  collectEnclosing(rootBrackets);

  const weightFactors: number[] = [];
  let effectiveWeight = 1.0;
  for (const b of enclosing) {
    if (Math.abs(b.multiplier - 1.0) > 1e-6) {
      // If cursor is on `:1.2)` suffix itself, it still represents this group's weight
      weightFactors.push(b.multiplier);
      effectiveWeight *= b.multiplier;
    }
  }
  for (const orphan of unclosedStack) {
    if (cursor > orphan.openIdx) {
      const m = orphan.kind === "(" ? 1.1 : 1 / 1.1;
      weightFactors.push(m);
      effectiveWeight *= m;
    }
  }

  // Extract clean local tag name around `probe`
  const delimSet = new Set([",", "|", "\n", "\r", "(", ")", "[", "]", "<", ">", "#"]);
  const escapeIndices = new Set<number>();
  for (const e of escapes) {
    escapeIndices.add(e.slashIdx);
    escapeIndices.add(e.charIdx);
  }

  let tokL = probe;
  while (tokL > 0) {
    const prev = tokL - 1;
    if (!escapeIndices.has(prev) && (delimSet.has(text[prev]) || text[prev] === ":")) {
      break;
    }
    tokL -= 1;
  }
  let tokR = probe;
  while (tokR < n) {
    if (!escapeIndices.has(tokR) && (delimSet.has(text[tokR]) || text[tokR] === ":")) {
      break;
    }
    tokR += 1;
  }

  let rawTok = text
    .slice(tokL, tokR)
    .replace(/\\([()[\]#\\])/g, "$1")
    .trim();
  if (rawTok.length > 28) {
    rawTok = rawTok.slice(0, 26) + "…";
  }

  // Determine innermost special syntax hint
  let specialContext: PromptSpecialContext | null = null;

  // Check if token contains an escaped paren e.g. `free_style_\(yohan1754\)`
  const touchesEscape = escapes.some(
    (e) =>
      (e.slashIdx >= tokL && e.charIdx <= tokR) ||
      cursor === e.slashIdx ||
      cursor === e.charIdx ||
      cursor === e.charIdx + 1
  );

  for (let idx = enclosing.length - 1; idx >= 0; idx--) {
    const b = enclosing[idx];
    if (b.role === "alternate") {
      const totalSlots = b.topPipes.length + 1;
      let slotIdx = 1;
      for (const pi of b.topPipes) {
        if (cursor > pi) slotIdx += 1;
      }
      specialContext = {
        kind: "alternate",
        badgeZh: `交替绘制 ${slotIdx}/${totalSlots}`,
        badgeEn: `Alternate ${slotIdx}/${totalSlots}`,
        detailZh: "每步按序轮换分支",
        detailEn: "Rotates each step",
      };
      break;
    }
    if (b.role === "scheduled") {
      const wVal = b.whenValue ?? 0.5;
      const isFlt = Boolean(b.whenIsFloat);
      const cutStep = isFlt
        ? wVal > 1.0
          ? Math.max(1, Math.floor((wVal - 1.0) * steps))
          : Math.min(steps, Math.max(1, Math.floor(wVal * steps)))
        : Math.min(steps, Math.max(1, Math.floor(wVal)));
      const pctLabel = isFlt
        ? wVal > 1.0
          ? `Hires ${Math.round((wVal - 1.0) * 100)}%`
          : `${Math.round(wVal * 100)}%（约第 ${cutStep} 步）`
        : `第 ${cutStep} 步`;
      const pctLabelEn = isFlt
        ? wVal > 1.0
          ? `Hires ${Math.round((wVal - 1.0) * 100)}%`
          : `${Math.round(wVal * 100)}% (~step ${cutStep})`
        : `step ${cutStep}`;

      if (b.topColons.length === 1) {
        const c0 = b.topColons[0];
        const inTarget = cursor <= c0;
        specialContext = {
          kind: "scheduled",
          badgeZh: "分步延迟加入",
          badgeEn: "Delayed Schedule",
          detailZh: inTarget ? `${pctLabel}后开始生效` : `切换阈值：${pctLabel}后激活`,
          detailEn: inTarget ? `Active after ${pctLabelEn}` : `Threshold: after ${pctLabelEn}`,
        };
      } else {
        const [c0, c1] = b.topColons;
        const afterText = text.slice(c0 + 1, c1).trim();
        if (cursor <= c0) {
          specialContext = {
            kind: "scheduled",
            badgeZh: afterText ? "分步切换·前段" : "分步提前结束",
            badgeEn: afterText ? "Schedule · Before" : "Early Stop Schedule",
            detailZh: `仅在 ${pctLabel}前生效`,
            detailEn: `Active until ${pctLabelEn}`,
          };
        } else if (cursor <= c1) {
          specialContext = {
            kind: "scheduled",
            badgeZh: "分步切换·后段",
            badgeEn: "Schedule · After",
            detailZh: `${pctLabel}后接替前段`,
            detailEn: `Active after ${pctLabelEn}`,
          };
        } else {
          specialContext = {
            kind: "scheduled",
            badgeZh: "分步切换时机",
            badgeEn: "Schedule Point",
            detailZh: `在 ${pctLabel}处切换`,
            detailEn: `Switches at ${pctLabelEn}`,
          };
        }
      }
      break;
    }
    if (b.role === "deemphasis") {
      const hasComma = b.topCommas.length > 0;
      specialContext = {
        kind: "deemphasis",
        badgeZh: "方括号降权",
        badgeEn: "De-emphasis [ ]",
        detailZh: hasComma ? "×0.91（注：交替绘制需用 |）" : undefined,
        detailEn: hasComma ? "×0.91 (use | to alternate)" : undefined,
      };
      break;
    }
  }

  if (!specialContext) {
    if (weightFactors.length >= 2) {
      const chain = formatFactorChain(weightFactors);
      specialContext = {
        kind: "emphasis",
        badgeZh: "多层嵌套权重",
        badgeEn: "Nested Weight",
        detailZh: chain,
        detailEn: chain,
      };
    } else if (touchesEscape) {
      specialContext = {
        kind: "escaped",
        badgeZh: "字面转义",
        badgeEn: "Escaped Literal",
        detailZh: "按原字符参与标签，不计括号权重",
        detailEn: "Literal character (no weight)",
      };
    } else if (weightFactors.length === 1) {
      specialContext = {
        kind: "emphasis",
        badgeZh: effectiveWeight >= 1.0 ? "圆括号加权" : "圆括号降权",
        badgeEn: effectiveWeight >= 1.0 ? "Weighted ( )" : "Down-weighted ( )",
      };
    }
  } else if (weightFactors.length >= 2 && !specialContext.detailZh) {
    const chain = formatFactorChain(weightFactors);
    specialContext.detailZh = chain;
    specialContext.detailEn = chain;
  }

  if (!rawTok && !specialContext && Math.abs(effectiveWeight - 1.0) < 1e-4) {
    return null;
  }

  return {
    tokenText: rawTok,
    effectiveWeight,
    weightFactors,
    specialContext,
  };
}
