import type { BootstrapData, Img2ImgState, Txt2ImgState } from "../types";

export function adjustPromptWeightOnTextarea(
  textarea: HTMLTextAreaElement,
  delta: number,
  onChange: (nextValue: string) => void
): void {
  const start = textarea.selectionStart;
  const end = textarea.selectionEnd;
  const text = textarea.value;
  if (start === undefined || end === undefined) return;

  let selStart = start;
  let selEnd = end;

  if (selStart === selEnd) {
    const delims = ",\n\r\t()[]";
    while (selStart > 0 && !delims.includes(text[selStart - 1])) selStart--;
    while (selEnd < text.length && !delims.includes(text[selEnd])) selEnd++;
    selStart += text.slice(selStart, selEnd).match(/^\s*/)?.[0]?.length || 0;
    selEnd -= text.slice(selStart, selEnd).match(/\s*$/)?.[0]?.length || 0;
    if (selStart >= selEnd) return;
  }

  let prefix = text.slice(0, selStart);
  const selected = text.slice(selStart, selEnd);
  let suffix = text.slice(selEnd);

  const wrappedMatch = selected.match(/^\((.+?)(?::([+-]?\d*(?:\.\d+)?))?\)$/);
  let inner = selected;
  let weight = 1.0;

  if (wrappedMatch) {
    inner = wrappedMatch[1];
    weight = wrappedMatch[2] !== undefined ? parseFloat(wrappedMatch[2]) : 1.1;
  } else if (prefix.endsWith("(") && suffix.startsWith(")")) {
    prefix = prefix.slice(0, -1);
    suffix = suffix.slice(1);
    weight = 1.1;
  } else {
    const afterColon = suffix.match(/^:([+-]?\d*(?:\.\d+)?)\)/);
    if (prefix.endsWith("(") && afterColon) {
      prefix = prefix.slice(0, -1);
      weight = parseFloat(afterColon[1]);
      suffix = suffix.slice(afterColon[0].length);
    }
  }

  weight = Math.round((weight + delta) * 100) / 100;
  const replacement = Math.abs(weight - 1.0) < 1e-4 ? inner : `(${inner}:${weight})`;
  const nextVal = prefix + replacement + suffix;
  onChange(nextVal);
  requestAnimationFrame(() => {
    textarea.focus();
    textarea.setSelectionRange(prefix.length, prefix.length + replacement.length);
  });
}

export function extractPngTextParameters(arrayBuf: ArrayBuffer): string {
  const u8 = new Uint8Array(arrayBuf);
  if (u8.length < 33) return "";
  if (u8[0] !== 0x89 || u8[1] !== 0x50 || u8[2] !== 0x4e || u8[3] !== 0x47) return "";
  const dv = new DataView(arrayBuf);
  let pos = 8;
  const latin1 = new TextDecoder("iso-8859-1");
  const utf8 = new TextDecoder("utf-8");
  while (pos + 8 <= u8.length) {
    const len = dv.getUint32(pos, false);
    const type = String.fromCharCode(u8[pos + 4], u8[pos + 5], u8[pos + 6], u8[pos + 7]);
    const start = pos + 8;
    const end = start + len;
    if (end > u8.length) break;
    if (type === "tEXt") {
      let nul = start;
      while (nul < end && u8[nul] !== 0) nul++;
      const key = latin1.decode(u8.subarray(start, nul));
      if (key === "parameters" || key === "Comment") {
        return latin1.decode(u8.subarray(nul + 1, end));
      }
    } else if (type === "iTXt") {
      let nul = start;
      while (nul < end && u8[nul] !== 0) nul++;
      const key = latin1.decode(u8.subarray(start, nul));
      if ((key === "parameters" || key === "Comment") && nul + 3 <= end && u8[nul + 1] === 0) {
        let p = nul + 3;
        while (p < end && u8[p] !== 0) p++;
        p++;
        while (p < end && u8[p] !== 0) p++;
        p++;
        if (p <= end) return utf8.decode(u8.subarray(p, end));
      }
    } else if (type === "IEND") {
      break;
    }
    pos = end + 4;
  }
  return "";
}

export function fileToDataUrl(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const r = new FileReader();
    r.onload = () => resolve(String(r.result || ""));
    r.onerror = () => reject(new Error("读取图片失败"));
    r.readAsDataURL(file);
  });
}

function matchChoice(val: unknown, choices?: string[]): string | undefined {
  if (val === undefined || val === null || !choices?.length) return undefined;
  const s = String(val).trim();
  if (choices.includes(s)) return s;
  const low = s.toLowerCase();
  const aliasMap: Record<string, string> = {
    "swinir v2": "SwinIR_4x.v2",
    "swinir 4x v2": "SwinIR_4x.v2",
    "swin2sr": "SwinIR_4x.v2",
    "swinir 4x": "SwinIR_4x",
    "ays": "Align Your Steps",
    "align_your_steps": "Align Your Steps",
    "gits": "GITS",
    "unipc": "UniPC",
    "uni_pc": "UniPC",
    "uni_pc_bh2": "UniPC",
  };
  const aliased = aliasMap[low];
  if (aliased && choices.includes(aliased)) return aliased;
  return choices.find((c) => c.toLowerCase() === low);
}

export function applyParsedToTxt2Img(
  d: Record<string, any>,
  prev: Txt2ImgState,
  boot: BootstrapData | null,
  opts?: { includeSeed?: boolean }
): Txt2ImgState {
  const includeSeed = opts?.includeSeed !== false;
  const next = { ...prev };
  if ("Prompt" in d && (d.Prompt !== "" || "Steps" in d || "Negative prompt" in d)) {
    next.prompt = String(d.Prompt ?? "");
  }
  if ("Negative prompt" in d || "Steps" in d) {
    next.negative_prompt = String(d["Negative prompt"] ?? "");
  }
  if (typeof d.Steps === "number") next.steps = d.Steps;
  const samp = matchChoice(d.Sampler, boot?.samplers);
  if (samp) next.sampler_name = samp;
  const sched = matchChoice(d["Schedule type"], boot?.schedulers);
  if (sched) next.scheduler = sched;
  else if (samp && !("Schedule type" in d)) next.scheduler = "Automatic";
  if (typeof d["CFG scale"] === "number") next.cfg_scale = d["CFG scale"];
  if (typeof d["CFG rescale"] === "number") next.cfg_rescale = d["CFG rescale"];
  else if ("Steps" in d) next.cfg_rescale = 0;
  if (includeSeed && typeof d.Seed === "number") next.seed = d.Seed;
  if (typeof d["Size-1"] === "number") next.width = d["Size-1"];
  if (typeof d["Size-2"] === "number") next.height = d["Size-2"];
  if (typeof d["Clip skip"] === "number") next.clip_skip = d["Clip skip"];

  const hasHr = "Hires upscale" in d || "Hires resize-1" in d || "Hires upscaler" in d;
  if ("Steps" in d || hasHr) next.enable_hr = hasHr;
  const hrUp = matchChoice(d["Hires upscaler"], boot?.upscalers);
  if (hrUp) next.hr_upscaler = hrUp;
  if (typeof d["Hires steps"] === "number") next.hr_second_pass_steps = d["Hires steps"];
  if (typeof d["Denoising strength"] === "number") next.denoising_strength = d["Denoising strength"];
  if (typeof d["Hires upscale"] === "number") next.hr_scale = d["Hires upscale"];
  if (typeof d["Hires resize-1"] === "number") next.hr_resize_x = d["Hires resize-1"];
  if (typeof d["Hires resize-2"] === "number") next.hr_resize_y = d["Hires resize-2"];
  return next;
}

export function snapTo8(n: number): number {
  return Math.min(8192, Math.max(64, Math.round(n / 8) * 8));
}

export function looksLikeGenerationParams(text: string): boolean {
  if (!text || text.length < 10) return false;
  if (/(?:^|\n|\s)Negative prompt:\s*/i.test(text)) return true;
  if (/(?:^|\n|\s)Steps:\s*\d+\b/i.test(text)) return true;
  let hits = 0;
  for (const re of [
    /\bSampler:\s*\S/i,
    /\bCFG scale:\s*[\d.]/i,
    /\bSeed:\s*-?\d/i,
    /\bSize:\s*\d+x\d+/i,
    /\bModel(?: hash)?:\s*\S/i,
  ]) {
    if (re.test(text)) hits += 1;
  }
  return hits >= 2;
}

export function applyParsedToImg2Img(
  d: Record<string, any>,
  prev: Img2ImgState,
  boot: BootstrapData | null,
  opts?: { includeSeed?: boolean; preserveSize?: boolean }
): Img2ImgState {
  const includeSeed = opts?.includeSeed !== false;
  const preserveSize = opts?.preserveSize === true;
  const next = { ...prev };
  if ("Prompt" in d && (d.Prompt !== "" || "Steps" in d || "Negative prompt" in d)) {
    next.prompt = String(d.Prompt ?? "");
  }
  if ("Negative prompt" in d || "Steps" in d) {
    next.negative_prompt = String(d["Negative prompt"] ?? "");
  }
  if (typeof d.Steps === "number") next.steps = d.Steps;
  const samp = matchChoice(d.Sampler, boot?.samplers);
  if (samp) next.sampler_name = samp;
  const sched = matchChoice(d["Schedule type"], boot?.schedulers);
  if (sched) next.scheduler = sched;
  if (typeof d["CFG scale"] === "number") next.cfg_scale = d["CFG scale"];
  if (typeof d["CFG rescale"] === "number") next.cfg_rescale = d["CFG rescale"];
  else if ("Steps" in d) next.cfg_rescale = 0;
  if (typeof d["Denoising strength"] === "number") next.denoising_strength = d["Denoising strength"];
  if (includeSeed && typeof d.Seed === "number") next.seed = d.Seed;
  if (!preserveSize) {
    let w = typeof d["Size-1"] === "number" ? d["Size-1"] : undefined;
    let h = typeof d["Size-2"] === "number" ? d["Size-2"] : undefined;
    if (typeof d["Hires resize-1"] === "number" && d["Hires resize-1"] > 0) {
      w = d["Hires resize-1"];
    } else if (w && typeof d["Hires upscale"] === "number" && d["Hires upscale"] > 1) {
      w = snapTo8(w * d["Hires upscale"]);
    }
    if (typeof d["Hires resize-2"] === "number" && d["Hires resize-2"] > 0) {
      h = d["Hires resize-2"];
    } else if (h && typeof d["Hires upscale"] === "number" && d["Hires upscale"] > 1) {
      h = snapTo8(h * d["Hires upscale"]);
    }
    if (typeof w === "number") next.width = snapTo8(w);
    if (typeof h === "number") next.height = snapTo8(h);
  }
  if (typeof d["Clip skip"] === "number") next.clip_skip = d["Clip skip"];
  return next;
}
