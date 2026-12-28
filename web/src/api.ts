import type {
  BootstrapData,
  EngineStatus,
  GalleryResponse,
  GenerationResponse,
  Img2ImgState,
  ProgressState,
  QueueSnapshot,
  Txt2ImgState,
} from "./types";

async function jsonReq<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
  });
  if (!res.ok) {
    let detail = `${res.status} ${res.statusText}`;
    try {
      const err = await res.json();
      if (err?.detail) detail = String(err.detail);
    } catch {
      // ignore
    }
    throw new Error(detail);
  }
  return res.json() as Promise<T>;
}

function buildImg2ImgPayload(state: Img2ImgState) {
  return {
    mode: state.mode,
    init_image: state.init_image,
    init_path: state.init_path,
    mask_image: state.mode === "inpaint" ? state.mask_image : null,
    sketch_image: state.mode === "inpaint_sketch" ? state.sketch_image : null,
    sketch_alpha: state.sketch_alpha,
    sketch_inpaint_only: state.sketch_inpaint_only,
    mask_blur: state.mask_blur,
    inpaint_mask_invert: state.inpaint_mask_invert,
    inpainting_fill: state.inpainting_fill,
    inpaint_full_res: state.inpaint_full_res,
    inpaint_full_res_padding: state.inpaint_full_res_padding,
    inpaint_region_cache: state.inpaint_region_cache,
    resize_mode: state.resize_mode,
    prompt: state.prompt,
    negative_prompt: state.negative_prompt,
    steps: state.steps,
    sampler_name: state.sampler_name,
    scheduler: state.scheduler,
    cfg_scale: state.cfg_scale,
    cfg_rescale: state.cfg_rescale,
    denoising_strength: state.denoising_strength,
    seed: state.seed,
    subseed: state.subseed,
    subseed_strength: state.subseed_strength,
    width: state.width,
    height: state.height,
    batch_count: state.batch_count,
    batch_size: state.batch_size,
    clip_skip: state.clip_skip,
  };
}

export const studioApi = {
  bootstrap: () => jsonReq<BootstrapData>("/api/studio/bootstrap"),
  status: () => jsonReq<EngineStatus>("/api/studio/status"),
  progress: (since = 0, skipPreview = false, afterTask?: number) => {
    const qs = new URLSearchParams({
      since: String(since),
      skip_preview: skipPreview ? "true" : "false",
    });
    if (typeof afterTask === "number") {
      qs.set("after_task", String(afterTask));
    }
    return jsonReq<ProgressState>(`/api/studio/progress?${qs.toString()}`);
  },
  enqueueTxt2Img: (state: Txt2ImgState) =>
    jsonReq<{ task_id: number; position: number; queue: QueueSnapshot }>(
      "/api/studio/queue/enqueue",
      {
        method: "POST",
        body: JSON.stringify({ mode: "txt2img", txt2img: state }),
      }
    ),
  enqueueImg2Img: (state: Img2ImgState) =>
    jsonReq<{ task_id: number; position: number; queue: QueueSnapshot }>(
      "/api/studio/queue/enqueue",
      {
        method: "POST",
        body: JSON.stringify({
          mode: "img2img",
          img2img: buildImg2ImgPayload(state),
        }),
      }
    ),
  cancelQueue: (opts: { task_id?: number; clear_all?: boolean }) =>
    jsonReq<{ removed: number; queue: QueueSnapshot }>("/api/studio/queue/cancel", {
      method: "POST",
      body: JSON.stringify(opts),
    }),
  interrupt: () =>
    jsonReq<{ status: string; stop_after_current: boolean; interrupted: boolean }>(
      "/api/studio/interrupt",
      { method: "POST" }
    ),
  refresh: () =>
    jsonReq<{
      checkpoints: string[];
      vaes: string[];
      loras: string[];
      status: EngineStatus;
      options?: Record<string, any>;
    }>("/api/studio/refresh", { method: "POST" }),
  setPreset: (preset_id: string) =>
    jsonReq<{ status: EngineStatus; options: Record<string, any> }>("/api/studio/preset", {
      method: "POST",
      body: JSON.stringify({ preset_id }),
    }),
  updateOptions: (updates: Record<string, any>) =>
    jsonReq<{ status: EngineStatus; options: Record<string, any> }>("/api/studio/options", {
      method: "POST",
      body: JSON.stringify(updates),
    }),
  txt2img: (state: Txt2ImgState) =>
    jsonReq<GenerationResponse>("/api/studio/txt2img", {
      method: "POST",
      body: JSON.stringify(state),
    }),
  img2img: (state: Img2ImgState) =>
    jsonReq<GenerationResponse>("/api/studio/img2img", {
      method: "POST",
      body: JSON.stringify(buildImg2ImgPayload(state)),
    }),
  upscale: (payload: {
    image?: string | null;
    image_path?: string | null;
    scale_by: number;
    upscaler_1: string;
    upscaler_2: string;
    upscaler_2_visibility: number;
  }) =>
    jsonReq<{
      url: string;
      path: string;
      filename: string;
      src_width: number;
      src_height: number;
      width: number;
      height: number;
    }>("/api/studio/upscale", {
      method: "POST",
      body: JSON.stringify(payload),
    }),
  parseParams: (text: string) =>
    jsonReq<{ found: boolean; parsed: Record<string, any> }>("/api/studio/parse-params", {
      method: "POST",
      body: JSON.stringify({ text }),
    }),
  lastParams: (mode: "txt2img" | "img2img" = "txt2img") =>
    jsonReq<{
      found: boolean;
      filename: string;
      raw_infotext: string;
      parsed: Record<string, any>;
    }>(`/api/studio/last-params?mode=${encodeURIComponent(mode)}`),
  inspectPng: (image: string) =>
    jsonReq<{
      found: boolean;
      raw_infotext: string;
      parsed: Record<string, any>;
      width: number;
      height: number;
    }>("/api/studio/inspect-png", {
      method: "POST",
      body: JSON.stringify({ image }),
    }),
  gallery: (params: {
    source: string;
    q: string;
    sort: string;
    page: number;
    per_page: number;
  }) => {
    const qs = new URLSearchParams({
      source: params.source,
      q: params.q,
      sort: params.sort,
      page: String(params.page),
      per_page: String(params.per_page),
    });
    return jsonReq<GalleryResponse>(`/api/studio/gallery?${qs.toString()}`);
  },
  favoriteImage: (path: string) =>
    jsonReq<{ favorited: boolean; filename: string; message: string }>(
      "/api/studio/gallery/favorite",
      {
        method: "POST",
        body: JSON.stringify({ path }),
      }
    ),
  deleteImage: (path: string, also_delete_favorite?: boolean) =>
    jsonReq<{ message: string }>("/api/studio/gallery/delete", {
      method: "POST",
      body: JSON.stringify(
        also_delete_favorite === undefined ? { path } : { path, also_delete_favorite }
      ),
    }),
};
