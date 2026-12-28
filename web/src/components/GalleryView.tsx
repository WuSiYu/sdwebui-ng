import React, { useCallback, useEffect, useRef, useState } from "react";
import {
  ArrowUpRight,
  Check,
  ChevronLeft,
  ChevronRight,
  Copy,
  Image as ImageIcon,
  Maximize2,
  Paintbrush,
  RefreshCw,
  Search,
  Star,
  Trash2,
  X,
} from "lucide-react";
import { studioApi } from "../api";
import { useI18n } from "../i18n";
import type { GalleryItem } from "../types";
import type { LightboxItemMeta } from "./Lightbox";

interface GalleryViewProps {
  sources: string[];
  onOpenLightbox: (
    urls: string[],
    index: number,
    onIndexChange?: (idx: number) => void,
    items?: LightboxItemMeta[],
    onToggleFavorite?: (idx: number) => Promise<boolean | undefined>
  ) => void;
  onSendToTxt2Img: (item: GalleryItem) => void;
  onSendToImg2Img: (item: GalleryItem) => void;
  onSendToInpaint: (item: GalleryItem) => void;
  onSendToUpscale: (item: GalleryItem) => void;
  onFavoriteToggled?: (filename: string, favorited: boolean) => void;
  onToast: (msg: string) => void;
}

function formatGallerySourceLabel(
  src: string,
  t: (zh: string, en: string) => string
): string {
  switch (src) {
    case "New: All":
      return t("所有", "All");
    case "New: txt2img":
      return t("文生图", "txt2img");
    case "New: img2img":
      return t("图生图 · 重绘", "img2img · Inpaint");
    case "New: Extras":
      return t("超分放大", "Upscale");
    case "New: Favorites":
    case "New: Favorites ⭐":
      return t("收藏", "Favorites");
    case "Legacy A1111: All":
      return t("旧：所有", "Legacy: All");
    case "Legacy A1111: txt2img":
      return t("旧：文生图", "Legacy: txt2img");
    case "Legacy A1111: img2img":
      return t("旧：图生图 · 重绘", "Legacy: img2img · Inpaint");
    default:
      if (src.startsWith("New: ")) return src.slice(5);
      if (src.startsWith("Legacy A1111: ")) {
        const rest = src.slice("Legacy A1111: ".length);
        return t(`旧：${rest}`, `Legacy: ${rest}`);
      }
      return src;
  }
}

export const GalleryView: React.FC<GalleryViewProps> = ({
  sources,
  onOpenLightbox,
  onSendToTxt2Img,
  onSendToImg2Img,
  onSendToInpaint,
  onSendToUpscale,
  onFavoriteToggled,
  onToast,
}) => {
  const { t } = useI18n();
  const [source, setSource] = useState("New: txt2img");
  const [query, setQuery] = useState("");
  const [committedQuery, setCommittedQuery] = useState("");
  const [sort, setSort] = useState("Newest First");
  const [page, setPage] = useState(1);
  const [perPage, setPerPage] = useState(48);

  const [items, setItems] = useState<GalleryItem[]>([]);
  const [totalPages, setTotalPages] = useState(1);
  const [summary, setSummary] = useState("");
  const [loading, setLoading] = useState(false);
  const [selectedIdx, setSelectedIdx] = useState<number | null>(null);
  const [confirmDeleteItem, setConfirmDeleteItem] = useState<GalleryItem | null>(null);
  const [alsoDeleteFav, setAlsoDeleteFav] = useState(false);
  const [deleting, setDeleting] = useState(false);
  const [copied, setCopied] = useState(false);
  const [hoverZone, setHoverZone] = useState<"left" | "middle" | "right">("middle");
  const swipeRef = useRef<{ x: number; y: number; swiped: boolean } | null>(null);
  const downRef = useRef<{ x: number; y: number } | null>(null);
  const gridScrollRef = useRef<HTMLDivElement | null>(null);
  const detailStripRef = useRef<HTMLDivElement | null>(null);

  const stepSelected = useCallback(
    (delta: number) => {
      if (items.length <= 1) return;
      setSelectedIdx((prev) => {
        if (prev === null) return 0;
        return (prev + delta + items.length) % items.length;
      });
    },
    [items.length]
  );

  useEffect(() => {
    if (!confirmDeleteItem) return;
    setAlsoDeleteFav(false);
    const onEsc = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        setConfirmDeleteItem(null);
      }
    };
    window.addEventListener("keydown", onEsc);
    return () => window.removeEventListener("keydown", onEsc);
  }, [confirmDeleteItem]);

  useEffect(() => {
    if (selectedIdx === null || items.length <= 1 || confirmDeleteItem) return;
    const onKey = (e: KeyboardEvent) => {
      const tag = (e.target as HTMLElement | null)?.tagName;
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT") return;
      // Yield to fullscreen Lightbox if open
      if (document.querySelector(".z-\\[100\\]")) return;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        stepSelected(-1);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        stepSelected(1);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [selectedIdx, items.length, stepSelected, confirmDeleteItem]);

  // Auto-scroll both the main grid and the detail horizontal filmstrip when flipping left/right
  useEffect(() => {
    if (selectedIdx === null) return;
    const strip = detailStripRef.current;
    if (strip) {
      const btn = strip.querySelector<HTMLElement>('[data-active="true"]');
      if (btn) {
        const pad = 16;
        const left = btn.offsetLeft;
        const right = left + btn.offsetWidth;
        if (left - pad < strip.scrollLeft) {
          strip.scrollTo({ left: Math.max(0, left - pad), behavior: "smooth" });
        } else if (right + pad > strip.scrollLeft + strip.clientWidth) {
          strip.scrollTo({
            left: Math.min(
              Math.max(0, strip.scrollWidth - strip.clientWidth),
              right + pad - strip.clientWidth
            ),
            behavior: "smooth",
          });
        }
      }
    }
    const grid = gridScrollRef.current;
    if (grid) {
      const card = grid.querySelector<HTMLElement>('[data-active="true"]');
      if (card) {
        const pad = 20;
        const top = card.offsetTop;
        const bottom = top + card.offsetHeight;
        if (top - pad < grid.scrollTop) {
          grid.scrollTo({ top: Math.max(0, top - pad), behavior: "smooth" });
        } else if (bottom + pad > grid.scrollTop + grid.clientHeight) {
          grid.scrollTo({
            top: Math.min(
              Math.max(0, grid.scrollWidth ? grid.scrollHeight - grid.clientHeight : 0),
              bottom + pad - grid.clientHeight
            ),
            behavior: "smooth",
          });
        }
      }
    }
  }, [selectedIdx, items.length]);

  const fetchPage = useCallback(async () => {
    setLoading(true);
    try {
      const res = await studioApi.gallery({
        source,
        q: committedQuery,
        sort,
        page,
        per_page: perPage,
      });
      setItems(res.items);
      setTotalPages(res.total_pages);
      setSummary(res.summary);
      if (res.items.length > 0 && window.innerWidth >= 1024) {
        setSelectedIdx((prev) =>
          prev !== null && prev < res.items.length ? prev : 0
        );
      } else {
        setSelectedIdx(null);
      }
    } catch (err: any) {
      onToast(err?.message || t("加载图库失败", "Failed to load gallery"));
    } finally {
      setLoading(false);
    }
  }, [committedQuery, onToast, page, perPage, sort, source]);

  useEffect(() => {
    fetchPage();
  }, [fetchPage]);

  const selected = selectedIdx !== null ? items[selectedIdx] || null : null;
  const allUrls = items.map((it) => it.url);
  const isFavSource = source === "New: Favorites" || source === "New: Favorites ⭐";
  const itemsRef = useRef<GalleryItem[]>(items);
  itemsRef.current = items;

  const openGalleryLightbox = (startIdx: number) => {
    const metaList: LightboxItemMeta[] = items.map((it) => ({
      url: it.url,
      path: it.path,
      filename: it.filename,
      is_favorite: it.is_favorite,
    }));
    onOpenLightbox(
      allUrls,
      startIdx,
      (nextIdx) => setSelectedIdx(nextIdx),
      metaList,
      async (idx: number) => {
        const target = itemsRef.current[idx];
        if (!target?.path) return undefined;
        try {
          const res = await studioApi.favoriteImage(target.path);
          onFavoriteToggled?.(res.filename, res.favorited);
          setItems((prev) =>
            prev.map((it) =>
              it.filename === res.filename ? { ...it, is_favorite: res.favorited } : it
            )
          );
          onToast(
            res.favorited
              ? t(`已收藏 ${res.filename}`, `Saved to Favorites: ${res.filename}`)
              : t(`已取消收藏 ${res.filename}`, `Removed from Favorites: ${res.filename}`)
          );
          return res.favorited;
        } catch (err: any) {
          onToast(err?.message || t("收藏操作失败", "Favorite toggle failed"));
          return undefined;
        }
      }
    );
  };

  const executeConfirmedDelete = async () => {
    if (!confirmDeleteItem || deleting) return;
    const target = confirmDeleteItem;
    const isTargetInFavDir = target.path.replace(/\\/g, "/").includes("/favorites/");
    const shouldRemoveFav = target.is_favorite && !isTargetInFavDir ? alsoDeleteFav : false;
    setDeleting(true);
    try {
      const res = await studioApi.deleteImage(target.path, shouldRemoveFav);
      if (isTargetInFavDir || shouldRemoveFav) {
        onFavoriteToggled?.(target.filename, false);
      }
      setConfirmDeleteItem(null);
      onToast(res.message);
      fetchPage();
    } catch (err: any) {
      onToast(err?.message || t("删除失败", "Failed to delete image"));
    } finally {
      setDeleting(false);
    }
  };

  const handleFav = async (item: GalleryItem) => {
    try {
      const res = await studioApi.favoriteImage(item.path);
      onFavoriteToggled?.(res.filename, res.favorited);
      const isFavSource = source === "New: Favorites" || source === "New: Favorites ⭐";
      if (!res.favorited && isFavSource) {
        setItems((prev) => {
          const next = prev.filter((it) => it.filename !== res.filename);
          setSelectedIdx((curIdx) => {
            if (curIdx === null) return null;
            if (next.length === 0) return null;
            return Math.min(curIdx, next.length - 1);
          });
          return next;
        });
      } else {
        setItems((prev) =>
          prev.map((it) =>
            it.filename === res.filename ? { ...it, is_favorite: res.favorited } : it
          )
        );
      }
      onToast(
        res.favorited
          ? t(`已收藏 ${res.filename}`, `Saved to Favorites: ${res.filename}`)
          : t(`已取消收藏 ${res.filename}`, `Removed from Favorites: ${res.filename}`)
      );
    } catch (err: any) {
      onToast(err?.message || t("收藏操作失败", "Favorite toggle failed"));
    }
  };

  return (
    <div className="relative h-full flex flex-col min-h-0">
      {/* Delete Confirmation Dialog */}
      {confirmDeleteItem && (
        <div
          className="fixed inset-0 z-[95] flex items-center justify-center p-4 bg-black/45 backdrop-blur-2xs"
          onClick={() => !deleting && setConfirmDeleteItem(null)}
        >
          <div
            onClick={(e) => e.stopPropagation()}
            className="w-full max-w-sm rounded-2xl bg-white dark:bg-[#181c26] border border-[#e5e8ef] dark:border-[#2a3142] shadow-2xl p-4 space-y-3.5 text-xs"
          >
            <div className="flex items-start gap-3">
              <img
                src={confirmDeleteItem.thumb_url}
                alt=""
                className="w-14 h-18 rounded-lg object-cover border border-gray-200 dark:border-white/10 flex-shrink-0 bg-gray-100 dark:bg-[#10131a]"
              />
              <div className="min-w-0 space-y-1">
                <h4 className="text-sm font-semibold text-gray-900 dark:text-white">
                  {t("确认删除图片？", "Delete this image?")}
                </h4>
                <p className="font-mono text-[11px] text-gray-500 dark:text-gray-400 break-all">
                  {confirmDeleteItem.filename}
                </p>
                <p className="text-gray-500 dark:text-gray-400 leading-relaxed">
                  {t(
                    "删除后无法从页面恢复，确定继续吗？",
                    "This file will be permanently deleted from disk."
                  )}
                </p>
              </div>
            </div>
            {confirmDeleteItem.is_favorite &&
              !confirmDeleteItem.path.replace(/\\/g, "/").includes("/favorites/") && (
                <label className="flex items-center gap-2 px-3 py-2 rounded-xl bg-amber-50/75 dark:bg-amber-500/10 border border-amber-200/80 dark:border-amber-500/25 text-amber-900 dark:text-amber-200 cursor-pointer select-none">
                  <input
                    type="checkbox"
                    checked={alsoDeleteFav}
                    disabled={deleting}
                    onChange={(e) => setAlsoDeleteFav(e.target.checked)}
                    className="rounded accent-[#1a73e8] flex-shrink-0"
                  />
                  <span>
                    {t("连带删除收藏中的图片", "Also delete copy in Favorites")}
                  </span>
                </label>
              )}
            <div className="flex items-center justify-end gap-2 pt-1">
              <button
                type="button"
                disabled={deleting}
                onClick={() => setConfirmDeleteItem(null)}
                className="h-8 px-3.5 rounded-lg border border-gray-200 dark:border-white/12 hover:bg-gray-100 dark:hover:bg-white/8 font-medium text-gray-700 dark:text-gray-200 cursor-pointer"
              >
                {t("取消", "Cancel")}
              </button>
              <button
                type="button"
                disabled={deleting}
                onClick={executeConfirmedDelete}
                className="h-8 px-3.5 rounded-lg bg-red-600 hover:bg-red-700 text-white font-semibold shadow-2xs cursor-pointer disabled:opacity-60"
              >
                {deleting ? t("删除中...", "Deleting...") : t("确认删除", "Delete")}
              </button>
            </div>
          </div>
        </div>
      )}
      {/* Top Filter & Pagination Bar */}
      <div className="flex-shrink-0 pb-3 border-b border-[#eef0f4] dark:border-white/8 space-y-2.5">
        {/* Source Selector Pills */}
        <div className="flex items-center gap-1.5 overflow-x-auto pb-0.5">
          {(sources.length ? sources : ["New: All", "New: txt2img"]).map((src) => (
            <button
              key={src}
              type="button"
              onClick={() => {
                setSource(src);
                setPage(1);
              }}
              className={`flex-shrink-0 h-7.5 px-3 rounded-full text-xs font-medium transition cursor-pointer ${
                source === src
                  ? "bg-[#eef3fe] dark:bg-blue-500/20 text-[#1967d2] dark:text-blue-300 font-semibold"
                  : "bg-[#f5f6f9] dark:bg-white/6 text-gray-600 dark:text-gray-400 hover:bg-gray-200/70"
              }`}
            >
              {formatGallerySourceLabel(src, t)}
            </button>
          ))}
        </div>

        {/* Search + Sort + Pagination Controls */}
        <div className="flex flex-wrap items-center gap-2">
          <form
            onSubmit={(e) => {
              e.preventDefault();
              setPage(1);
              setCommittedQuery(query);
            }}
            className="relative flex-1 min-w-[180px]"
          >
            <Search className="w-3.5 h-3.5 text-gray-400 absolute left-3 top-1/2 -translate-y-1/2" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder={t(
                "搜索提示词、Seed 或文件名...",
                "Search prompt, Seed, or filename..."
              )}
              className="w-full h-8.5 pl-8.5 pr-3 rounded-xl bg-[#f7f8fa] dark:bg-[#181b24] border border-[#e5e7ed] dark:border-[#262c3b] text-xs outline-none focus:border-[#1a73e8] focus:bg-white dark:focus:bg-[#141720]"
            />
          </form>

          <select
            value={sort}
            onChange={(e) => {
              setSort(e.target.value);
              setPage(1);
            }}
            className="h-8.5 px-2.5 rounded-xl bg-[#f7f8fa] dark:bg-[#181b24] border border-[#e5e7ed] dark:border-[#262c3b] text-xs outline-none"
          >
            <option value="Newest First">{t("最新优先", "Newest First")}</option>
            <option value="Oldest First">{t("最早优先", "Oldest First")}</option>
            <option value="Filename A-Z">{t("文件名 A-Z", "Filename A-Z")}</option>
          </select>

          <select
            value={perPage}
            onChange={(e) => {
              setPerPage(Number(e.target.value));
              setPage(1);
            }}
            className="h-8.5 px-2.5 rounded-xl bg-[#f7f8fa] dark:bg-[#181b24] border border-[#e5e7ed] dark:border-[#262c3b] text-xs outline-none"
          >
            {[24, 48, 96, 192].map((n) => (
              <option key={n} value={n}>
                {n} {t("张/页", "/ page")}
              </option>
            ))}
          </select>

          <div className="flex items-center gap-1">
            <button
              type="button"
              disabled={page <= 1}
              onClick={() => setPage((p) => Math.max(1, p - 1))}
              className="w-8.5 h-8.5 rounded-xl border border-[#e5e7ed] dark:border-[#262c3b] bg-white dark:bg-[#181b24] disabled:opacity-40 flex items-center justify-center hover:bg-gray-50"
            >
              <ChevronLeft className="w-4 h-4" />
            </button>
            <span className="px-2 text-xs font-mono text-gray-600 dark:text-gray-300">
              {page} / {totalPages}
            </span>
            <button
              type="button"
              disabled={page >= totalPages}
              onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
              className="w-8.5 h-8.5 rounded-xl border border-[#e5e7ed] dark:border-[#262c3b] bg-white dark:bg-[#181b24] disabled:opacity-40 flex items-center justify-center hover:bg-gray-50"
            >
              <ChevronRight className="w-4 h-4" />
            </button>
            <button
              type="button"
              onClick={fetchPage}
              className="w-8.5 h-8.5 rounded-xl border border-[#e5e7ed] dark:border-[#262c3b] bg-white dark:bg-[#181b24] flex items-center justify-center hover:bg-gray-50 cursor-pointer"
              title={t("刷新图库", "Refresh gallery")}
            >
              <RefreshCw className={`w-3.5 h-3.5 ${loading ? "animate-spin" : ""}`} />
            </button>
          </div>
        </div>
      </div>

      {/* Main Split Body: Native Smooth-Scrolling Grid + Inspector Drawer */}
      <div className="flex-1 min-h-0 flex gap-4 pt-3 overflow-hidden">
        {/* Scrollable Auto-Wrapping Responsive Grid */}
        <div ref={gridScrollRef} className="relative flex-1 min-h-0 overflow-y-auto overscroll-contain pr-1 pb-10">
          {items.length === 0 ? (
            <div className="h-64 flex items-center justify-center text-xs text-gray-400">
              {loading
                ? t("正在读取图库...", "Loading gallery...")
                : t("当前筛选条件下暂无图片", "No images match current filter")}
            </div>
          ) : (
            <>
              <div className="grid grid-cols-[repeat(auto-fill,minmax(108px,1fr))] sm:grid-cols-[repeat(auto-fill,minmax(152px,1fr))] gap-2.5">
                {items.map((it, idx) => {
                  const active = idx === selectedIdx;
                  return (
                    <button
                      key={it.path}
                      type="button"
                      data-active={active ? "true" : undefined}
                      onClick={() => setSelectedIdx(idx)}
                      onDoubleClick={() => openGalleryLightbox(idx)}
                      className={`group relative aspect-[2/3] rounded-xl overflow-hidden bg-[#f7f8fa] dark:bg-[#161922] border text-left transition ${
                        active
                          ? "border-2 border-[#1a73e8] dark:border-blue-400 shadow-sm"
                          : "border-[#e6e8ee] dark:border-[#242936] hover:border-gray-300 dark:hover:border-white/20"
                      }`}
                    >
                      <img
                        src={it.thumb_url}
                        alt={it.filename}
                        loading="lazy"
                        className="w-full h-full object-contain"
                      />
                      {it.is_favorite && (
                        <span className="absolute top-1.5 right-1.5 w-5 h-5 rounded-full bg-black/50 backdrop-blur-2xs flex items-center justify-center pointer-events-none">
                          <Star className="w-3 h-3 fill-amber-400 text-amber-400" />
                        </span>
                      )}
                      <div className="absolute inset-x-0 bottom-0 bg-gradient-to-t from-black/65 via-black/25 to-transparent p-1.5 opacity-0 group-hover:opacity-100 transition-opacity">
                        <p className="text-[10px] font-mono text-white truncate">
                          {it.parsed?.Seed ? `Seed ${it.parsed.Seed}` : it.filename}
                        </p>
                      </div>
                    </button>
                  );
                })}
              </div>

              {/* Bottom Pagination Bar for Long Pages */}
              <div className="mt-6 flex items-center justify-between text-xs text-gray-400">
                <span>
                  {summary.replace(`(${source})`, `(${formatGallerySourceLabel(source, t)})`)}
                </span>
                {totalPages > 1 && (
                  <div className="flex items-center gap-1.5">
                    <button
                      type="button"
                      disabled={page <= 1}
                      onClick={() => setPage((p) => Math.max(1, p - 1))}
                      className="px-3 py-1.5 rounded-lg border border-gray-200 dark:border-white/10 disabled:opacity-40 cursor-pointer"
                    >
                      {t("上一页", "Previous")}
                    </button>
                    <button
                      type="button"
                      disabled={page >= totalPages}
                      onClick={() => setPage((p) => Math.min(totalPages, p + 1))}
                      className="px-3 py-1.5 rounded-lg border border-gray-200 dark:border-white/10 disabled:opacity-40 cursor-pointer"
                    >
                      {t("下一页", "Next")}
                    </button>
                  </div>
                )}
              </div>
            </>
          )}
        </div>

        {/* Inspector Drawer (Contained inside Gallery workspace so it never covers Left Sidebar; pinned header + subtle shadow) */}
        {selected && selectedIdx !== null && (
          <div className="absolute inset-1 sm:inset-2 z-30 lg:static lg:inset-auto lg:w-[390px] xl:w-[430px] flex-shrink-0 rounded-2xl bg-white dark:bg-[#151821] border border-[#e3e6ee] dark:border-[#252a38] shadow-[0_12px_36px_rgba(15,23,42,0.12),0_2px_8px_rgba(15,23,42,0.05)] lg:shadow-[0_6px_24px_rgba(15,23,42,0.07),0_1px_4px_rgba(15,23,42,0.04)] dark:shadow-[0_12px_36px_rgba(0,0,0,0.45)] overflow-hidden flex flex-col">
            {/* Pinned Top Bar (Never scrolls away!) */}
            <div className="flex-shrink-0 px-3.5 py-2.5 border-b border-[#eef0f4] dark:border-white/8 bg-white/95 dark:bg-[#151821]/95 backdrop-blur-md flex items-center justify-between gap-2">
              <div className="min-w-0 flex items-center gap-1.5">
                {items.length > 1 && (
                  <span className="flex-shrink-0 rounded-md bg-[#eef3fe] dark:bg-blue-500/15 px-1.5 py-0.5 text-[11px] font-mono font-semibold text-[#1967d2] dark:text-blue-300">
                    {selectedIdx + 1}/{items.length}
                  </span>
                )}
                <span className="text-xs font-semibold text-gray-700 dark:text-gray-200 truncate">
                  {selected.filename} ({selected.size_kb} KB)
                </span>
              </div>
              <div className="flex items-center gap-1 flex-shrink-0">
                {items.length > 1 && (
                  <>
                    <button
                      type="button"
                      onClick={() => stepSelected(-1)}
                      title={t("上一张", "Previous")}
                      className="w-7 h-7 rounded-lg hover:bg-gray-100 dark:hover:bg-white/8 flex items-center justify-center text-gray-500 cursor-pointer"
                    >
                      <ChevronLeft className="w-4 h-4" />
                    </button>
                    <button
                      type="button"
                      onClick={() => stepSelected(1)}
                      title={t("下一张", "Next")}
                      className="w-7 h-7 rounded-lg hover:bg-gray-100 dark:hover:bg-white/8 flex items-center justify-center text-gray-500 cursor-pointer"
                    >
                      <ChevronRight className="w-4 h-4" />
                    </button>
                  </>
                )}
                <button
                  type="button"
                  onClick={() => setSelectedIdx(null)}
                  title={t("关闭", "Close")}
                  className="w-7 h-7 rounded-lg hover:bg-gray-100 dark:hover:bg-white/8 flex items-center justify-center text-gray-500 cursor-pointer"
                >
                  <X className="w-4 h-4" />
                </button>
              </div>
            </div>

            {/* Scrollable Body below Pinned Header */}
            <div className="flex-1 min-h-0 overflow-y-auto overscroll-contain p-3.5 flex flex-col gap-3">

            {/* Taller Swipeable & 1/4-1/2-1/4 Interactive Preview Stage (iOS Long-Press Save Supported) */}
            <div
              onPointerDown={(e) => {
                downRef.current = { x: e.clientX, y: e.clientY };
              }}
              onMouseMove={(e) => {
                const rect = e.currentTarget.getBoundingClientRect();
                if (rect.width < 24) return;
                const relX = (e.clientX - rect.left) / rect.width;
                if (relX >= 0.25 && relX <= 0.75) setHoverZone("middle");
                else if (relX < 0.25) setHoverZone("left");
                else setHoverZone("right");
              }}
              onMouseLeave={() => setHoverZone("middle")}
              onTouchStart={(e) => {
                if (e.touches.length === 1) {
                  swipeRef.current = {
                    x: e.touches[0].clientX,
                    y: e.touches[0].clientY,
                    swiped: false,
                  };
                } else {
                  swipeRef.current = null;
                }
              }}
              onTouchEnd={(e) => {
                const sw = swipeRef.current;
                if (sw && e.changedTouches.length === 1 && items.length > 1) {
                  const dx = e.changedTouches[0].clientX - sw.x;
                  const dy = e.changedTouches[0].clientY - sw.y;
                  if (Math.abs(dx) > 44 && Math.abs(dx) > Math.abs(dy) * 1.5) {
                    sw.swiped = true;
                    stepSelected(dx < 0 ? 1 : -1);
                  }
                }
              }}
              onClick={(e) => {
                if (swipeRef.current?.swiped) {
                  swipeRef.current = null;
                  return;
                }
                if (
                  downRef.current &&
                  Math.hypot(e.clientX - downRef.current.x, e.clientY - downRef.current.y) > 14
                ) {
                  return;
                }
                const rect = e.currentTarget.getBoundingClientRect();
                if (rect.width < 24) return;
                const relX = (e.clientX - rect.left) / rect.width;
                if (relX >= 0.25 && relX <= 0.75) {
                  openGalleryLightbox(selectedIdx);
                } else if (items.length > 1) {
                  stepSelected(relX < 0.25 ? -1 : 1);
                }
              }}
              className={`relative flex-shrink-0 h-[clamp(370px,52dvh,470px)] sm:h-[430px] rounded-xl bg-[#f7f8fa] dark:bg-[#10131a] border border-[#eef0f4] dark:border-white/8 overflow-hidden flex items-center justify-center ${
                hoverZone === "middle"
                  ? "cursor-zoom-in"
                  : items.length > 1
                  ? "cursor-pointer"
                  : "cursor-default"
              }`}
            >
              {items.length > 1 && (
                <div
                  aria-hidden="true"
                  className="absolute inset-0 z-0 pointer-events-none flex items-center justify-between"
                >
                  <div className="w-1/4 h-full flex items-center justify-center">
                    <ChevronLeft
                      className={`w-7 h-7 transition-colors duration-150 ${
                        hoverZone === "left"
                          ? "text-gray-400 dark:text-gray-500"
                          : "text-gray-300/85 dark:text-white/14"
                      }`}
                    />
                  </div>
                  <div className="w-1/4 h-full flex items-center justify-center">
                    <ChevronRight
                      className={`w-7 h-7 transition-colors duration-150 ${
                        hoverZone === "right"
                          ? "text-gray-400 dark:text-gray-500"
                          : "text-gray-300/85 dark:text-white/14"
                      }`}
                    />
                  </div>
                </div>
              )}

              <img
                src={selected.url}
                alt={selected.filename}
                style={{ WebkitTouchCallout: "default" } as React.CSSProperties}
                className="relative z-[1] w-full h-full object-contain"
              />
            </div>

            {/* Horizontal Filmstrip inside Single-Image Detail Drawer (Auto-scrolling!) */}
            {items.length > 1 && (
              <div
                ref={detailStripRef}
                className="relative flex-shrink-0 h-12 px-1.5 py-1 rounded-xl bg-[#f7f8fa] dark:bg-[#10131a] border border-[#eef0f4] dark:border-white/8 flex items-center gap-1.5 overflow-x-auto"
              >
                {items.map((it, idx) => {
                  const isAct = idx === selectedIdx;
                  return (
                    <button
                      key={`${it.path}-dstrip`}
                      type="button"
                      data-active={isAct ? "true" : undefined}
                      onClick={() => setSelectedIdx(idx)}
                      className={`h-9 w-9 flex-shrink-0 rounded-lg overflow-hidden border transition cursor-pointer ${
                        isAct
                          ? "border-2 border-[#1a73e8] scale-105"
                          : "border-gray-200 dark:border-white/10 opacity-65 hover:opacity-100"
                      }`}
                    >
                      <img
                        src={it.thumb_url}
                        alt=""
                        loading="lazy"
                        className="w-full h-full object-cover"
                      />
                    </button>
                  );
                })}
              </div>
            )}

            {/* Parsed Metadata Chips */}
            {Object.keys(selected.parsed || {}).length > 0 && (
              <div className="flex flex-wrap gap-1.5 text-[11px] font-mono">
                {selected.parsed.Size && (
                  <span className="px-2 py-0.5 rounded-md bg-[#eef3fe] dark:bg-blue-500/15 text-[#1967d2] dark:text-blue-300">
                    {selected.parsed.Size}
                  </span>
                )}
                {selected.parsed.Seed !== undefined && (
                  <span className="px-2 py-0.5 rounded-md bg-[#eef3fe] dark:bg-blue-500/15 text-[#1967d2] dark:text-blue-300">
                    Seed {selected.parsed.Seed}
                  </span>
                )}
                {selected.parsed.Sampler && (
                  <span className="px-2 py-0.5 rounded-md bg-gray-100 dark:bg-white/8 text-gray-700 dark:text-gray-300">
                    {selected.parsed.Sampler}
                  </span>
                )}
                {selected.parsed.Steps && (
                  <span className="px-2 py-0.5 rounded-md bg-gray-100 dark:bg-white/8 text-gray-700 dark:text-gray-300">
                    {selected.parsed.Steps} steps · CFG {selected.parsed["CFG scale"]}
                  </span>
                )}
              </div>
            )}

            {/* Adaptive 6-Action Grid (Auto-fits 2 / 3 / 6 columns based on drawer width) */}
            <div className="grid grid-cols-[repeat(auto-fit,minmax(106px,1fr))] gap-1.5 text-xs">
              <button
                type="button"
                onClick={() => onSendToTxt2Img(selected)}
                className="inline-flex items-center justify-center gap-1.5 h-8.5 px-2 rounded-lg bg-[#1a73e8] hover:bg-[#1557b0] text-white font-medium transition cursor-pointer"
              >
                <ArrowUpRight className="w-3.5 h-3.5 flex-shrink-0" />
                <span className="truncate">{t("填入文生图", "txt2img")}</span>
              </button>
              <button
                type="button"
                onClick={() => onSendToImg2Img(selected)}
                className="inline-flex items-center justify-center gap-1.5 h-8.5 px-2 rounded-lg border border-gray-200 dark:border-white/10 hover:bg-gray-50 dark:hover:bg-white/6 font-medium cursor-pointer"
              >
                <ImageIcon className="w-3.5 h-3.5 flex-shrink-0" />
                <span className="truncate">{t("图生图", "img2img")}</span>
              </button>
              <button
                type="button"
                onClick={() => onSendToInpaint(selected)}
                className="inline-flex items-center justify-center gap-1.5 h-8.5 px-2 rounded-lg border border-gray-200 dark:border-white/10 hover:bg-gray-50 dark:hover:bg-white/6 font-medium cursor-pointer"
              >
                <Paintbrush className="w-3.5 h-3.5 flex-shrink-0" />
                <span className="truncate">{t("局部重绘", "Inpaint")}</span>
              </button>
              <button
                type="button"
                onClick={() => onSendToUpscale(selected)}
                className="inline-flex items-center justify-center gap-1.5 h-8.5 px-2 rounded-lg border border-gray-200 dark:border-white/10 hover:bg-gray-50 dark:hover:bg-white/6 font-medium cursor-pointer"
              >
                <Maximize2 className="w-3.5 h-3.5 flex-shrink-0" />
                <span className="truncate">{t("超分放大", "Upscale")}</span>
              </button>
              <button
                type="button"
                onClick={() => handleFav(selected)}
                className={`inline-flex items-center justify-center gap-1.5 h-8.5 px-2 rounded-lg border font-medium transition cursor-pointer ${
                  selected.is_favorite
                    ? "border-amber-300 dark:border-amber-500/40 bg-amber-50/85 dark:bg-amber-500/15 text-amber-700 dark:text-amber-300"
                    : "border-gray-200 dark:border-white/10 hover:bg-gray-50 dark:hover:bg-white/6"
                }`}
              >
                <Star
                  className={`w-3.5 h-3.5 flex-shrink-0 ${
                    selected.is_favorite ? "fill-amber-400 text-amber-500" : ""
                  }`}
                />
                <span className="truncate">
                  {selected.is_favorite ? t("已收藏", "Favorited") : t("收藏", "Favorite")}
                </span>
              </button>
              {!isFavSource && (
                <button
                  type="button"
                  onClick={() => setConfirmDeleteItem(selected)}
                  className="inline-flex items-center justify-center gap-1.5 h-8.5 px-2 rounded-lg border border-red-200 dark:border-red-500/30 bg-red-50/70 dark:bg-red-500/10 text-red-600 dark:text-red-400 hover:bg-red-100/70 font-medium cursor-pointer"
                >
                  <Trash2 className="w-3.5 h-3.5 flex-shrink-0" />
                  <span className="truncate">{t("删除", "Delete")}</span>
                </button>
              )}
            </div>

            {/* Copyable Raw Infotext */}
            {selected.infotext && (
              <div className="space-y-1">
                <div className="flex items-center justify-between text-[11px] text-gray-400">
                  <span>{t("生成参数", "Parameters")}</span>
                  <button
                    type="button"
                    onClick={async () => {
                      await navigator.clipboard.writeText(selected.infotext);
                      setCopied(true);
                      setTimeout(() => setCopied(false), 1400);
                    }}
                    className="inline-flex items-center gap-1 text-[#1a73e8] dark:text-blue-400 cursor-pointer"
                  >
                    {copied ? <Check className="w-3 h-3" /> : <Copy className="w-3 h-3" />}
                    <span>{copied ? t("已复制", "Copied") : t("复制", "Copy")}</span>
                  </button>
                </div>
                <pre className="p-2.5 rounded-xl bg-[#f7f8fa] dark:bg-[#10131a] border border-[#eef0f4] dark:border-white/8 text-[11px] font-mono text-gray-600 dark:text-gray-300 whitespace-pre-wrap break-words max-h-48 overflow-y-auto">
                  {selected.infotext}
                </pre>
              </div>
            )}
            </div>
          </div>
        )}
      </div>
    </div>
  );
};
