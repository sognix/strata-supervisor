// Sizes the UI computes are in MiB and GiB (1024). Sizes Strata itself prints (download sizes, plan texts) are shown
// as Strata gives them.

export const GIB = 1024 ** 3;
export const GB_PER_GIB = GIB / 1e9;

export const gib = (x) => `${x.toFixed(1)} GiB`;
export const fmtGiB = (bytes) => (bytes / GIB).toFixed(1) + " GiB";

/** "32k", "1m" or a number of tokens; 32768 for anything else. */
export function contextTokens(text) {
  const m = /^(\d+)([km]?)$/i.exec(String(text || "").trim());
  if (!m) return 32768;
  return Number(m[1]) * ({ k: 1024, m: 1048576 }[m[2].toLowerCase()] || 1);
}

/** A context in tokens as the lists show it: "128k" for whole multiples of 1024. */
export const contextText = (t) => (t % 1024 === 0 ? t / 1024 + "k" : String(t));
