export const TIER_META = {
  LOW: { color: "#34d399", label: "LOW RISK", glow: "#34d39955" },
  MEDIUM: { color: "#f59e0b", label: "MEDIUM RISK", glow: "#f59e0b55" },
  HIGH: { color: "#fb923c", label: "HIGH RISK", glow: "#fb923c55" },
  CRITICAL: { color: "#f43f5e", label: "CRITICAL RISK", glow: "#f43f5e55" },
};

export const tierMeta = (tier) => TIER_META[tier] || TIER_META.LOW;

export const scoreColor = (score) => {
  if (score >= 75) return "#f43f5e";
  if (score >= 50) return "#fb923c";
  if (score >= 25) return "#f59e0b";
  return "#34d399";
};

export const formatBytes = (bytes) => {
  if (!bytes && bytes !== 0) return "-";
  const units = ["B", "KB", "MB", "GB"];
  let v = bytes;
  let i = 0;
  while (v >= 1024 && i < units.length - 1) {
    v /= 1024;
    i += 1;
  }
  return `${v.toFixed(v < 10 && i > 0 ? 1 : 0)} ${units[i]}`;
};
