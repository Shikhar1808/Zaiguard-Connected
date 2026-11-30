import { daysFromMask, delta, duration, hourLabel, isRestrictedAt, num, overlaps, pct, timeAgo } from "./format";

describe("format", () => {
  it("formats percentages and empty values", () => {
    expect(pct(0.876, 1)).toBe("87.6%");
    expect(pct(1)).toBe("100%");
    expect(pct(null)).toBe("—");
    expect(num(12345)).toMatch(/12.?345/);
  });

  it("formats durations at every scale", () => {
    expect(duration(42)).toBe("42s");
    expect(duration(125)).toBe("2m 5s");
    expect(duration(3600 * 3 + 60 * 7)).toBe("3h 7m");
    expect(duration(86400 * 3 + 3600 * 2)).toBe("3d 2h");
    expect(duration(undefined)).toBe("—");
  });

  it("renders relative time", () => {
    const now = Date.parse("2026-10-15T12:00:00Z");
    expect(timeAgo("2026-10-15T11:59:58Z", now)).toBe("just now");
    expect(timeAgo("2026-10-15T11:59:00Z", now)).toBe("1m ago");
    expect(timeAgo("2026-10-15T09:00:00Z", now)).toBe("3h ago");
    expect(timeAgo("2026-10-13T12:00:00Z", now)).toBe("2d ago");
  });

  it("computes period-over-period change", () => {
    expect(delta(12, 10)).toEqual({ text: "+20%", direction: "up" });
    expect(delta(5, 10)).toEqual({ text: "−50%", direction: "down" });
    expect(delta(3, 0)).toEqual({ text: "new", direction: "up" });
    expect(delta(0, 0).direction).toBe("flat");
    expect(delta(null, 1).text).toBe("—");
  });

  it("decodes the engine's day bitmask", () => {
    expect(daysFromMask(null)).toBe("Every day");
    expect(daysFromMask(1 | 4)).toBe("Mon, Wed");
    expect(daysFromMask(127)).toBe("Every day");
    expect(hourLabel(7)).toBe("07:00");
  });

  it("detects overlapping time windows", () => {
    expect(overlaps([{ hour_start: 0, hour_end: 5 }, { hour_start: 6, hour_end: 23 }])).toEqual([]);
    expect(overlaps([{ hour_start: 0, hour_end: 10 }, { hour_start: 9, hour_end: 12 }])).toEqual([9, 10]);
  });

  it("evaluates camera schedules incl. overnight windows", () => {
    expect(isRestrictedAt(3, [], true)).toBe(true);
    expect(isRestrictedAt(3, [], false)).toBe(false);
    expect(isRestrictedAt(10, [{ start: 8, end: 20 }], true)).toBe(false);
    expect(isRestrictedAt(23, [{ start: 22, end: 6 }], true)).toBe(false);
    expect(isRestrictedAt(12, [{ start: 22, end: 6 }], true)).toBe(true);
  });
});
