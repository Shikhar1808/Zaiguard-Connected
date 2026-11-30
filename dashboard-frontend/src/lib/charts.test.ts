import {
  activityChart, donutChart, FALLBACK_PALETTE as P, heatmapChart, histogramChart, primary, sankeyChart, tierColor,
} from "./charts";

describe("chart option builders", () => {
  it("stacks alerts per tier on a shared time axis and adds event lines", () => {
    const o: any = activityChart(
      [{ t: "2026-10-15T10:00:00Z", tier: "CRITICAL", n: 2 }, { t: "2026-10-15T10:00:00Z", tier: "HIGH", n: 3 },
       { t: "2026-10-15T11:00:00Z", tier: "HIGH", n: 1 }],
      [{ t: "2026-10-15T10:00:00Z", received: 20, dropped: 15 }], P);
    expect(o.xAxis.data).toHaveLength(2);
    const crit = o.series.find((s: any) => s.name === "Critical");
    const high = o.series.find((s: any) => s.name === "High");
    expect(crit.data).toEqual([2, 0]);
    expect(high.data).toEqual([3, 1]);
    expect(crit.itemStyle.color).toBe(P.crit);
    expect(o.series.find((s: any) => s.name === "Events received").data).toEqual([20, 0]);
    expect(o.yAxis).toHaveLength(2);
  });

  it("omits the event axis when the engine has no event log", () => {
    const o: any = activityChart([{ t: "2026-10-15T10:00:00Z", tier: "LOW", n: 1 }], [], P);
    expect(o.yAxis).toHaveLength(1);
    expect(o.series).toHaveLength(4);
  });

  it("maps heatmap cells onto label indices", () => {
    const o: any = heatmapChart([{ x: 3, y: "cam_b", n: 5 }, { x: 4, y: 2, n: 1 }], ["cam_a", "cam_b", "Wed"], 5, P);
    expect(o.series[0].data).toEqual([[3, 1, 5], [4, 2, 1]]);
    expect(o.visualMap.max).toBe(5);
  });

  it("keeps sankey links and colours tiers", () => {
    const o: any = sankeyChart([{ name: "Alerts raised" }, { name: "CRITICAL" }],
      [{ source: "Alerts raised", target: "CRITICAL", value: 3 }], P);
    expect(o.series[0].links).toHaveLength(1);
    expect(o.series[0].data[1].itemStyle.color).toBe(tierColor(P, "CRITICAL"));
  });

  it("marks the base threshold on the confidence histogram", () => {
    const bins = Array.from({ length: 20 }, (_, i) => ({ from: i / 20, to: (i + 1) / 20, alert: i, below_threshold: 0, suppressed: 0 }));
    const o: any = histogramChart(bins, 0.72, { lo: 0.61, hi: 0.79 }, P);
    expect(o.series[0].markLine.data[0].xAxis).toBe(14);
    expect(o.graphic[0].style.text).toContain("0.61–0.79");
  });

  it("uses the category palette for donuts unless a colour is given", () => {
    const o: any = donutChart([{ name: "a", value: 1 }, { name: "b", value: 2, color: "#123456" }], P, "3");
    expect(o.series[0].data[0].itemStyle.color).toBe(P.cat[0]);
    expect(o.series[0].data[1].itemStyle.color).toBe("#123456");
    expect(o.title.text).toBe("3");
  });

  it("uses the page accent as the primary colour when set", () => {
    expect(primary(P)).toBe(P.cat[0]);
    expect(primary({ ...P, accentInk: "#02484f" })).toBe("#02484f");
  });
});
