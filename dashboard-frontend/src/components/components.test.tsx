import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import type { Alert, PipelineMeta } from "@/lib/types";
import { FeedbackActions } from "./alerts/Feedback";
import { PipelineTag, SeverityBadge, StatusPill } from "./badges";
import { CameraStatusBadge, ScheduleBar } from "./cameras/CameraParts";
import { Glyph, knownGlyph, PipelineIcon } from "./icons";

vi.mock("@/lib/api", () => ({ api: { feedback: vi.fn().mockResolvedValue({ alert: {} }) } }));
import { api } from "@/lib/api";

const meta: PipelineMeta = { id: "violence", label: "Violence", short: "Violence", icon: "violence", accent: "brown",
  description: "Aggressive physical interaction", prototype_event: "violence" };

function withQuery(ui: React.ReactNode) {
  return render(<QueryClientProvider client={new QueryClient()}>{ui}</QueryClientProvider>);
}

describe("badges and icons", () => {
  it("labels severity in text, not just colour", () => {
    render(<SeverityBadge tier="CRITICAL" />);
    const b = screen.getByText("Critical");
    expect(b.closest("[data-tier]")).toHaveAttribute("data-tier", "CRITICAL");
  });

  it("shows review status", () => {
    render(<StatusPill status="dismissed" />);
    expect(screen.getByText("Dismissed")).toBeInTheDocument();
  });

  it("has a glyph per anomaly type and a generic fallback for new pipelines", () => {
    for (const k of ["unauth", "dog", "violence", "accident"]) expect(knownGlyph(k)).toBe(true);
    const { container } = render(<Glyph icon="fire_smoke" />);
    expect(container.querySelector("svg")).toHaveAttribute("data-icon", "generic");
    render(<PipelineIcon icon="dog" label="Dog attack" />);
    expect(screen.getByRole("img", { name: "Dog attack" })).toBeInTheDocument();
    render(<PipelineTag meta={meta} />);
    expect(screen.getByText("Violence")).toBeInTheDocument();
  });
});

describe("camera parts", () => {
  it("draws 24 schedule cells and marks restricted hours", () => {
    const { container } = render(<ScheduleBar cam={{ restricted: true, allowed_windows: [{ start: 8, end: 19, label: "" }] }}
                                              now={new Date(2026, 9, 15, 10)} />);
    const cells = container.querySelectorAll('[role="img"] > span');
    expect(cells).toHaveLength(24);
    expect([...cells].filter((c) => c.getAttribute("title")?.includes("restricted"))).toHaveLength(12);
  });

  it("names camera states", () => {
    render(<CameraStatusBadge status="failed" />);
    expect(screen.getByText("No input")).toBeInTheDocument();
  });
});

describe("confirm / dismiss", () => {
  const alert = { alert_id: "abc", status: "pending", camera_id: "cam_1", pipeline_meta: meta } as Pick<Alert,
    "alert_id" | "status" | "camera_id" | "pipeline_meta">;

  beforeEach(() => vi.mocked(api.feedback).mockClear());

  it("is hidden once an alert has been reviewed", () => {
    withQuery(<FeedbackActions alert={{ ...alert, status: "confirmed" }} />);
    expect(screen.queryByRole("button", { name: /confirm/i })).toBeNull();
  });

  it("confirms with one click", async () => {
    const done = vi.fn();
    withQuery(<FeedbackActions alert={alert} onDone={done} />);
    await userEvent.click(screen.getByRole("button", { name: "Confirm alert" }));
    await waitFor(() => expect(done).toHaveBeenCalled());
    expect(api.feedback).toHaveBeenCalledWith("abc", "confirm", undefined);
  });

  it("asks how long to suppress before dismissing", async () => {
    withQuery(<FeedbackActions alert={alert} />);
    await userEvent.click(screen.getByRole("button", { name: "Dismiss alert" }));
    expect(screen.getByRole("dialog")).toHaveTextContent("cam_1");
    await userEvent.click(screen.getByRole("button", { name: "Dismiss permanently" }));
    await waitFor(() => expect(api.feedback).toHaveBeenCalledWith("abc", "dismiss", true));
  });

  it("supports C / D keyboard shortcuts", async () => {
    withQuery(<FeedbackActions alert={alert} shortcuts />);
    await userEvent.keyboard("d");
    expect(await screen.findByRole("dialog")).toBeInTheDocument();
    await userEvent.keyboard("{Escape}");
    await userEvent.keyboard("c");
    await waitFor(() => expect(api.feedback).toHaveBeenCalledWith("abc", "confirm", undefined));
  });
});
