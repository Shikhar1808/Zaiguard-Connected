import { act, render, screen } from "@testing-library/react";

import { wsUrl } from "./live";
import { applyPrefs, PrefsProvider, readPrefs, usePrefs } from "./prefs";

function Probe() {
  const { prefs, set } = usePrefs();
  return <button onClick={() => set({ reducedMotion: !prefs.reducedMotion })}>{String(prefs.reducedMotion)}</button>;
}

describe("accessibility preferences", () => {
  beforeEach(() => localStorage.clear());

  it("applies data attributes that the stylesheet reacts to", () => {
    applyPrefs({ reducedMotion: true, wideSpacing: true, highContrast: false, sound: true });
    const root = document.documentElement;
    expect(root.dataset.motion).toBe("reduced");
    expect(root.dataset.spacing).toBe("wide");
    expect(root.dataset.contrast).toBe("normal");
  });

  it("merges stored prefs with defaults and survives bad JSON", () => {
    localStorage.setItem("zaiguard.prefs", JSON.stringify({ sound: false }));
    expect(readPrefs()).toMatchObject({ sound: false, reducedMotion: false });
    localStorage.setItem("zaiguard.prefs", "{not json");
    expect(readPrefs().sound).toBe(true);
  });

  it("persists changes made through the provider", () => {
    render(<PrefsProvider><Probe /></PrefsProvider>);
    act(() => screen.getByRole("button").click());
    expect(screen.getByRole("button")).toHaveTextContent("true");
    expect(JSON.parse(localStorage.getItem("zaiguard.prefs")!).reducedMotion).toBe(true);
    expect(document.documentElement.dataset.motion).toBe("reduced");
  });
});

describe("live connection url", () => {
  it("uses the page host and the backend port", () => {
    expect(wsUrl("8100", { protocol: "http:", hostname: "localhost" } as Location)).toBe("ws://localhost:8100/ws/events");
    expect(wsUrl("443", { protocol: "https:", hostname: "zg.example" } as Location)).toBe("wss://zg.example:443/ws/events");
  });
});
