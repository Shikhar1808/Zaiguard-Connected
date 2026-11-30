import { api, ApiError, qs, request } from "./api";

function mockFetch(status: number, body: unknown, contentType = "application/json") {
  const payload = status === 204 ? null : typeof body === "string" ? body : JSON.stringify(body);
  const fn = vi.fn().mockResolvedValue(new Response(payload, { status, headers: { "content-type": contentType } }));
  vi.stubGlobal("fetch", fn);
  return fn;
}

afterEach(() => vi.unstubAllGlobals());

describe("api client", () => {
  it("builds query strings without empty values", () => {
    expect(qs({ a: 1, b: "", c: null, d: undefined, e: "x y" })).toBe("?a=1&e=x+y");
    expect(qs({})).toBe("");
  });

  it("sends JSON with credentials and parses the response", async () => {
    const f = mockFetch(200, { username: "admin", role: "admin" });
    const me = await api.login("admin", "pw");
    expect(me.role).toBe("admin");
    const [url, init] = f.mock.calls[0];
    expect(url).toBe("/api/auth/login");
    expect(init.credentials).toBe("include");
    expect(JSON.parse(init.body)).toEqual({ username: "admin", password: "pw" });
  });

  it("turns FastAPI errors into ApiError with a readable message", async () => {
    mockFetch(422, { detail: [{ msg: "value too large" }, { msg: "bad tier" }] });
    await expect(request("/api/x")).rejects.toMatchObject({ status: 422, message: "value too large; bad tier" });
    mockFetch(403, { detail: "Administrator role required" });
    await expect(request("/api/x")).rejects.toBeInstanceOf(ApiError);
  });

  it("redirects to login on 401 outside the login page", async () => {
    const assign = vi.fn();
    vi.stubGlobal("location", { ...window.location, pathname: "/alerts", search: "?q=1", assign });
    mockFetch(401, { detail: "Not signed in" });
    await expect(request("/api/alerts")).rejects.toMatchObject({ status: 401 });
    expect(assign).toHaveBeenCalledWith("/login?next=%2Falerts%3Fq%3D1");
  });

  it("returns undefined for 204 and text for non-JSON", async () => {
    mockFetch(204, "");
    expect(await request("/api/users/3", { method: "DELETE" })).toBeUndefined();
    mockFetch(200, "a,b\n1,2", "text/csv");
    expect(await request("/api/alerts/export.csv")).toBe("a,b\n1,2");
  });

  it("encodes ids in paths", async () => {
    const f = mockFetch(200, {});
    await api.alert("a/b");
    expect(f.mock.calls[0][0]).toBe("/api/alerts/a%2Fb");
  });
});
