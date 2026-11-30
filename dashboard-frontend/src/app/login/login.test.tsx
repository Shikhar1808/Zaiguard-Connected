import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

const replace = vi.fn();
let search = "next=%2Falerts";
vi.mock("next/navigation", () => ({
  useRouter: () => ({ replace }),
  useSearchParams: () => new URLSearchParams(search),
}));
vi.mock("@/lib/api", async (orig) => {
  const mod: any = await orig();
  return { ...mod, api: { login: vi.fn() } };
});
import { api, ApiError } from "@/lib/api";
import LoginPage from "./page";

describe("login page", () => {
  beforeEach(() => { replace.mockClear(); vi.mocked(api.login).mockReset(); search = "next=%2Falerts"; });

  it("signs in and returns to the requested page", async () => {
    vi.mocked(api.login).mockResolvedValue({ username: "admin", display_name: "", role: "admin" });
    render(<LoginPage />);
    const submit = screen.getByRole("button", { name: /sign in/i });
    expect(submit).toBeDisabled();
    await userEvent.type(screen.getByLabelText("Username"), " admin ");
    await userEvent.type(screen.getByLabelText("Password"), "secret-pass");
    await userEvent.click(submit);
    await waitFor(() => expect(replace).toHaveBeenCalledWith("/alerts"));
    expect(api.login).toHaveBeenCalledWith("admin", "secret-pass");
  });

  it("never redirects off-site", async () => {
    search = "next=%2F%2Fevil.example";
    vi.mocked(api.login).mockResolvedValue({ username: "a", display_name: "", role: "operator" });
    render(<LoginPage />);
    await userEvent.type(screen.getByLabelText("Username"), "a");
    await userEvent.type(screen.getByLabelText("Password"), "b");
    await userEvent.click(screen.getByRole("button", { name: /sign in/i }));
    await waitFor(() => expect(replace).toHaveBeenCalledWith("/"));
  });

  it("shows the server's error message", async () => {
    vi.mocked(api.login).mockRejectedValue(new ApiError(401, "Incorrect username or password"));
    render(<LoginPage />);
    await userEvent.type(screen.getByLabelText("Username"), "admin");
    await userEvent.type(screen.getByLabelText("Password"), "nope");
    await userEvent.click(screen.getByRole("button", { name: /sign in/i }));
    expect(await screen.findByRole("alert")).toHaveTextContent("Incorrect username or password");
  });
});
