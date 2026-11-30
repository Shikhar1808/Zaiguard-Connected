/**
 * The people who built ZaiGuard — shown on the About page.
 * Replace the placeholders below; add a photo by putting an image in
 * dashboard-frontend/public/team/ and setting `photo: "/team/<file>.jpg"`.
 */
export interface Maker {
  name: string;
  role: string;
  link?: { label: string; href: string };
  photo?: string;
}

export const TEAM: Maker[] = [
  { name: "Aastha Chauhan", role: "ML Engineer", link: { label: "LinkedIn", href: "https://www.linkedin.com/in/aastha-chauhan-871a53286/" } },
  { name: "Vansh Sharma", role: "Full Stack Developer", link: { label: "LinkedIn", href: "https://www.linkedin.com/in/vanshsharma2117" } },
  { name: "Priya Sharma", role: "ML Engineer", link: { label: "LinkedIn", href: "https://www.linkedin.com/in/priya-sharma-8453442a3/" } },
  { name: "Vaibhav Sundriyal", role: "Full Stack Engineer", link: { label: "LinkedIn", href: "https://www.linkedin.com/in/vaibhav-sundriyal-aab567283/" } },
  { name: "Shikhar Saxena", role: "Computer Vision Engineer", link: { label: "LinkedIn", href: "https://www.linkedin.com/in/shikhar-saxena-90a484296/" } },
];

export const CONTACT_EMAIL = "vsharma3_be23@thapar.edu";
