import type { Metadata } from "next";
import "./styles.css";

export const metadata: Metadata = {
  title: "ML Run Doctor",
  description: "Diagnose failed ML training runs",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}
