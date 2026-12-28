import "./styles.css";

export const metadata = { title: "Local ReID" };

export default function Layout({ children }) {
  return <html lang="en"><body>
    <nav aria-label="Main"><strong>Local ReID</strong><a href="/">Imports</a><a href="/search">Search</a></nav>
    {children}
  </body></html>;
}
