export const runtime = "nodejs";
export const dynamic = "force-dynamic";

const localNames = new Set(["127.0.0.1", "localhost", "[::1]"]);
const mediaPath = /^(?:references\/[a-f0-9-]{36}(?:\/preview)?|matches\/[a-z0-9_-]{38}==\/(?:snapshot|excerpt))$/i;
const jobPath = /^imports\/[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i;

function failed(status, code, message) {
  return Response.json({ code, message }, { status, headers: { "cache-control": "no-store" } });
}

function localOrigin(request) {
  try {
    const requestUrl = new URL(request.url);
    const host = new URL("http://" + (request.headers.get("host") ?? ""));
    if (!localNames.has(requestUrl.hostname) || !localNames.has(host.hostname) || host.username || host.password) return false;
    const origin = request.headers.get("origin");
    return request.method === "GET" || origin === null || origin === host.origin;
  } catch {
    return false;
  }
}

async function proxy(request, { params }) {
  if (!localOrigin(request)) {
    return failed(403, "local_access_only", "Use the service from the installation machine.");
  }
  const { route = [] } = await params;
  const path = route.join("/");
  const allowed = request.method === "GET"
    ? path === "stream-groups" || path === "capabilities" || path === "imports" || jobPath.test(path) || mediaPath.test(path)
    : request.method === "POST" && (["imports", "references", "search", "stream-groups"].includes(path)
      || (path.endsWith("/retry") && jobPath.test(path.slice(0, -6))));
  if (!allowed) return failed(404, "not_found", "The local route was not found.");
  const port = process.env.REID_API_PORT ?? "8080";
  if (!/^[0-9]{1,5}$/.test(port) || Number(port) < 1 || Number(port) > 65535) {
    return failed(503, "index_unavailable", "The local import API port is invalid.");
  }
  const upstream = new URL("/v1/" + path, "http://127.0.0.1:" + port);
  upstream.search = new URL(request.url).search;
  const headers = new Headers();
  for (const name of ["content-type", "content-length", "range", "if-range"]) {
    const value = request.headers.get(name);
    if (value !== null) headers.set(name, value);
  }
  try {
    const result = await fetch(upstream, {
      method: request.method, headers, body: request.body, duplex: "half", signal: request.signal,
      redirect: "error", cache: "no-store",
    });
    const responseHeaders = new Headers({ "cache-control": "no-store" });
    for (const name of ["content-type", "content-range", "accept-ranges", "etag", "last-modified"]) {
      if (result.headers.has(name)) responseHeaders.set(name, result.headers.get(name));
    }
    return new Response(result.body, { status: result.status, headers: responseHeaders });
  } catch {
    return failed(503, "index_unavailable", "The local import API is unavailable.");
  }
}

export { proxy as GET, proxy as POST };
