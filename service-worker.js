const CACHE_NAME = "purple-analyst-shell-v4";
const APP_SHELL = ["/", "/admin", "/manifest.json", "/admin-manifest.json", "/purple-signal-icon.svg", "/purple-admin-icon.svg"];

self.addEventListener("install", (event) => {
  event.waitUntil(
    caches.open(CACHE_NAME)
      .then((cache) => cache.addAll(APP_SHELL))
      .then(() => self.skipWaiting())
  );
});

self.addEventListener("activate", (event) => {
  event.waitUntil(
    caches.keys()
      .then((keys) => Promise.all(keys.filter((key) => key !== CACHE_NAME).map((key) => caches.delete(key))))
      .then(() => self.clients.claim())
  );
});

self.addEventListener("fetch", (event) => {
  const request = event.request;
  const url = new URL(request.url);

  // Nunca armazenar chamadas da API, autenticação ou dados de operações.
  if (url.origin !== self.location.origin || url.pathname.startsWith("/api/") || request.method !== "GET") return;

  // A navegação tenta sempre obter a versão atual do painel.
  if (request.mode === "navigate") {
    event.respondWith(
      fetch(request)
        .then((response) => {
          if (response && response.ok) {
            const copy = response.clone();
            caches.open(CACHE_NAME).then((cache) => cache.put(request, copy));
          }
          return response;
        })
        .catch(async () => (await caches.match(request)) || (url.pathname === "/admin" ? Response.error() : (await caches.match("/")) || Response.error()))
    );
  }
});