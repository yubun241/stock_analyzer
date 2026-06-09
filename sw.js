'use strict';
const CACHE = 'mirage-v1';
const STATIC = [
  '/stock-analyzer/',
  '/stock-analyzer/index.html',
  '/stock-analyzer/app.js',
  '/stock-analyzer/styles.css',
  '/stock-analyzer/manifest.json',
];

self.addEventListener('install', e => {
  e.waitUntil(caches.open(CACHE).then(c => c.addAll(STATIC)));
  self.skipWaiting();
});

self.addEventListener('activate', e => {
  e.waitUntil(
    caches.keys().then(keys =>
      Promise.all(keys.filter(k => k !== CACHE).map(k => caches.delete(k)))
    )
  );
  self.clients.claim();
});

// Network First
self.addEventListener('fetch', e => {
  if (e.request.url.includes('finance.yahoo.com') ||
      e.request.url.includes('api-inference.huggingface.co') ||
      e.request.url.includes('corsproxy.io')) {
    e.respondWith(fetch(e.request).catch(() =>
      new Response('{}', { headers: { 'Content-Type': 'application/json' } })
    ));
    return;
  }
  e.respondWith(
    fetch(e.request)
      .then(res => {
        const clone = res.clone();
        caches.open(CACHE).then(c => c.put(e.request, clone));
        return res;
      })
      .catch(() => caches.match(e.request))
  );
});
